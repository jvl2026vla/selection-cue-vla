"""Labelled trayview images for the phase judges (grasp / lift / place), taken while the scripted oracle
moves one part, plus deliberately provoked failures:

  every scene   grasp: home, hover, down_open, closed      lift: start, up
                place: transport_mid, over_tray, lowered, just_released, retreated, home_after
  scene % 3 == 1  grasp: closed_high (gripper closed in the air above the part -> nothing between the fingers)
                  place: dropped_table (released above the table between box and tray; the place phase ends)
  scene % 3 == 2  lift: opened_above_box (released after the lift; the part falls back, the scene ends)

The label of every capture is the privileged ``OraclePhaseJudge`` status at that instant (not the intended
scenario).  Every capture is stored from three judge cameras at their configured (2K) resolution as JPEG
(quality 95): ``tray`` (trayview), ``box`` (boxview, side) and ``wrist`` (wrist camera, high-res render).
The place reference (views at the start of the place phase) is stored once per scene.

  MUJOCO_GL=egl python scripts/make_phase_judge_probe.py --out data/phase_judge_probe --scenes 45
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from taska.envs.gym_wrapper import TaskAGymEnv
from taska.envs.task_a_env import CLOSE, OPEN
from taska.oracle.scripted_pick_place import ScriptedPickPlace
from taska.orchestrator.phase_judge import OraclePhaseJudge
from taska.utils.config import load_config

VIEWS = ("tray", "box", "wrist")


def save_views(env, out: Path, rid: str):
    ims = dict(tray=env.render_trayview(), box=env.render_boxview(), wrist=env.render_wrist_hires())
    for v, im in ims.items():
        Image.fromarray(im).save(out / "images" / f"{rid}_{v}.jpg", quality=95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", type=int, default=45)
    ap.add_argument("--seed", type=int, default=60_000)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(None, args.override)
    env = TaskAGymEnv(cfg)
    e = env.env
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    orc = ScriptedPickPlace(env, rng=np.random.default_rng(args.seed))
    orc._record = False
    judge = OraclePhaseJudge(env)
    rows = []
    f = open(out / "labels.jsonl", "w")

    for k in range(args.scenes):
        seed = args.seed + k
        env.reset(seed=seed)
        pt = env.command.subtasks()[0]
        variant = k % 3
        ctx = dict(seed=seed, part_type=pt, ref=None)

        def cap(phase, scenario):
            j = judge.judge()
            rid = f"s{seed}_{phase}_{scenario}"
            save_views(env, out, rid)
            row = dict(id=rid, seed=seed, part_type=pt, phase=phase, scenario=scenario, truth=j.status,
                       state=j.parsed, ref=ctx["ref"] if phase == "place" else None)
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()

        def phase(ph):
            env.begin_phase(ph)
            judge.start(pt, ph)
            if ph == "place":
                ctx["ref"] = f"s{seed}_place_ref"
                save_views(env, out, ctx["ref"])

        env.begin_subtask(pt)
        home_pos, home_yaw = e.eef_pos().copy(), e.gripper_closing_axis_yaw()
        phase("grasp")
        cap("grasp", "home")
        name = orc._pick_target(pt)
        gp, yaw = e.part_grasp_point(name), orc._grasp_yaw(name)
        floor_z = e.box_floor_top[2]
        z_grasp = max(gp[2], floor_z + orc.min_z_above_floor)
        if not orc._move([gp[0], gp[1], floor_z + orc.hover], yaw, OPEN):
            env.end_subtask()
            continue
        cap("grasp", "hover")
        if variant == 1:
            orc._hold(CLOSE, 12)
            cap("grasp", "closed_high")
            orc._hold(OPEN, 10)
        gp = e.part_grasp_point(name)
        if not orc._move([gp[0], gp[1], z_grasp], yaw, OPEN):
            env.end_subtask()
            continue
        cap("grasp", "down_open")
        orc._hold(CLOSE, orc.grip_steps + 10)
        cap("grasp", "closed")

        phase("lift")
        cap("lift", "start")
        orc._move([gp[0], gp[1], floor_z + orc.hover], None, CLOSE)
        orc._hold(CLOSE, 10)
        cap("lift", "up")
        if variant == 2:
            orc._hold(OPEN, 20)
            cap("lift", "opened_above_box")
            env.end_subtask()
            continue

        phase("place")
        xy = orc._place_xy()
        mid = [(gp[0] + xy[0]) / 2, (gp[1] + xy[1]) / 2, floor_z + orc.hover]
        orc.pos_gain = orc.transport_gain
        orc._move(mid, None, CLOSE, tol=0.02)
        cap("place", "transport_mid")
        if variant == 1:
            orc.pos_gain = 1.0
            orc._hold(OPEN, 25)
            cap("place", "dropped_table")
            env.end_subtask()
            continue
        orc._move([xy[0], xy[1], floor_z + orc.hover], None, CLOSE)
        orc.pos_gain = 1.0
        cap("place", "over_tray")
        tz = e.tray_floor_top[2]
        orc._move([xy[0], xy[1], tz + orc.place_hover + float(e.part_by_name[name].half_size[2])], None, CLOSE)
        cap("place", "lowered")
        orc._hold(OPEN, 3)
        cap("place", "just_released")
        orc._hold(OPEN, orc.grip_steps - 3)
        orc._move([xy[0], xy[1], tz + orc.hover], None, OPEN, tol=0.02)
        orc._hold(OPEN, 4)
        cap("place", "retreated")
        orc._move(home_pos, home_yaw, OPEN, max_steps=60, tol=0.01, stall_tol=np.inf)
        orc._hold(OPEN, 10)
        cap("place", "home_after")
        env.end_subtask()
        print(f"[{k + 1}/{args.scenes}] seed={seed} {pt} images={len(rows)}", flush=True)

    f.close()
    env.close()
    from collections import Counter
    print(Counter((r["phase"], r["scenario"], r["truth"]) for r in rows))


if __name__ == "__main__":
    main()
