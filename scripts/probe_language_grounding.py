"""Does the policy pick the part the instruction names?  Instruction-swap probe.

For every scene (env seed) and every part type lying in the box, the scene is reset to the same
state, the torch RNG is re-seeded identically, and the policy runs one sub-task with
"pick one <type> ...".  Only the instruction differs between the runs of a scene, so a policy
that ignores language produces the same trajectory every time.

Recorded per run (privileged sim state, never fed to the policy):
With ``--override highlight.enabled=true`` the instructed type is painted instead of named, so the
probe measures whether the policy picks the highlighted part.

  target  - the box part nearest (xy) to the gripper the first time it closes low over the box
  lifted  - the first part raised > 3 cm while touching the gripper (the run stops there)
  held    - with ``--phase grasp`` (phased policies: the grasp instruction only, no lift): the part between the
            fingers once they have closed and stopped (the run stops there)
  highlighted - with ``highlight.target=one``: the one part painted at the start (Highlighter.highlighted_part),
            and the distance from the first close to it

  CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl python scripts/probe_language_grounding.py \
      --ckpt outputs/smolvla_taska_v2/checkpoints/last/pretrained_model --scenes 30 --out runs/probe_lang_v2
  phased policy, highlighted target:  ... --phase grasp --max-steps 200 --override highlight.enabled=true
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from taska.envs.gym_wrapper import TaskAGymEnv
from taska.utils.config import load_config

LIFT_M = 0.03
CLOSE_ABOVE_FLOOR_M = 0.08
STILL_STEPS = 5          # --phase grasp: closed and still this many steps -> the grasp has ended


def run_one(env, agent, seed, part_type, max_steps, phase=None):
    obs, _ = env.reset(seed=seed)
    e = env.env
    box_parts = [p.name for p in e.parts if e.in_box(p.name)]
    z0 = {n: e.part_pos(n)[2] for n in box_parts}
    instruction = e.begin_subtask(part_type)
    if phase:
        instruction = e.begin_phase(phase)
    agent.reset()
    torch.manual_seed(seed)
    obs = env.current_obs()
    hl = env.highlighter.highlighted_part() if env.highlighter is not None else None
    hl_dist = None
    target = lifted = held = None
    close_xy = None
    still = 0
    for t in range(max_steps):
        action = agent.act(obs, instruction)
        obs, *_ = env.step(action)
        eef = e.eef_pos()
        if target is None and action[6] > 0 and eef[2] < e.box_floor_top[2] + CLOSE_ABOVE_FLOOR_M:
            d = {n: float(np.linalg.norm(e.part_grasp_point(n)[:2] - eef[:2])) for n in box_parts}
            target = min(d, key=d.get)
            close_xy = eef[:2].round(4).tolist()
            target_dist = d[target]
            hl_dist = d.get(hl)
        for n in box_parts:
            if e.part_pos(n)[2] - z0[n] > LIFT_M and e.is_held(n):
                lifted = n
                break
        if lifted:
            break
        if phase == "grasp" and target is not None:
            still = still + 1 if action[6] > 0 and e.gripper_speed() < e.GRIP_STILL_SPEED else 0
            if still >= STILL_STEPS:
                parts = sorted((n for n in e.held_parts() if n in z0), key=lambda n: not e.is_grasped(n))
                held = parts[0] if parts else None      # both finger pads on it first, then mere contact
                break
    ptype = {p.name: p.part_type for p in e.parts}
    return dict(seed=seed, instructed=part_type, steps=t + 1,
                box_types=dict(Counter(ptype[n] for n in box_parts)),
                target=target, target_type=ptype.get(target), close_xy=close_xy,
                target_dist=round(target_dist, 4) if target else None,
                lifted=lifted, lifted_type=ptype.get(lifted), held=held, held_type=ptype.get(held),
                **(dict(highlighted=hl, highlighted_dist=None if hl_dist is None else round(hl_dist, 4))
                   if hl else {}))


def summarize(rows):
    types = sorted({r["instructed"] for r in rows})
    out = {}
    for key in ("target_type", "lifted_type", "held_type"):
        valid = [r for r in rows if r[key]]
        hit = sum(r[key] == r["instructed"] for r in valid)
        chance = float(np.mean([r["box_types"][r["instructed"]] / sum(r["box_types"].values()) for r in valid])) \
            if valid else None
        conf = {a: {b: sum(1 for r in valid if r["instructed"] == a and r[key] == b) for b in types} for a in types}
        out[key] = dict(n=len(valid), of=len(rows), match=hit, match_rate=hit / len(valid) if valid else None,
                        chance_rate=chance, confusion_instructed_x_got=conf)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["seed"], []).append(r)
    multi = [v for v in by_scene.values() if len(v) >= 2]
    same_target = sum(len({r["target"] for r in v}) == 1 for v in multi)
    same_xy = sum(len({tuple(r["close_xy"] or ()) for r in v}) == 1 for v in multi)
    out["scene_consistency"] = dict(n=len(multi), same_target_for_all_instructions=same_target,
                         identical_close_xy_for_all_instructions=same_xy)
    hl = [r for r in rows if r.get("highlighted")]
    if hl:
        closed = [r for r in hl if r["highlighted_dist"] is not None]
        out["highlighted_part"] = dict(
            n=len(hl), of=len(rows), closed=len(closed),
            closed_within_2cm=sum(r["highlighted_dist"] <= 0.02 for r in closed),
            nearest_at_close=sum(r["target"] == r["highlighted"] for r in closed),
            held=sum(r["held"] == r["highlighted"] for r in hl),
            lifted=sum(r["lifted"] == r["highlighted"] for r in hl))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20_000, help="first env seed (train 0..599, eval 10000..)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--override", nargs="*", default=[], help="dotted config overrides, e.g. highlight.enabled=true")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--phase", choices=["grasp"], default=None,
                    help="phased policy: give only the grasp-phase instruction and stop once the fingers have closed")
    args = ap.parse_args()

    from eval_smolvla import SmolVLAAgent

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = TaskAGymEnv(load_config(args.config, args.override))
    agent = SmolVLAAgent(args.ckpt, args.device, args.n_action_steps)
    rows, t0 = [], time.time()
    with open(out / "runs.jsonl", "w") as f:
        for seed in range(args.seed, args.seed + args.scenes):
            env.reset(seed=seed)
            e = env.env
            present = sorted({p.part_type for p in e.parts if e.in_box(p.name)})
            for pt in present:
                r = run_one(env, agent, seed, pt, args.max_steps, args.phase)
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"seed={seed} instructed={pt:12s} target={r['target_type']} lifted={r['lifted_type']} held={r['held_type']} "
                      f"steps={r['steps']} elapsed={time.time() - t0:.0f}s", flush=True)
    summary = dict(ckpt=args.ckpt, n_scenes=args.scenes, seed=args.seed, phase=args.phase, **summarize(rows), elapsed_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
