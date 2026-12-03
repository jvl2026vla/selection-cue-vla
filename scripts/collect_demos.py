"""Collect scripted-oracle demonstrations as a LeRobotDataset (plan §2-8, §4-5 step 4-5).

Each dataset episode is ONE sub-task ("pick one X from the box and put it in the tray"),
recorded in the context of a multi-item command so later sub-episodes see a partially
filled tray.  Only sub-episodes that pass ``check_item`` are stored.  Each one ends with an idle
tail (``oracle.idle_tail_s``, default 8 s): back to the home pose, then still, so the VLA learns to
stop after a placement while the VLM progress judge is still deciding.  A missed grasp is retried in
place up to ``oracle.max_regrasps`` times inside the same recorded episode (recovery demos); only
after that does the sub-task fail, the arm teleport home and a fresh attempt start.

With ``--phased`` every pick-and-place is recorded as three episodes with their own instruction
(grasp / lift / place, ``ScriptedPickPlace.run_phased``); the grasp and lift phases end with a short
hold (``oracle.phase_hold_s``) so the VLA learns to stop while the judge decides.  A phase is stored
only if it really succeeded (grasp/lift: the part came up with the gripper; place: ``check_item``).
After a failed attempt the arm returns home with ``sim.home_mode`` (default: joint move, no teleport).

Training-data variety (all off in configs/default.yaml, switched on with --override): ``randomization.scene_mix``
(sparse / dense / grid scenes with look-alike neighbours), ``randomization.lighting``,
``randomization.robot_init_jitter`` and ``oracle.diversify`` (per-pick motion + shove-and-recover demos).

Example:
  MUJOCO_GL=egl python scripts/collect_demos.py --episodes 50 --out data/taska_oracle_v0 \
      --repo-id local/taska_oracle_v0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from taska.data.export_lerobot import LeRobotEpisodeWriter
from taska.envs.gym_wrapper import TaskAGymEnv
from taska.oracle.scripted_pick_place import ScriptedPickPlace
from taska.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20, help="number of env resets (commands)")
    ap.add_argument("--out", type=str, required=True, help="dataset root directory")
    ap.add_argument("--repo-id", type=str, default="local/taska_oracle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episode-offset", type=int, default=0,
                    help="first episode number (env seed = seed * 100000 + offset + i); lets shards run in parallel")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[], help="dotted config overrides key=value")
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--no-videos", action="store_true")
    ap.add_argument("--max-subtask-retries", type=int, default=1,
                    help="fresh attempts after a failed sub-task (teleport home, not recorded as one episode)")
    ap.add_argument("--max-regrasps", type=int, default=None,
                    help="in-place regrasps inside one recorded episode (default: oracle.max_regrasps)")
    ap.add_argument("--phased", action="store_true",
                    help="record grasp / lift / place as separate episodes (see module docstring)")
    ap.add_argument("--dry-run", action="store_true",
                    help="run the oracle and write only taska_collect_stats.json (no LeRobotDataset)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.override)
    env = TaskAGymEnv(cfg)
    idle_tail_steps = int(round(float(cfg["oracle"]["idle_tail_s"]) * int(cfg["sim"]["control_freq"])))
    max_regrasps = args.max_regrasps if args.max_regrasps is not None else int(cfg["oracle"].get("max_regrasps", 0))
    oracle = ScriptedPickPlace(env, rng=np.random.default_rng(args.seed), action_noise=args.action_noise,
                               idle_tail_steps=idle_tail_steps, max_regrasps=max_regrasps,
                               diversify=cfg["oracle"].get("diversify"))
    cam = cfg["camera"]
    out = Path(args.out)
    writer = None
    if args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)   # LeRobotDataset.create requires a fresh root
        writer = LeRobotEpisodeWriter(out, args.repo_id, fps=int(cfg["sim"]["control_freq"]),
                                      height=cam["height"], width=cam["width"], use_videos=not args.no_videos)

    if args.phased:
        return collect_phased(args, cfg, env, oracle, writer, out)

    stats = dict(subtasks=0, saved=0, saved_after_regrasp=0, regrasps={}, reasons={}, commands=0,
                 commands_success=0, per_type={}, max_regrasps=max_regrasps)
    t0 = time.time()
    for ep in range(args.episodes):
        seed = args.seed * 100_000 + args.episode_offset + ep
        env.reset(seed=seed)
        cmd = env.command
        stats["commands"] += 1
        for k, pt in enumerate(cmd.subtasks()):
            res = None
            for attempt in range(args.max_subtask_retries + 1):
                res = oracle.run_subtask(pt, record=writer is not None)
                stats["subtasks"] += 1
                stats["reasons"][res.reason] = stats["reasons"].get(res.reason, 0) + 1
                d = stats["per_type"].setdefault(pt, {"n": 0, "ok": 0, "ok_after_regrasp": 0, "reasons": {}})
                d["n"] += 1
                d["ok"] += int(res.success)
                d["ok_after_regrasp"] += int(res.success and bool(res.regrasps))
                d["reasons"][res.reason] = d["reasons"].get(res.reason, 0) + 1
                for r in res.regrasps:
                    stats["regrasps"][r] = stats["regrasps"].get(r, 0) + 1
                if res.success:
                    break
                env.go_home()
            if res.success and not res.tail_complete:   # placed, but the horizon cut the idle tail
                stats["tail_truncated"] = stats.get("tail_truncated", 0) + 1
            elif res.success:
                if writer is not None:
                    writer.add_episode(res.frames, res.instruction,
                                       meta=dict(seed=seed, command=cmd.to_dict(), subtask_index=k,
                                                 part_type=pt, part_name=res.part_name, regrasps=res.regrasps,
                                                 highlight_color=(env.env.subtask or {}).get("highlight_color")))
                stats["saved"] += 1
                stats["saved_after_regrasp"] += int(bool(res.regrasps))
            env.end_subtask()
        if env.get_success_status()["success"]:
            stats["commands_success"] += 1
        print(f"[{ep + 1}/{args.episodes}] seed={seed} saved={stats['saved']} "
              f"subtask_ok={stats['saved']}/{stats['subtasks']} elapsed={time.time() - t0:.0f}s", flush=True)

    if writer is not None:
        writer.close()
    env.close()
    stats["elapsed_s"] = time.time() - t0
    with open(out / "taska_collect_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


def collect_phased(args, cfg, env, oracle, writer, out):
    hold = int(round(float(cfg["oracle"].get("phase_hold_s", 3.0)) * int(cfg["sim"]["control_freq"])))
    stats = dict(phased=True, phase_hold_steps=hold, subtasks=0, subtasks_ok=0, saved={}, reasons={}, commands=0,
                 commands_success=0, per_type={}, phase_len={}, home_steps=[], scene_modes={}, n_parts=[],
                 pushes=dict(armed=0, shoved=0, no_room=0, recoveries=0, grasp_ok_after_shove=0))
    t0 = time.time()
    for ep in range(args.episodes):
        seed = args.seed * 100_000 + args.episode_offset + ep
        env.reset(seed=seed)
        if oracle.diversify:      # per-command motion draws, the same whatever the shard layout
            oracle.rng = np.random.default_rng([seed, 1])
        cmd = env.command
        stats["commands"] += 1
        scene = dict(env.env.scene_info)
        stats["scene_modes"][scene["mode"]] = stats["scene_modes"].get(scene["mode"], 0) + 1
        stats["n_parts"].append(scene.get("n_parts", 0))
        for k, pt in enumerate(cmd.subtasks()):
            for attempt in range(args.max_subtask_retries + 1):
                res = oracle.run_phased(pt, record=writer is not None, grasp_hold_steps=hold, lift_hold_steps=hold)
                push = res.phases[0].info.get("push") if res.phases else None
                if push is not None:
                    stats["pushes"]["armed"] += 1
                    stats["pushes"]["no_room"] += int(push == "no_room")
                    if isinstance(push, dict):
                        stats["pushes"]["shoved"] += 1
                        stats["pushes"]["grasp_ok_after_shove"] += int(res.phases[0].ok)
                    stats["pushes"]["recoveries"] += int(res.phases[0].info.get("recoveries", 0))
                stats["subtasks"] += 1
                stats["subtasks_ok"] += int(res.success)
                stats["reasons"][res.reason] = stats["reasons"].get(res.reason, 0) + 1
                d = stats["per_type"].setdefault(pt, {"n": 0, "ok": 0, "reasons": {}})
                d["n"] += 1
                d["ok"] += int(res.success)
                d["reasons"][res.reason] = d["reasons"].get(res.reason, 0) + 1
                color = (env.env.subtask or {}).get("highlight_color")
                for ph in res.ok_phases():
                    stats["saved"][ph.phase] = stats["saved"].get(ph.phase, 0) + 1
                    stats["phase_len"].setdefault(ph.phase, []).append(ph.steps)
                    if writer is not None:
                        writer.add_episode(ph.frames, ph.instruction,
                                           meta=dict(seed=seed, command=cmd.to_dict(), subtask_index=k, attempt=attempt,
                                                     part_type=pt, part_name=res.part_name, phase=ph.phase,
                                                     highlight_color=color, scene=scene, **ph.info))
                if res.success:
                    break
                stats["home_steps"].append(env.go_home())
            env.end_subtask()
        if env.get_success_status()["success"]:
            stats["commands_success"] += 1
        print(f"[{ep + 1}/{args.episodes}] seed={seed} saved={stats['saved']} "
              f"subtask_ok={stats['subtasks_ok']}/{stats['subtasks']} elapsed={time.time() - t0:.0f}s", flush=True)

    if writer is not None:
        writer.close()
    env.close()
    stats["elapsed_s"] = time.time() - t0
    stats["phase_len_summary"] = {ph: dict(n=len(v), mean=float(np.mean(v)), p50=float(np.percentile(v, 50)),
                                           p99=float(np.percentile(v, 99)), max=int(max(v)))
                                  for ph, v in stats["phase_len"].items()}
    with open(out / "taska_collect_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("phase_len", "home_steps", "n_parts")}, indent=1))


if __name__ == "__main__":
    main()
