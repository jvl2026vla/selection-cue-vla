"""Reset the env, render the instruction monitor, and read it with the oracle or the VLM reader.
Prints the parsed command next to the ground truth (VLM debugging without SmolVLA).

  MUJOCO_GL=egl python scripts/read_monitor.py --seed 3 --orchestrator oracle --out docs/monitor_seed3.png
  CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl python scripts/read_monitor.py --seed 3 --orchestrator vlm
"""
from __future__ import annotations

import argparse
import json
import time

from taska.envs.gym_wrapper import TaskAGymEnv
from taska.orchestrator import CommandOrchestrator, make_monitor_reader
from taska.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1, help="consecutive seeds to read")
    ap.add_argument("--orchestrator", choices=["oracle", "vlm"], default="oracle")
    ap.add_argument("--vlm-model", type=str, default=None)
    ap.add_argument("--vlm-device", type=str, default=None)
    ap.add_argument("--out", type=str, default=None, help="save the monitor image(s) as PNG (path or prefix)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.override)
    env = TaskAGymEnv(cfg)
    reader = make_monitor_reader(args.orchestrator, env=env, vlm_cfg=cfg.get("vlm"),
                                 model_id=args.vlm_model, device=args.vlm_device)
    orch = CommandOrchestrator(env, reader)
    n_exact = 0
    for k in range(args.episodes):
        seed = args.seed + k
        env.reset(seed=seed)
        png = None
        if args.out:
            png = args.out if args.episodes == 1 else f"{args.out.rstrip('.png')}_seed{seed}.png"
        t0 = time.time()
        plan = orch.plan(save_png=png)
        acc = plan.accuracy(env.command)
        n_exact += int(acc["exact"])
        print(f"seed={seed}  ({time.time() - t0:.1f}s)")
        print("  truth :", json.dumps(env.command.as_counts()))
        print("  read  :", json.dumps(plan.read.counts()), "" if acc["exact"] else "  <-- MISMATCH")
        if plan.read.unmatched:
            print("  unmatched rows:", plan.read.unmatched)
        if plan.read.error:
            print("  error:", plan.read.error)
        if args.orchestrator == "vlm":
            print("  raw   :", plan.read.raw_text.replace("\n", " ")[:400])
        print("  subtasks:", plan.instructions())
    print(f"exact reads: {n_exact}/{args.episodes}")
    env.close()


if __name__ == "__main__":
    main()
