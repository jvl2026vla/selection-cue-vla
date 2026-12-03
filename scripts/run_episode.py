"""Run one full command episode with the scripted oracle acting as both orchestrator
and policy, logging per spec §11 (steps.jsonl, meta.json, video.mp4).

  MUJOCO_GL=egl python scripts/run_episode.py --seed 3 --run-dir runs/oracle_demo
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from taska.envs.gym_wrapper import TaskAGymEnv
from taska.oracle.scripted_pick_place import ScriptedPickPlace
from taska.utils.config import load_config
from taska.utils.logging import EpisodeLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", type=str, default="runs/oracle_demo")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.override)
    env = TaskAGymEnv(cfg)
    oracle = ScriptedPickPlace(env, rng=np.random.default_rng(args.seed))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    t0 = time.time()
    env.reset(seed=args.seed)
    cmd = env.command
    logger = EpisodeLogger(run_dir / "episodes" / f"seed{args.seed}", fps=cfg["sim"]["control_freq"])
    logger.start(seed=args.seed, command=cmd.to_dict())
    print("command:", cmd.instruction_text)
    subtask_results = []
    for k, pt in enumerate(cmd.subtasks()):
        res = oracle.run_subtask(pt)
        for fr in res.frames:
            logger.log_step(fr["obs"], fr["action"], instruction=res.instruction)
        subtask_results.append(dict(index=k, part_type=pt, success=res.success, reason=res.reason, steps=res.steps))
        print(f"  [{k}] {pt:14s} {'OK ' if res.success else 'FAIL'} {res.reason} ({res.steps} steps)")
        env.end_subtask()
    status = env.get_success_status()
    logger.finish(status=status, subtasks=subtask_results, elapsed_s=time.time() - t0)
    print("overall:", status["success"], status["reason"])
    print("logs:", logger.dir)
    env.close()


if __name__ == "__main__":
    main()
