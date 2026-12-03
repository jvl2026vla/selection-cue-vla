"""Evaluate a (fine-tuned) SmolVLA checkpoint on Task A in the closed loop (taska.orchestrator.closed_loop).

The orchestrator reads the instruction monitor once (``--orchestrator oracle`` = privileged ground
truth, ``vlm`` = Qwen2.5-VL on the monitorview image) and hands single-part sub-instructions to the
VLA.  While the VLA runs, a progress judge (``--judge oracle`` = privileged, ``vlm`` = Qwen2.5-VL on
the trayview image, default: same as --orchestrator) says in_progress / done / failed; done moves to
the next part, failed or a timeout resets the VLA and retries the same part.  The episode ends when
the judge has reported every part done or the command budget is used up.  The final command success
is always judged against the TRUE command, so misreads and wrong verdicts count as failures.

  MUJOCO_GL=egl python scripts/eval_smolvla.py --ckpt outputs/smolvla_taska/checkpoints/last/pretrained_model \
      --episodes 20 --run-dir runs/eval_smolvla_v0 --n-action-steps 10
  CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl python scripts/eval_smolvla.py --ckpt ... --orchestrator vlm --save-monitor-image

With ``--phased`` every part is handed to the VLA as three commands (grasp -> lift -> place,
taska.orchestrator.phase_loop), each judged on its own (``--judge oracle|vlm|gated`` -> OraclePhaseJudge /
VLMPhaseJudge / GatedPhaseJudge, whose judging moments come from the robot state); ``--planner fixed|vlm``
decides who writes that plan.  ``--ckpt oracle`` drives the arm
with the privileged OraclePhaseAgent instead of a VLA (tests the judge and the loop alone).

``--cases cases.json`` runs a fixed list of test cases instead of ``--episodes`` / ``--seed``: a JSON list of
{"seed": env seed, "command": {"items": [{"part_type", "quantity"}, ...], "instruction_text"}} (scripts/make_test_cases.py).

Logs follow spec §11.4:  runs/{run_id}/config.yaml, episodes/{id}/{meta.json,steps.jsonl,video.mp4[,monitor.png]}, summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from taska.envs.gym_wrapper import IMAGE_KEYS, TaskAGymEnv
from taska.orchestrator import (CommandOrchestrator, LoopConfig, make_monitor_reader, make_progress_judge,
                                run_command_episode)
from taska.orchestrator.vlm_backend import make_vlm_backend
from taska.utils.config import load_config
from taska.utils.episode_video import write_run_index
from taska.utils.logging import EpisodeLogger


def load_policy(ckpt: str, device: str, n_action_steps: int | None):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(ckpt)
    if n_action_steps is not None:
        policy.config.n_action_steps = int(n_action_steps)
    policy.config.device = device
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def obs_to_batch(obs: dict, task: str, device: str) -> dict:
    batch = {}
    for key in IMAGE_KEYS.values():
        img = torch.from_numpy(np.ascontiguousarray(obs[key]))          # (H, W, 3) uint8
        batch[key] = img.permute(2, 0, 1).unsqueeze(0).float().div(255.0)
    batch["observation.state"] = torch.from_numpy(np.asarray(obs["observation.state"], np.float32)).unsqueeze(0)
    batch["task"] = [task]
    return batch


class SmolVLAAgent:
    def __init__(self, ckpt: str, device: str = "cuda", n_action_steps: int | None = None):
        self.device = device
        self.policy, self.pre, self.post = load_policy(ckpt, device, n_action_steps)

    def reset(self):
        self.policy.reset()   # clears the action-chunk queue ("VLA 초기화" between sub-tasks)

    @torch.no_grad()
    def act(self, obs: dict, task: str) -> np.ndarray:
        batch = self.pre(obs_to_batch(obs, task, self.device))
        action = self.policy.select_action(batch)
        action = self.post(action)
        return action.squeeze(0).detach().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--cases", type=str, default=None, help="JSON list of {seed, command} test cases (overrides --episodes)")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--run-dir", type=str, default="runs/eval_smolvla")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--n-action-steps", type=int, default=None, help="actions executed per chunk (default: ckpt config)")
    ap.add_argument("--orchestrator", choices=["oracle", "vlm"], default="oracle",
                    help="oracle: privileged command; vlm: read the monitor with the configured VLM")
    ap.add_argument("--judge", choices=["oracle", "vlm", "gated"], default=None,
                    help="progress judge (default: same as --orchestrator)")
    ap.add_argument("--judge-latency-s", type=float, default=None,
                    help="fixed judge latency in seconds (default: judge.latency_s, null = measured)")
    ap.add_argument("--vlm-model", type=str, default=None, help="override vlm.model_id")
    ap.add_argument("--vlm-device", type=str, default=None, help="override vlm.device")
    ap.add_argument("--save-monitor-image", action="store_true", help="save monitor.png per episode")
    ap.add_argument("--phased", action="store_true", help="grasp / lift / place as separate judged commands")
    ap.add_argument("--planner", choices=["fixed", "vlm"], default="fixed", help="--phased: who writes the plan")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.override)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({"env": cfg, "eval": vars(args)}, f)

    env = TaskAGymEnv(cfg)
    judge_kind = args.judge or args.orchestrator
    backend = None
    if args.orchestrator == "vlm" or judge_kind in ("vlm", "gated") or (args.phased and args.planner == "vlm"):   # one shared model
        backend = make_vlm_backend(cfg.get("vlm"), model_id=args.vlm_model, device=args.vlm_device)
    reader = make_monitor_reader(args.orchestrator, env=env, vlm_cfg=cfg.get("vlm"), backend=backend)
    orchestrator = CommandOrchestrator(env, reader)
    if args.phased:
        from taska.orchestrator.phase_judge import make_phase_judge
        from taska.orchestrator.phase_loop import PhaseLoopConfig, run_phased_episode
        from taska.orchestrator.planner import make_planner
        judge = make_phase_judge(judge_kind, env, backend=backend, judge_cfg=cfg.get("judge"))
        planner = make_planner(args.planner, backend=backend)
        loop = PhaseLoopConfig.from_cfg(cfg)
    else:
        judge = make_progress_judge(judge_kind, env, backend=backend, judge_cfg=cfg.get("judge"))
        loop = LoopConfig.from_cfg(cfg)
    if args.judge_latency_s is not None:
        loop.latency_s = args.judge_latency_s
    if args.ckpt == "oracle":
        from taska.oracle.phase_agent import OraclePhaseAgent
        agent = OraclePhaseAgent(env, rng=np.random.default_rng(args.seed))
    else:
        agent = SmolVLAAgent(args.ckpt, args.device, args.n_action_steps)
    cases = json.loads(Path(args.cases).read_text()) if args.cases else None
    if cases is not None:
        args.episodes = len(cases)
    results = []
    t0 = time.time()
    for ep in range(args.episodes):
        seed = int(cases[ep]["seed"]) if cases is not None else args.seed + ep
        command = cases[ep]["command"] if cases is not None else None
        logger = EpisodeLogger(run_dir / "episodes" / f"ep{ep:04d}_seed{seed}", fps=cfg["sim"]["control_freq"],
                               annotated_dir=run_dir / "videos", horizon=loop.horizon_subtask)
        if args.phased:
            r = run_phased_episode(env, agent, orchestrator, planner, judge, logger, loop, seed,
                                   save_monitor_image=args.save_monitor_image, command=command)
        else:
            r = run_command_episode(env, agent, orchestrator, judge, logger, loop, seed,
                                    save_monitor_image=args.save_monitor_image, command=command)
        results.append(r)
        write_run_index(run_dir)
        n_ok = sum(x["success"] for x in results)
        n_read_ok = sum(x["monitor_read"]["exact"] for x in results)
        print(f"[{ep + 1}/{args.episodes}] seed={seed} success={r['success']} ({r['reason']}) "
              f"end={r['end_reason']} steps={r['steps_used']}/{r['budget']} attempts={len(r['attempts'])} "
              f"judge_agree={r['judge']['agree']}/{r['judge']['n']} premature_done={r['judge']['premature_done']} "
              f"read_exact={r['monitor_read']['exact']} ok={n_ok}/{len(results)} read_ok={n_read_ok}/{len(results)} "
              f"elapsed={time.time() - t0:.0f}s", flush=True)

    n = len(results)
    attempts = [a for r in results for a in r["attempts"]]
    verdict_keys = ("n", "agree", "premature_done", "false_failed", "errors")
    summary = dict(
        n_episodes=n,
        orchestrator=args.orchestrator,
        judge=judge_kind,
        latency_s=loop.latency_s,
        command_success_rate=float(np.mean([r["success"] for r in results])),
        end_reasons={k: sum(r["end_reason"] == k for r in results) for k in ("judged_all_done", "budget")},
        mean_steps_used=float(np.mean([r["steps_used"] for r in results])),
        attempts=dict(
            n=len(attempts),
            outcomes=dict(sorted(Counter(a["outcome"] for a in attempts).items())),
            truth_done_at_stop=sum(a["truth_done_at_stop"] for a in attempts),
        ),
        verdicts={k: int(sum(r["judge"][k] for r in results)) for k in verdict_keys},
        monitor_read=dict(
            n=n,
            exact=int(sum(r["monitor_read"]["exact"] for r in results)),
            exact_rate=float(np.mean([r["monitor_read"]["exact"] for r in results])),
            type_set_rate=float(np.mean([r["monitor_read"]["type_set_match"] for r in results])),
            pair_precision=float(np.mean([r["monitor_read"]["pair_precision"] for r in results])),
            pair_recall=float(np.mean([r["monitor_read"]["pair_recall"] for r in results])),
            parse_failures=int(sum(r["parse_error"] is not None for r in results)),
        ),
        per_part_type={},
        elapsed_s=time.time() - t0,
        episodes=results,
    )
    if args.phased:
        summary["phased"] = True
        summary["planner"] = args.planner
        summary["plan_fallbacks"] = sum(bool(r["plan"].get("fallback")) for r in results)
        summary["verdicts_by_phase"] = {}
        for ph in ("grasp", "lift", "place"):
            conf = Counter()
            for r in results:
                conf.update(r["judge"]["by_phase"][ph]["confusion"])
            summary["verdicts_by_phase"][ph] = dict(conf)
        summary["phase_outcomes"] = {}
        for a in attempts:
            for p in a["phases"]:
                d = summary["phase_outcomes"].setdefault(p["phase"], Counter())
                d[f"{p['outcome']}|truth={p['truth_at_stop']}"] += 1
        summary["home_steps_mean"] = float(np.mean([a["home_steps"] for a in attempts])) if attempts else 0.0
    for a in attempts:
        d = summary["per_part_type"].setdefault(a["part_type"], {"attempts": 0, "judged_done": 0, "truth_done": 0})
        d["attempts"] += 1
        d["judged_done"] += int(a["outcome"] == "done")
        d["truth_done"] += int(a["truth_done_at_stop"])
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=1))
    env.close()


if __name__ == "__main__":
    main()
