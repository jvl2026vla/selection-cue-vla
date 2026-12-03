"""Closed-loop command execution: monitor read -> (VLA sub-task <-> progress judge) until done.

    reset -> orchestrator.plan()  (VLM reads the monitor once)    remaining = [flange, flange, hex]
    while remaining and the command budget lasts:
        VLA reset + "pick one <remaining[0]> ..."; judge.start() (reference image, arm at home)
        VLA acts every step; the judge runs back to back: a verdict on the image taken at step t
        takes effect at step t + ceil(latency * control_freq) (>= 1), then the next image is taken
          done    -> remaining.pop(0)
          failed  -> retry the same part
          no verdict within horizon_subtask steps -> retry the same part
        end_subtask()  (home pose, objects untouched)
    the episode ends when the judge has reported every part done, or the budget
    horizon_subtask * (total parts + horizon_command_extra) policy steps is used up.

The final success is always ``env.get_success_status()`` against the TRUE command.  Every verdict
is logged with the privileged ``OracleProgressJudge`` status of the same instant.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from taska.orchestrator.progress_judge import OracleProgressJudge


@dataclass
class LoopConfig:
    horizon_subtask: int = 300
    horizon_command_extra: int = 2
    control_freq: int = 10
    latency_s: Optional[float] = None     # None -> use each verdict's measured wall-clock latency

    @classmethod
    def from_cfg(cls, cfg: dict) -> "LoopConfig":
        return cls(horizon_subtask=int(cfg["sim"]["horizon_subtask"]),
                   horizon_command_extra=int(cfg["sim"].get("horizon_command_extra", 2)),
                   control_freq=int(cfg["sim"]["control_freq"]),
                   latency_s=(cfg.get("judge") or {}).get("latency_s"))


def latency_steps(latency_s: float, control_freq: int) -> int:
    """Policy steps that pass while a verdict is computed (at least 1)."""
    return max(1, int(math.ceil(float(latency_s) * control_freq - 1e-9)))


def run_command_episode(env, agent, orchestrator, judge, logger, loop: LoopConfig, seed: int,
                        save_monitor_image: bool = False, command: Optional[dict] = None) -> dict:
    obs, info = env.reset(seed=seed, options={"command": command} if command else None)
    truth = env.command
    logger.start(seed=seed, command=truth.to_dict())
    plan = orchestrator.plan(save_png=(logger.dir / "monitor.png") if save_monitor_image else None)
    read_acc = plan.accuracy(truth)
    remaining = list(plan.subtasks())
    budget = loop.horizon_subtask * (len(remaining) + loop.horizon_command_extra)
    truth_judge = judge if isinstance(judge, OracleProgressJudge) else OracleProgressJudge(env)

    used, attempts, verdicts = 0, [], []
    while remaining and used < budget:
        pt = remaining[0]
        instruction = env.begin_subtask(pt)
        agent.reset()
        obs = env.current_obs()
        judge.start(pt)
        if truth_judge is not judge:
            truth_judge.start(pt)

        def capture(step):
            j = judge.judge()
            t = j if truth_judge is judge else truth_judge.judge()
            lag = latency_steps(j.latency_s if loop.latency_s is None else loop.latency_s, loop.control_freq)
            return dict(j=j, truth=t.status, capture_step=step, apply_step=step + lag)

        steps, outcome, n_calls = 0, None, 1
        pending = capture(0)
        while True:
            if steps >= pending["apply_step"]:
                j = pending["j"]
                verdicts.append(dict(attempt=len(attempts), part_type=pt, status=j.status, truth=pending["truth"],
                                     capture_step=pending["capture_step"], apply_step=pending["apply_step"],
                                     latency_s=round(j.latency_s, 3), raw_text=j.raw_text, error=j.error))
                if j.status in ("done", "failed"):
                    outcome = j.status
                    break
                pending = capture(steps)
                n_calls += 1
            if steps >= loop.horizon_subtask:
                outcome = "timeout"
                break
            if used >= budget:
                outcome = "budget"
                break
            action = agent.act(obs, instruction)
            logger.log_step(obs, action, instruction=instruction)
            obs, _, _, _, info = env.step(action)
            steps += 1
            used += 1
        truth_done = bool(env.check_item(pt))
        env.end_subtask()
        attempts.append(dict(index=len(attempts), part_type=pt, outcome=outcome, steps=steps,
                             judge_calls=n_calls, truth_done_at_stop=truth_done))
        if outcome == "done":
            remaining.pop(0)

    end_reason = "judged_all_done" if not remaining else "budget"
    status = env.get_success_status()          # judged against the TRUE command
    judge_stats = summarize_verdicts(verdicts)
    monitor_read = dict(plan.read.to_dict(), **read_acc)
    logger.finish(status=status, attempts=attempts, verdicts=verdicts, judge=judge_stats, end_reason=end_reason,
                  steps_used=used, budget=budget, planned_command=plan.command.to_dict(),
                  monitor_read=monitor_read, orchestrator=orchestrator.reader.name, judge_name=judge.name)
    return dict(seed=seed, success=bool(status["success"]), reason=status["reason"], end_reason=end_reason,
                steps_used=used, budget=budget, attempts=attempts, judge=judge_stats, command=truth.to_dict(),
                planned_command=plan.command.to_dict(), monitor_read=read_acc, parse_error=plan.read.error,
                episode_dir=str(logger.dir))


def summarize_verdicts(verdicts) -> dict:
    """Judge verdicts vs the privileged status at the same capture instant."""
    confusion = Counter(f"{v['truth']}->{v['status']}" for v in verdicts)
    lat = [v["latency_s"] for v in verdicts]
    return dict(
        n=len(verdicts),
        agree=sum(v["status"] == v["truth"] for v in verdicts),
        premature_done=sum(v["status"] == "done" and v["truth"] != "done" for v in verdicts),
        false_failed=sum(v["status"] == "failed" and v["truth"] != "failed" for v in verdicts),
        confusion=dict(confusion),
        mean_latency_s=(sum(lat) / len(lat)) if lat else 0.0,
        errors=sum(v["error"] is not None for v in verdicts),
    )


__all__ = ["LoopConfig", "latency_steps", "run_command_episode", "summarize_verdicts"]
