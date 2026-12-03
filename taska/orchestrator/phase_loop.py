"""Phased closed loop: monitor read -> plan -> for every part grasp -> lift -> place, each phase a separate
VLA command with its own judge verdict.

    reset -> orchestrator.plan()      (VLM reads the monitor once)
          -> planner.plan(command)    [[grasp, lift, place] of part 1, [...] of part 2, ...]
    for every part, while the command budget lasts:
        begin_subtask(part)           (highlight colour of this attempt)
        for phase in the part's steps:
            begin_phase(phase); VLA reset + phase instruction; judge.start(part, phase)
            the VLA acts every step; from ``min_judge_step`` on the judge runs back to back: a verdict on
            the image taken at step t takes effect at step t + ceil(latency * control_freq); a done / failed
            verdict acts once it came ``confirm[status]`` times in a row (default 1)
              done    -> next phase
              failed  -> the attempt ends
              no verdict within horizon_phase[phase] steps -> the attempt ends (timeout)
        the arm returns home with ``sim.home_mode`` (default: a joint-space move, no teleport); its steps are
        logged (video) and, with ``count_home_steps``, counted against the budget
        all phases done -> next part; otherwise the same part starts over from its first phase
    the episode ends when every part has been judged placed, or the budget
    horizon_subtask * (parts + horizon_command_extra) steps is used up.

Final success is always ``env.get_success_status()`` against the TRUE command.  Every verdict is logged with
the privileged ``OraclePhaseJudge`` status of the same instant.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from taska.orchestrator.closed_loop import latency_steps
from taska.orchestrator.phase_judge import OraclePhaseJudge
from taska.orchestrator.planner import group_by_part


@dataclass
class PhaseLoopConfig:
    horizon_phase: Dict[str, int] = field(default_factory=lambda: {"grasp": 200, "lift": 100, "place": 300})
    horizon_subtask: int = 300
    horizon_command_extra: int = 2
    control_freq: int = 10
    latency_s: Optional[float] = None     # None -> each verdict's measured wall-clock latency
    min_judge_step: int = 10              # first capture once the VLA has acted for one action chunk
    count_home_steps: bool = True
    confirm: Dict[str, int] = field(default_factory=lambda: {"done": 1, "failed": 1})   # same verdict N times in a row

    @classmethod
    def from_cfg(cls, cfg: dict) -> "PhaseLoopConfig":
        j = cfg.get("judge") or {}
        return cls(horizon_phase=dict(cfg["sim"]["horizon_phase"]),
                   horizon_subtask=int(cfg["sim"]["horizon_subtask"]),
                   horizon_command_extra=int(cfg["sim"].get("horizon_command_extra", 2)),
                   control_freq=int(cfg["sim"]["control_freq"]), latency_s=j.get("latency_s"),
                   min_judge_step=int(j.get("min_step", 10)),
                   count_home_steps=bool(cfg["sim"].get("count_home_steps", True)),
                   confirm=dict({"done": 1, "failed": 1}, **(j.get("confirm") or {})))


def run_phased_episode(env, agent, orchestrator, planner, judge, logger, loop: PhaseLoopConfig, seed: int,
                       save_monitor_image: bool = False, command: Optional[dict] = None) -> dict:
    obs, info = env.reset(seed=seed, options={"command": command} if command else None)
    truth = env.command
    logger.start(seed=seed, command=truth.to_dict())
    plan = orchestrator.plan(save_png=(logger.dir / "monitor.png") if save_monitor_image else None)
    read_acc = plan.accuracy(truth)
    pl = planner.plan(plan.command)
    groups = group_by_part(pl["steps"])
    budget = loop.horizon_subtask * (len(groups) + loop.horizon_command_extra)
    truth_judge = judge if isinstance(judge, OraclePhaseJudge) else OraclePhaseJudge(env)
    if hasattr(judge, "reset_episode"):
        judge.reset_episode()

    used, gi, attempts, verdicts = 0, 0, [], []
    while gi < len(groups) and used < budget:
        group = groups[gi]
        pt = group[0].part_type
        env.begin_subtask(pt)
        att = dict(index=len(attempts), part_index=gi, part_type=pt, phases=[], outcome=None, steps=0)
        failed_phase, outcome = None, None
        for spec in group:
            ph = spec.phase
            instruction = env.begin_phase(ph)
            agent.reset()
            obs = env.current_obs()
            judge.start(pt, ph, spec)
            if truth_judge is not judge:
                truth_judge.start(pt, ph)

            def capture(step):
                j = judge.judge()
                t = j if truth_judge is judge else truth_judge.judge()
                lag = latency_steps(j.latency_s if loop.latency_s is None else loop.latency_s, loop.control_freq) \
                    if j.called else 1           # a gate check without a model call only waits for the next step
                return dict(j=j, truth=t.status, truth_state=t.parsed, capture_step=step, apply_step=step + lag)

            steps, outcome, n_calls, pending, last, streak = 0, None, 0, None, None, 0
            horizon = int(loop.horizon_phase[ph])
            # grasp: the box part nearest (xy) to the hand the first time it closes low over the box (privileged,
            # logged only; = the target of scripts/probe_language_grounding.py)
            raw = env.env if hasattr(env, "env") else env
            box_parts = [p.name for p in raw.parts if raw.in_box(p.name)] if ph == "grasp" else []
            target = {}
            while True:
                if pending is None and steps >= loop.min_judge_step:
                    pending, n_calls = capture(steps), n_calls + 1
                if pending is not None and steps >= pending["apply_step"]:
                    j = pending["j"]
                    streak = streak + 1 if j.status == last else 1
                    last = j.status
                    verdicts.append(dict(attempt=att["index"], part_index=gi, part_type=pt, phase=ph, status=j.status,
                                         truth=pending["truth"], capture_step=pending["capture_step"],
                                         apply_step=pending["apply_step"], latency_s=round(j.latency_s, 3),
                                         raw_text=j.raw_text, error=j.error, truth_state=pending["truth_state"],
                                         called=j.called,
                                         parsed=j.parsed if j.called and truth_judge is not judge else None))
                    if j.status in ("done", "failed") and streak >= int(loop.confirm.get(j.status, 1)):
                        outcome = j.status
                        break
                    pending, n_calls = capture(steps), n_calls + 1
                if steps >= horizon:
                    outcome = "timeout"
                    break
                if used >= budget:
                    outcome = "budget"
                    break
                action = agent.act(obs, instruction)
                logger.log_step(obs, action, instruction=instruction,
                                extra=dict(attempt=att["index"], part_index=gi, phase=ph, phase_step=steps,
                                           horizon=horizon, verdict=last))
                obs, _, _, _, info = env.step(action)
                steps += 1
                used += 1
                if box_parts and not target and action[6] > 0 and raw.eef_pos()[2] < raw.box_floor_top[2] + 0.08:
                    eef = raw.eef_pos()
                    d = {n: float(np.linalg.norm(raw.part_grasp_point(n)[:2] - eef[:2])) for n in box_parts}
                    n = min(d, key=d.get)
                    target = dict(target=n, target_type=raw.part_by_name[n].part_type, target_dist=round(d[n], 4),
                                  target_step=steps)
            stop = truth_judge.judge()
            att["phases"].append(dict(phase=ph, outcome=outcome, steps=steps, judge_calls=n_calls,
                                      truth_at_stop=stop.status, **target,
                                      **(dict(held_types=(stop.parsed or {}).get("held_types")) if ph == "grasp" else {})))
            att["steps"] += steps
            if outcome != "done":
                failed_phase = ph
                break
        att["truth_done_at_stop"] = bool(env.check_item(pt))
        att["outcome"] = "done" if failed_phase is None else f"{failed_phase}_{outcome}"

        def home_frame():
            logger.log_step(env.current_obs(), np.zeros(7, np.float32), instruction="(home)",
                            extra=dict(attempt=att["index"], part_index=gi, phase="home"))

        att["home_steps"] = int(env.go_home(on_step=home_frame))
        env.end_subtask(go_home=False)
        att["steps"] += att["home_steps"]
        if loop.count_home_steps:
            used += att["home_steps"]
        attempts.append(att)
        if failed_phase is None:
            gi += 1

    end_reason = "judged_all_done" if gi >= len(groups) else "budget"
    status = env.get_success_status()
    judge_stats = summarize_phase_verdicts(verdicts)
    monitor_read = dict(plan.read.to_dict(), **read_acc)
    plan_log = dict(planner=planner.name, steps=[s.to_dict() for s in pl["steps"]], raw_text=pl.get("raw_text", ""),
                    error=pl.get("error"), fallback=pl.get("fallback", False))
    logger.finish(status=status, attempts=attempts, verdicts=verdicts, judge=judge_stats, end_reason=end_reason,
                  steps_used=used, budget=budget, planned_command=plan.command.to_dict(), plan=plan_log,
                  monitor_read=monitor_read, orchestrator=orchestrator.reader.name, judge_name=judge.name,
                  phased=True)
    return dict(seed=seed, success=bool(status["success"]), reason=status["reason"], end_reason=end_reason,
                steps_used=used, budget=budget, attempts=attempts, judge=judge_stats, command=truth.to_dict(),
                planned_command=plan.command.to_dict(), monitor_read=read_acc, parse_error=plan.read.error,
                plan=plan_log, episode_dir=str(logger.dir))


def summarize_phase_verdicts(verdicts) -> dict:
    out = dict(n=len(verdicts), agree=sum(v["status"] == v["truth"] for v in verdicts),
               premature_done=sum(v["status"] == "done" and v["truth"] != "done" for v in verdicts),
               false_failed=sum(v["status"] == "failed" and v["truth"] != "failed" for v in verdicts),
               errors=sum(v["error"] is not None for v in verdicts),
               mean_latency_s=float(np.mean([v["latency_s"] for v in verdicts])) if verdicts else 0.0,
               model_calls=sum(v.get("called", True) for v in verdicts),
               by_phase={})
    for ph in ("grasp", "lift", "place"):
        vs = [v for v in verdicts if v["phase"] == ph]
        called = [v for v in vs if v.get("called", True)]
        out["by_phase"][ph] = dict(n=len(vs), agree=sum(v["status"] == v["truth"] for v in vs),
                                   confusion=dict(Counter(f"{v['truth']}->{v['status']}" for v in vs)),
                                   model_calls=len(called),
                                   called_confusion=dict(Counter(f"{v['truth']}->{v['status']}" for v in called)),
                                   mean_latency_s=float(np.mean([v["latency_s"] for v in called])) if called else 0.0)
    return out


__all__ = ["PhaseLoopConfig", "run_phased_episode", "summarize_phase_verdicts"]
