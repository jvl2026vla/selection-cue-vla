"""Run the VLM phase judge on the labelled probe captures (scripts/make_phase_judge_probe.py) and compare its
verdicts with the privileged labels, for several (phase, judge camera, image size) settings.

  CUDA_VISIBLE_DEVICES=2 python scripts/eval_phase_judge_probe.py --probe data/phase_judge_probe \
      --out runs/phase_judge_probe --settings grasp:wrist:2560x1440 grasp:tray:2560x1440 lift:box:2560x1440 ...

A setting is ``phase:view:WxH`` (view = tray | box | wrist; place always uses the tray pair).  With a
``:plan`` suffix the judge asks the success / failure questions the VLM planner wrote for that part kind
(``--plan-checks``, made by VLMPhasePlanner on single-kind orders) instead of the hand-written questions.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from taska.orchestrator.phase_judge import VLMPhaseJudge
from taska.orchestrator.planner import PlanStep
from taska.orchestrator.vlm_backend import make_vlm_backend
from taska.utils.config import load_config

DEFAULT_SETTINGS = [
    "grasp:tray:2560x1440", "grasp:tray:960x540", "grasp:wrist:2560x1440", "grasp:wrist:960x540",
    "grasp:box:2560x1440",
    "lift:tray:2560x1440", "lift:box:2560x1440", "lift:box:960x540", "lift:wrist:2560x1440",
    "place:tray:2560x1440", "place:tray:960x540",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--settings", nargs="+", default=DEFAULT_SETTINGS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan-checks", default="runs/phase_judge_probe_plan_checks.json")
    args = ap.parse_args()
    plan_checks = json.loads(Path(args.plan_checks).read_text()) if Path(args.plan_checks).exists() else {}

    cfg = load_config()
    backend = make_vlm_backend(cfg["vlm"])
    judge = VLMPhaseJudge(env=None, backend=backend)
    probe = Path(args.probe)
    rows = [json.loads(l) for l in open(probe / "labels.jsonl")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(rid, view, size):
        im = Image.open(probe / "images" / f"{rid}_{view}.jpg").convert("RGB")
        return np.asarray(im if im.size == size else im.resize(size, Image.BILINEAR))

    done = set()
    vpath = out / "verdicts.jsonl"
    results = []
    if vpath.exists():                       # resume
        results = [json.loads(l) for l in open(vpath)]
        done = {(r["setting"], r["id"]) for r in results}
    f = open(vpath, "a")
    for st in args.settings:
        phase, view, sz, *mode = st.split(":")
        size = tuple(int(v) for v in sz.split("x"))
        use_plan = bool(mode) and mode[0] == "plan"
        todo = [r for r in rows if r["phase"] == phase and (st, r["id"]) not in done]
        for i, r in enumerate(todo):
            judge.part_type, judge.phase = r["part_type"], phase
            judge.step = None
            if use_plan:
                c = plan_checks[r["part_type"]][phase]
                judge.step = PlanStep(r["part_type"], phase, c["success_check"], c["failure_check"])
            ref = load(r["ref"], "tray", size) if phase == "place" else None
            j = judge.judge_image(load(r["id"], view, size), ref_image=ref, view=view)
            rec = dict(setting=st, id=r["id"], phase=phase, scenario=r["scenario"], truth=r["truth"],
                       status=j.status, latency_s=round(j.latency_s, 3), raw=j.raw_text, error=j.error)
            results.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"{st} {i + 1}/{len(todo)}", flush=True)
    f.close()

    summary = {}
    for st in args.settings:
        rs = [r for r in results if r["setting"] == st]
        if not rs:
            continue
        by_scn = defaultdict(Counter)
        for r in rs:
            by_scn[r["scenario"]][f"{r['truth']}->{r['status']}"] += 1
        truth_n = Counter(r["truth"] for r in rs)
        summary[st] = dict(
            n=len(rs), agree=sum(r["truth"] == r["status"] for r in rs),
            truth_counts=dict(truth_n),
            done_recall=f"{sum(r['truth'] == 'done' and r['status'] == 'done' for r in rs)}/{truth_n['done']}",
            failed_recall=f"{sum(r['truth'] == 'failed' and r['status'] == 'failed' for r in rs)}/{truth_n['failed']}",
            false_done=sum(r["status"] == "done" and r["truth"] != "done" for r in rs),
            false_failed=sum(r["status"] == "failed" and r["truth"] != "failed" for r in rs),
            latency_mean=round(float(np.mean([r["latency_s"] for r in rs])), 2),
            confusion_by_scenario={k: dict(v) for k, v in sorted(by_scn.items())},
            errors=sum(r["error"] is not None for r in rs),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for st, s in summary.items():
        print(st, {k: v for k, v in s.items() if k != "confusion_by_scenario"})
        for k, v in s["confusion_by_scenario"].items():
            print("     ", k, v)


if __name__ == "__main__":
    main()
