"""Image-judgement tests for a VLM backend (Qwen2.5-VL, Gemma 4, ...): the questions and images the Qwen judge was
probed with, scored one way, so that models can be compared.

tests
  phase      the hand-written phase questions of VLMPhaseJudge on the full 2560x1440 judge cameras
             (data/phase_judge_probe: 45 scenes, 410 labelled captures; one setting per phase:view)
  fingers    wrist crop around the finger tips, one categorical question (FINGERS_PROMPT): open / holding /
             closed_empty.  Truth from the simulator: a part held -> holding, finger gap > open - 1 cm -> open,
             else closed_empty (grasp and lift captures)
  identity   wrist crop with a part between the fingers: which of the five kinds (ID_PROMPT)
  traycount  tray crop with everything outside the tray painted white, list the objects then count them
             (TRAY_LIST_PROMPT): runs/tray_count_test (60 random trays, 0-3 parts) + data/tray_count_hard (4 single
             parts a plain count called 0)

  CUDA_VISIBLE_DEVICES=1,3 python scripts/vlm_image_tests.py --out runs/vlm_tests_gemma4_e4b \
      --override vlm.model_id=google/gemma-4-E4B-it vlm.device=auto "vlm.max_memory={0: 9GiB, 1: 13GiB}"
  python scripts/vlm_image_tests.py --out runs/vlm_tests_qwen25vl7b --from-qwen-logs   # rescore the old Qwen runs

Answers go to <out>/results.jsonl (an interrupted run resumes), scores to <out>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from taska.orchestrator.monitor_reader import match_part_name
from taska.orchestrator.phase_judge import FINGERS_PROMPT, ID_PROMPT, TRAY_LIST_PROMPT, VLMPhaseJudge
from taska.orchestrator.progress_judge import _as_int, parse_judge_json

PROBE = Path("data/phase_judge_probe")
TRAY_RANDOM = Path("runs/tray_count_test")
TRAY_HARD = Path("data/tray_count_hard")
WRIST_CROP = (480, 700, 2080, 1230)            # finger tips in the 2560x1440 wrist image (= phase_judge.WRIST_CROP)
TRAY_CROP0 = (860, 480)                        # tray crops are trayview[480:1330, 860:1940]
TRAY_RIM = [(1370, 526), (931, 886), (1520, 1260), (1860, 717)]      # tray rim corners in the 2560x1440 trayview
PHASE_SETTINGS = ["grasp:wrist", "grasp:tray", "lift:box", "lift:wrist", "lift:tray", "place:tray"]
OPEN_WIDTH = 0.0785 - 0.01                     # TaskAEnv.GRIP_OPEN_WIDTH - 1 cm
TESTS = ["phase", "fingers", "identity", "traycount"]


def load_probe(rid: str, view: str, crop=None) -> np.ndarray:
    im = Image.open(PROBE / "images" / f"{rid}_{view}.jpg").convert("RGB")
    return np.asarray(im.crop(crop) if crop else im)


def paint_outside_tray(img: np.ndarray, grow: int = 15) -> np.ndarray:
    mask = Image.new("L", (img.shape[1], img.shape[0]), 0)
    c = np.array(TRAY_RIM, float) - TRAY_CROP0
    ctr = c.mean(0)
    c = ctr + (c - ctr) * (1 + grow / np.linalg.norm(c - ctr, axis=1, keepdims=True))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in c], fill=255)
    out = img.copy()
    out[np.asarray(mask) == 0] = 255
    return out


def fingers_truth(state: dict) -> str:
    if state.get("held"):
        return "holding"
    return "open" if state["width"] > OPEN_WIDTH else "closed_empty"


def tray_items():
    items = [dict(id=p.stem, path=str(p), truth=1) for p in sorted(TRAY_HARD.glob("*.png"))]
    for r in json.load(open(TRAY_RANDOM / "results.json")):
        if r["view"] == "side":
            items.append(dict(id=str(r["seed"]), path=str(TRAY_RANDOM / "images" / f"{r['seed']}_side.jpg"),
                              truth=r["truth"]))
    return items


def run(args, out: Path) -> None:
    from taska.orchestrator.vlm_backend import make_vlm_backend
    from taska.utils.config import load_config

    cfg = load_config(args.config, args.override)
    backend = make_vlm_backend(cfg["vlm"])
    judge = VLMPhaseJudge(env=None, backend=backend)
    rows = [json.loads(l) for l in open(PROBE / "labels.jsonl")]
    rpath = out / "results.jsonl"
    done = {(r["test"], r["setting"], r["id"]) for r in map(json.loads, open(rpath))} if rpath.exists() else set()
    f = open(rpath, "a")

    def record(test, setting, item_id, truth, raw, t0, **kw):
        rec = dict(test=test, setting=setting, id=item_id, truth=truth, raw=raw,
                   latency_s=round(time.time() - t0, 3), **kw)
        f.write(json.dumps(rec) + "\n")
        f.flush()

    def ask(images, prompt, max_new_tokens):
        t0 = time.time()
        return backend.generate(images, prompt, max_new_tokens), t0

    if "phase" in args.tests:
        for st in PHASE_SETTINGS:
            phase, view = st.split(":")
            for r in rows:
                if r["phase"] != phase or ("phase", st, r["id"]) in done:
                    continue
                judge.part_type, judge.phase, judge.step = r["part_type"], phase, None
                ref = load_probe(r["ref"], "tray") if phase == "place" else None
                t0 = time.time()
                j = judge.judge_image(load_probe(r["id"], view), ref_image=ref, view=view)
                if j.error and j.error.startswith("VLM generation failed"):   # the judge swallows it (in_progress)
                    raise RuntimeError(j.error)
                record("phase", st, r["id"], r["truth"], j.raw_text, t0, status=j.status, scenario=r["scenario"])
            print("phase", st, "done", flush=True)
    if "fingers" in args.tests:
        for r in rows:
            if r["phase"] in ("grasp", "lift") and ("fingers", "wrist_crop", r["id"]) not in done:
                raw, t0 = ask([load_probe(r["id"], "wrist", WRIST_CROP)], FINGERS_PROMPT, 60)
                record("fingers", "wrist_crop", r["id"], fingers_truth(r["state"]), raw, t0, scenario=r["scenario"])
        print("fingers done", flush=True)
    if "identity" in args.tests:
        for r in rows:
            held = r["state"].get("held_types") or []
            if r["phase"] in ("grasp", "lift") and held and ("identity", r["phase"], r["id"]) not in done:
                raw, t0 = ask([load_probe(r["id"], "wrist", WRIST_CROP)], ID_PROMPT, 60)
                record("identity", r["phase"], r["id"], held[0], raw, t0, scenario=r["scenario"])
        print("identity done", flush=True)
    if "traycount" in args.tests:
        for it in tray_items():
            if ("traycount", "masked_list", it["id"]) not in done:
                img = paint_outside_tray(np.asarray(Image.open(it["path"]).convert("RGB")))
                raw, t0 = ask([img], TRAY_LIST_PROMPT, 120)
                record("traycount", "masked_list", it["id"], it["truth"], raw, t0)
        print("traycount done", flush=True)
    f.close()


def from_qwen_logs(out: Path) -> None:
    """The same records from the Qwen2.5-VL-7B probe runs of 2026-09-29 (identical images and prompts)."""
    rows = {r["id"]: r for r in map(json.loads, open(PROBE / "labels.jsonl"))}
    recs = []
    for v in map(json.loads, open("runs/phase_judge_probe/verdicts.jsonl")):
        phase, view, size = v["setting"].split(":")[:3]
        if size == "2560x1440" and f"{phase}:{view}" in PHASE_SETTINGS:
            recs.append(dict(test="phase", setting=f"{phase}:{view}", id=v["id"], truth=v["truth"], raw=v["raw"],
                             latency_s=v["latency_s"], status=v["status"], scenario=v["scenario"]))
    for v in map(json.loads, open("runs/phase_judge_probe_crop/verdicts.jsonl")):
        r = rows.get(v["id"])
        if v["setting"] in ("grasp_wristcrop", "lift_wristcrop"):
            recs.append(dict(test="fingers", setting="wrist_crop", id=v["id"], truth=fingers_truth(r["state"]),
                             raw=v["raw"], latency_s=v["latency_s"], scenario=v["scenario"]))
        elif v["setting"] == "grasp_wristid":
            recs.append(dict(test="identity", setting="grasp", id=v["id"], truth=r["state"]["held_types"][0],
                             raw=v["raw"], latency_s=v["latency_s"], scenario=v["scenario"]))
    for v in json.load(open("runs/tray_mask_test.json")):
        if v["var"] == "mask_list":
            name = {"replay_10004": "replay_10004_side", "replay_10017": "replay_10017_side",
                    "s60018_place_retreated": "s60018_place_retreated_crop",
                    "s60033_place_home_after": "s60033_place_home_after_crop"}.get(v["name"], v["name"])
            recs.append(dict(test="traycount", setting="masked_list", id=name, truth=v["truth"], raw=v["raw"],
                             latency_s=v["latency_s"]))
    with open(out / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def answer(r: dict):
    """The scored answer of one record."""
    p = parse_judge_json(r["raw"]) or {}
    if r["test"] == "phase":
        return r["status"]
    if r["test"] == "fingers":
        return str(p.get("fingers", "")).strip().lower() or None
    if r["test"] == "identity":
        return match_part_name(str(p.get("part", "")))[0]
    return _as_int(p.get("parts_in_tray"))


def summarize(out: Path) -> dict:
    recs = [json.loads(l) for l in open(out / "results.jsonl")]
    groups = defaultdict(list)
    for r in recs:
        groups[(r["test"], r["setting"])].append(r)
    summary = {}
    for (test, st), rs in groups.items():
        ans = [answer(r) for r in rs]
        s = dict(n=len(rs), correct=sum(a == r["truth"] for a, r in zip(ans, rs)),
                 unparsed=sum(a is None for a in ans),
                 latency_mean=round(float(np.mean([r["latency_s"] for r in rs])), 2))
        s["accuracy"] = round(s["correct"] / s["n"], 3)
        conf = Counter(f"{r['truth']}->{a}" for a, r in zip(ans, rs))
        if test == "phase":
            t = Counter(r["truth"] for r in rs)
            s.update(done_recall=f"{conf['done->done']}/{t['done']}",
                     failed_recall=f"{conf['failed->failed']}/{t['failed']}",
                     false_done=sum(a == "done" and r["truth"] != "done" for a, r in zip(ans, rs)),
                     false_failed=sum(a == "failed" and r["truth"] != "failed" for a, r in zip(ans, rs)))
        if test in ("phase", "fingers", "identity", "traycount"):
            s["confusion"] = dict(sorted(conf.items()))
        summary[f"{test}:{st}"] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests", nargs="+", default=TESTS, choices=TESTS)
    ap.add_argument("--config", default=None)
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--from-qwen-logs", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.from_qwen_logs:
        from_qwen_logs(out)
    else:
        run(args, out)
    for k, s in summarize(out).items():
        print(f"{k:22s} {s['correct']}/{s['n']} ({s['accuracy']:.0%})", {x: s[x] for x in s if x in (
            "done_recall", "failed_recall", "false_done", "false_failed", "unparsed", "latency_mean")})


if __name__ == "__main__":
    main()
