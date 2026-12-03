"""Simulator-labelled YOLO-seg dataset of the Task A parts (for taska.perception.highlight YoloSegmenter).

The scripted oracle works through random commands (highlighting off); every ``--every`` env steps
the unpainted agentview and wrist images are saved with one polygon label per visible part
(class = part type, from the simulator segmentation).  Frames therefore cover the home view,
approach, grasp (gripper occlusion), carrying, and parts already in the tray.  Rings are labelled
by their outer contour.  Scenes are split into train/val by seed.

  MUJOCO_GL=egl python scripts/make_yolo_dataset.py --out data/yolo_parts --scenes 200 --seed 50000
  (competition parts: --config configs/comp.yaml, optionally --override randomization.lighting=true ...)
  yolo segment train data=data/yolo_parts/data.yaml model=yolo11n-seg.pt imgsz=512 ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from taska.assets.parts import PART_CATALOG
from taska.envs.gym_wrapper import IMAGE_KEYS, TaskAGymEnv
from taska.oracle.scripted_pick_place import ScriptedPickPlace
from taska.perception.highlight import OracleSegmenter
from taska.utils.config import load_config

CLASSES = list(PART_CATALOG)
MIN_AREA_PX = 12


def polygon_labels(instances, H, W):
    lines = []
    for inst in instances:
        cs, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < MIN_AREA_PX or len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float64) / [W, H]
        lines.append(f"{CLASSES.index(inst.part_type)} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--every", type=int, default=8, help="save one frame every N env steps")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--val-from", type=int, default=None,
                    help="scenes with seed >= this go to val (default: the last val-frac of this run)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[], help="dotted config overrides (highlighting stays off)")
    args = ap.parse_args()

    out = Path(args.out)
    val_from = args.val_from if args.val_from is not None else args.seed + int(round(args.scenes * (1 - args.val_frac)))
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))

    env = TaskAGymEnv(load_config(args.config, list(args.override) + ["highlight.enabled=false"]))
    e = env.env
    seg = OracleSegmenter(e)
    cams = {IMAGE_KEYS["agentview"]: e.agentview_cam, IMAGE_KEYS["wrist"]: e.wrist_cam}
    counts = {"frames": 0, "labels": {n: 0 for n in CLASSES}}
    state = dict(seed=None, step=0)
    step0 = env.step

    def save(obs):
        split = "val" if state["seed"] >= val_from else "train"
        for key, cam in cams.items():
            img = obs[key]
            lines = polygon_labels(seg.instances(cam, img), *img.shape[:2])
            stem = f"s{state['seed']}_t{state['step']:05d}_{key.split('.')[-1]}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.png"), img[..., ::-1])
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            for ln in lines:
                counts["labels"][CLASSES[int(ln.split()[0])]] += 1
        counts["frames"] += 1

    def step(action):
        res = step0(action)
        state["step"] += 1
        if state["step"] % args.every == 0:
            save(res[0])
        return res

    env.step = step
    oracle = ScriptedPickPlace(env, rng=np.random.default_rng(args.seed), idle_tail_steps=20, max_regrasps=2)
    for seed in range(args.seed, args.seed + args.scenes):
        state.update(seed=seed, step=0)
        obs, _ = env.reset(seed=seed)
        save(obs)
        for pt in env.command.subtasks():
            oracle.run_subtask(pt, record=False)
            env.end_subtask()
            save(env.current_obs())
        print(f"seed={seed} frames={counts['frames']}", flush=True)
    (out / f"stats_{args.seed}.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
