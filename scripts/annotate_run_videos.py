"""Add captioned, outcome-named videos and index.md to an existing eval run.

Uses each episode's video.mp4 (agentview), steps.jsonl (sub-instruction per step) and meta.json.
New runs of eval_smolvla.py write these directly (agentview + wrist).

  python scripts/annotate_run_videos.py runs/eval_v1_oracle
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from taska.utils.episode_video import render_annotated_video, video_title, write_run_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=300)
    args = ap.parse_args()

    import imageio

    run_dir = Path(args.run_dir)
    for ep_dir in sorted((run_dir / "episodes").iterdir()):
        meta_path, video = ep_dir / "meta.json", ep_dir / "video.mp4"
        if not (meta_path.exists() and video.exists()):
            continue
        meta = json.loads(meta_path.read_text())
        frames = [f for f in imageio.v3.imiter(video)]
        instructions = [json.loads(l).get("instruction") for l in open(ep_dir / "steps.jsonl")]
        out = run_dir / "videos" / f"{video_title(ep_dir.name, meta)}.mp4"
        render_annotated_video([frames], instructions, meta, out, fps=args.fps, horizon=args.horizon)
        meta["annotated_video"] = str(out.resolve())
        meta_path.write_text(json.dumps(meta, indent=1))
        print(out.name, flush=True)
    print(write_run_index(run_dir))


if __name__ == "__main__":
    main()
