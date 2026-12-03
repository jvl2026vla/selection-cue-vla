"""Merge demo shards collected in parallel (collect_demos.py --episode-offset) into one LeRobotDataset.

Also merges the taska side files: taska_episodes.json (episode_index renumbered in shard order)
and taska_collect_stats.json (counts summed, lists concatenated, length summaries recomputed from the merged
lists, elapsed_s = the slowest shard).

Example (4 shards of 50 commands = env seeds 0..199):
  for k in 0 1 2 3; do
    python scripts/collect_demos.py --episodes 50 --episode-offset $((k*50)) \
        --out data/shards/shard$k --repo-id local/shard$k &
  done; wait
  python scripts/merge_demo_shards.py --out data/taska_oracle_v1 --repo-id local/taska_oracle_v1 \
      data/shards/shard0 data/shards/shard1 data/shards/shard2 data/shards/shard3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _merge_counts(dst: dict, src: dict):
    for k, v in src.items():
        if isinstance(v, dict):
            _merge_counts(dst.setdefault(k, {}), v)
        elif isinstance(v, list):
            dst[k] = dst.get(k, []) + v
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[k] = dst.get(k, 0) + v


def _len_summary(v: list) -> dict:
    return dict(n=len(v), mean=float(np.mean(v)), p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)),
                max=int(max(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", help="shard dataset roots, in episode order")
    ap.add_argument("--out", required=True, help="merged dataset root (must not exist)")
    ap.add_argument("--repo-id", required=True)
    args = ap.parse_args()

    from lerobot.datasets.aggregate import aggregate_datasets

    shards = [Path(s) for s in args.shards]
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    # a shard without saved episodes has no video info in its features and cannot be aggregated
    full = [s for s in shards if json.loads((s / "meta" / "info.json").read_text())["total_episodes"] > 0]
    aggregate_datasets(repo_ids=[f"local/{s.name}" for s in full], aggr_repo_id=args.repo_id, roots=full,
                       aggr_root=out)

    episodes, stats, elapsed = [], {}, 0.0
    for s in shards:
        for m in json.loads((s / "taska_episodes.json").read_text()):
            episodes.append(dict(m, episode_index=len(episodes), shard=s.name))
        st = json.loads((s / "taska_collect_stats.json").read_text())
        elapsed = max(elapsed, float(st.pop("elapsed_s", 0.0)))
        settings = {k: st.pop(k) for k in ("max_regrasps", "phase_hold_steps", "phased") if k in st}   # same in every shard
        st.pop("phase_len_summary", None)                       # recomputed below from the merged lists
        _merge_counts(stats, st)
        stats.update(settings)
    if stats.get("phase_len"):
        stats["phase_len_summary"] = {ph: _len_summary(v) for ph, v in stats["phase_len"].items() if v}
    stats["elapsed_s"] = elapsed
    stats["shards"] = [str(s) for s in shards]
    (out / "taska_episodes.json").write_text(json.dumps(episodes, indent=1))
    (out / "taska_collect_stats.json").write_text(json.dumps(stats, indent=1))

    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == len(episodes), (info["total_episodes"], len(episodes))
    print(f"merged {len(shards)} shards -> {out}: {len(episodes)} episodes, {info['total_frames']} frames")


if __name__ == "__main__":
    main()
