"""(Re)generate the part icons used on the instruction board and copy them to docs/icons.

  MUJOCO_GL=egl python scripts/render_part_icons.py [--force] [--size 192] [--out docs/icons]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from taska.assets.part_icons import ensure_icons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--out", type=str, default="docs/icons")
    args = ap.parse_args()
    paths = ensure_icons(size=args.size, force=args.force)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for pt, p in paths.items():
        shutil.copy(p, out / p.name)
        print(f"{pt:12s} -> {out / p.name}")


if __name__ == "__main__":
    main()
