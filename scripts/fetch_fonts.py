"""Download the NanumGothic (OFL) fonts used by the instruction board into taska/assets/fonts.

  python scripts/fetch_fonts.py

Idempotent: files that already exist with a plausible size are kept.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/google/fonts/raw/main/ofl/nanumgothic/"
FILES = {
    "NanumGothic-Regular.ttf": 1_000_000,
    "NanumGothic-Bold.ttf": 1_000_000,
    "OFL.txt": 1_000,
}
FONT_DIR = Path(__file__).resolve().parents[1] / "taska" / "assets" / "fonts"


def main() -> int:
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, min_size in FILES.items():
        dst = FONT_DIR / name
        if dst.exists() and dst.stat().st_size >= min_size:
            print(f"[skip] {dst} ({dst.stat().st_size} bytes)")
            continue
        url = BASE + name
        print(f"[get ] {url}")
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {name}: {e}")
            ok = False
            continue
        if len(data) < min_size:
            print(f"[fail] {name}: only {len(data)} bytes")
            ok = False
            continue
        dst.write_bytes(data)
        print(f"[ok  ] {dst} ({len(data)} bytes)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
