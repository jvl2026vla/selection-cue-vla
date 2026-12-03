"""YAML config loading with dotted-key overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    """A config file; ``base: other.yaml`` (relative to the file) makes it an overlay merged onto that base."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    return merge(_load_yaml(path.parent / base), cfg) if base else cfg


def load_config(path: Optional[str | Path] = None, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    cfg = _load_yaml(Path(path or DEFAULT_CONFIG))
    for ov in overrides:
        key, _, val = ov.partition("=")
        set_dotted(cfg, key.strip(), yaml.safe_load(val))
    return cfg


def set_dotted(cfg: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
