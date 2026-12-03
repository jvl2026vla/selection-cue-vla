"""Monitor readers: turn the ``monitorview`` image into a ``Command``.

* ``OracleMonitorReader`` – returns the environment's privileged command (pipeline tests,
  upper bound).
* ``HFVLMMonitorReader`` – local HuggingFace vision-language model (default
  Qwen/Qwen2.5-VL-7B-Instruct) prompted to emit a JSON array of {part, quantity}.

The VLM output is parsed leniently (code fences, prose, "2개") and part names are matched
against the catalog's English / Korean aliases with fuzzy matching.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

from taska.assets.parts import PART_CATALOG, PART_TYPES
from taska.tasks.command_sampler import Command, CommandItem, command_instruction

PROMPT = (
    "This is a photo of a parts sorting instruction board (부품 선별 지령). "
    "Read every row of the table. Return ONLY a JSON array, without any explanation, in exactly this "
    'format: [{"part": "<part name in English>", "quantity": <integer>}]. '
    "Valid part names: flange nut, gear ring, spacer ring, hex nut, dome nut. "
    "Keep the rows in table order."
)


# --------------------------------------------------------------------------- result
@dataclass
class MonitorReadResult:
    items: List[CommandItem] = field(default_factory=list)
    raw_text: str = ""
    parsed: List[dict] = field(default_factory=list)     # every row the reader saw
    unmatched: List[dict] = field(default_factory=list)  # rows that map to no catalog part
    error: Optional[str] = None

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for it in self.items:
            out[it.part_type] = out.get(it.part_type, 0) + int(it.quantity)
        return out

    def to_command(self) -> Command:
        merged = [CommandItem(pt, q) for pt, q in self.counts().items() if q >= 1]
        return Command(items=merged, instruction_text=command_instruction(merged) if merged else "")

    def to_dict(self) -> dict:
        return {
            "items": [asdict(i) for i in self.items],
            "raw_text": self.raw_text,
            "parsed": list(self.parsed),
            "unmatched": list(self.unmatched),
            "error": self.error,
        }


class MonitorReader(Protocol):
    name: str

    def read(self, image: Optional[np.ndarray]) -> MonitorReadResult: ...


# --------------------------------------------------------------------------- name matching
_HANGUL = "가-힣ㄱ-ㆎ"


def normalize_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(rf"[^a-z0-9 {_HANGUL}]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def part_name_aliases() -> Dict[str, set]:
    out: Dict[str, set] = {}
    for pt, spec in PART_CATALOG.items():
        names = {spec.display_name, spec.plural_name, spec.label_en, spec.korean_name,
                 spec.korean_name.replace(" ", ""), pt.replace("_", " ")}
        out[pt] = {normalize_name(n) for n in names}
    return out


_ALIASES = part_name_aliases()


def _candidates(s: str) -> List[str]:
    raw = str(s)
    segs = [seg for seg in re.split(r"[()\[\],/|;:]+", raw) if seg.strip()]
    cands = [normalize_name(raw)] + [normalize_name(seg) for seg in segs]
    cands += [c.replace(" ", "") for c in cands]
    cands += [c[:-1] for c in cands if c.endswith("s") and len(c) > 3]   # crude de-plural
    return [c for c in dict.fromkeys(cands) if c]


def match_part_name(s: str, threshold: float = 0.6) -> Tuple[Optional[str], float]:
    """Map a free-form part name (English/Korean, noisy) to a catalog part_type."""
    if s is None:
        return None, 0.0
    cands = _candidates(s)
    for c in cands:
        for pt, aliases in _ALIASES.items():
            if c in aliases:
                return pt, 1.0
    best, best_score = None, 0.0
    for c in cands:
        for pt, aliases in _ALIASES.items():
            for a in aliases:
                r = difflib.SequenceMatcher(None, c, a).ratio()
                if r > best_score:
                    best, best_score = pt, r
    if best is not None and best_score >= threshold:
        return best, float(best_score)
    return None, float(best_score)


def _to_int(v) -> Optional[int]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return int(round(float(v)))
    m = re.search(r"-?\d+", str(v))
    return int(m.group()) if m else None


def _extract_rows(text: str) -> Tuple[List[dict], Optional[str]]:
    t = re.sub(r"```(?:json|JSON)?", "", text).replace("```", "").strip()
    i, j = t.find("["), t.rfind("]")
    if i != -1 and j > i:
        try:
            data = json.loads(t[i:j + 1])
            if isinstance(data, list):
                return [r for r in data if isinstance(r, dict)], None
        except json.JSONDecodeError:
            pass
    rows = []
    for m in re.finditer(r"\{[^{}]*\}", t):
        try:
            r = json.loads(m.group())
            if isinstance(r, dict):
                rows.append(r)
        except json.JSONDecodeError:
            continue
    if rows:
        return rows, None
    return [], "no JSON rows found in VLM output"


def parse_monitor_json(raw: str, threshold: float = 0.6) -> MonitorReadResult:
    rows, err = _extract_rows(raw or "")
    res = MonitorReadResult(raw_text=raw or "", error=err)
    for r in rows:
        name = r.get("part", r.get("name", r.get("part_name", r.get("item"))))
        qty = _to_int(r.get("quantity", r.get("qty", r.get("count", r.get("number")))))
        pt, score = match_part_name(name, threshold) if name is not None else (None, 0.0)
        entry = {"part": name, "quantity": qty, "part_type": pt, "score": round(score, 3)}
        res.parsed.append(entry)
        if pt is None or qty is None or qty < 1:
            res.unmatched.append(entry)
        else:
            res.items.append(CommandItem(pt, int(qty)))
    return res


def compare_reads(pred: Dict[str, int], gt: Dict[str, int]) -> dict:
    p = {k: int(v) for k, v in pred.items() if v}
    g = {k: int(v) for k, v in gt.items() if v}
    pp, gp = set(p.items()), set(g.items())
    inter = len(pp & gp)
    return {
        "exact": p == g,
        "type_set_match": set(p) == set(g),
        "pair_precision": inter / len(pp) if pp else 0.0,
        "pair_recall": inter / len(gp) if gp else 0.0,
    }


# --------------------------------------------------------------------------- readers
class OracleMonitorReader:
    """Privileged reader: returns the environment's sampled command (no image needed)."""

    name = "oracle"

    def __init__(self, env):
        self.env = env   # TaskAEnv or TaskAGymEnv (both expose .command)

    def read(self, image: Optional[np.ndarray] = None) -> MonitorReadResult:
        cmd = self.env.command
        if cmd is None:
            return MonitorReadResult(error="environment has no command (reset first)")
        items = [CommandItem(it.part_type, int(it.quantity)) for it in cmd.items]
        parsed = [{"part": PART_CATALOG[it.part_type].display_name, "quantity": it.quantity,
                   "part_type": it.part_type, "score": 1.0} for it in items]
        return MonitorReadResult(items=items, raw_text=json.dumps(
            [{"part": p["part"], "quantity": p["quantity"]} for p in parsed]), parsed=parsed)


class HFVLMMonitorReader:
    """Local HuggingFace VLM (Qwen2.5-VL by default) reading the monitor image.  Pass ``backend`` to
    share an already loaded model (e.g. with the progress judge)."""

    name = "vlm"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", device: str = "cuda",
                 dtype: str = "bfloat16", max_new_tokens: int = 256, min_pixels: int = 256 * 28 * 28,
                 max_pixels: int = 1280 * 28 * 28, fuzzy_threshold: float = 0.6, prompt: str = PROMPT,
                 backend=None, max_memory: Optional[dict] = None):
        from taska.orchestrator.vlm_backend import HFVLMBackend

        self.backend = backend or HFVLMBackend(model_id=model_id, device=device, dtype=dtype,
                                               min_pixels=min_pixels, max_pixels=max_pixels,
                                               max_memory=max_memory)
        self.model_id = self.backend.model_id
        self.max_new_tokens = int(max_new_tokens)
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.prompt = prompt

    def generate(self, image: np.ndarray, prompt: Optional[str] = None) -> str:
        return self.backend.generate([image], prompt or self.prompt, self.max_new_tokens)

    def read(self, image: Optional[np.ndarray]) -> MonitorReadResult:
        if image is None:
            return MonitorReadResult(error="VLM reader needs a monitor image")
        try:
            raw = self.generate(image)
        except Exception as e:  # noqa: BLE001 - surface as a read failure, not a crash
            return MonitorReadResult(error=f"VLM generation failed: {e!r}")
        res = parse_monitor_json(raw, self.fuzzy_threshold)
        res.raw_text = raw
        return res


def make_monitor_reader(kind: str, env=None, vlm_cfg: Optional[dict] = None, backend=None,
                        **overrides) -> MonitorReader:
    kind = (kind or "oracle").lower()
    if kind == "oracle":
        if env is None:
            raise ValueError("oracle reader needs the environment")
        return OracleMonitorReader(env)
    if kind in {"vlm", "hf", "qwen"}:
        cfg = dict(vlm_cfg or {})
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        return HFVLMMonitorReader(
            model_id=cfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"), device=cfg.get("device", "cuda"),
            dtype=cfg.get("dtype", "bfloat16"), max_new_tokens=cfg.get("max_new_tokens", 256),
            min_pixels=cfg.get("min_pixels", 256 * 28 * 28), max_pixels=cfg.get("max_pixels", 1280 * 28 * 28),
            fuzzy_threshold=cfg.get("fuzzy_threshold", 0.6), backend=backend, max_memory=cfg.get("max_memory"),
        )
    raise ValueError(f"unknown monitor reader '{kind}' (oracle | vlm)")


__all__ = [
    "PROMPT", "PART_TYPES", "MonitorReadResult", "MonitorReader", "OracleMonitorReader", "HFVLMMonitorReader",
    "normalize_name", "part_name_aliases", "match_part_name", "parse_monitor_json", "compare_reads",
    "make_monitor_reader",
]
