"""Progress judges: while the VLA executes a single-part sub-task, decide whether it is still
in progress, done (the part lies in the tray and the gripper let go) or failed (a part was dropped
outside the box and the tray).

* ``OracleProgressJudge`` – privileged simulator state (upper bound, pipeline tests, and the
  ground-truth label logged next to every VLM verdict).
* ``VLMProgressJudge`` – the shared HF VLM on the ``trayview`` image.  ``start()`` keeps the image
  taken at the start of the sub-task (arm at home) as the reference; every ``judge()`` compares
  the current image against it.

A judge only looks at the scene; *when* its verdict takes effect (latency) is the caller's business
(``taska.orchestrator.closed_loop``).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Protocol

import numpy as np

from taska.assets.parts import PART_CATALOG
from taska.tasks.command_sampler import subtask_instruction

STATUSES = ("in_progress", "done", "failed")

PAIR_PROMPT = (
    "Both images show the same robot work cell: a brown box holding metal parts, a blue tray, a white table "
    "and a robot gripper. Image 1 was taken when the robot started the task \"{instruction}\". Image 2 is the "
    "current view. Compare the two images and answer ONLY with JSON in exactly this format: "
    '{{"new_tray_parts": <how many more metal parts lie inside the blue tray in image 2 than in image 1>, '
    '"gripper_holding_part": <true if in image 2 a metal part is held between the gripper fingers>, '
    '"part_dropped_on_table": <true if image 2 shows a metal part on the white table, outside the box and '
    'the tray, that is not there in image 1>, '
    '"status": "<done | in_progress | failed>"}}. '
    'status is "done" when exactly one more part lies in the tray and the gripper is not holding a part, '
    '"failed" when a part was dropped on the table, otherwise "in_progress".'
)


@dataclass
class Judgement:
    status: str                              # in_progress | done | failed
    latency_s: float = 0.0                   # wall-clock of the judgement (render + inference)
    raw_text: str = ""
    parsed: Dict = field(default_factory=dict)
    error: Optional[str] = None
    called: bool = True                      # False: a gated judge answered from robot state without the model

    def to_dict(self) -> dict:
        return asdict(self)


class ProgressJudge(Protocol):
    name: str

    def start(self, part_type: str) -> None: ...

    def judge(self) -> Judgement: ...


# --------------------------------------------------------------------------- parsing
def parse_judge_json(raw: str) -> Optional[dict]:
    t = re.sub(r"```(?:json|JSON)?", "", raw or "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def _as_int(v) -> Optional[int]:
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        m = re.search(r"-?\d+", str(v))
        return int(m.group()) if m else None


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "yes", "1"}


def status_from_pair(parsed: Optional[dict]) -> Optional[str]:
    """Status from the pair answer's fields (not the model's own "status" string):
    done = exactly one new tray part and nothing held; failed = drop on the table or >= 2 new parts."""
    if parsed is None:
        return None
    n = _as_int(parsed.get("new_tray_parts"))
    holding = _as_bool(parsed.get("gripper_holding_part"))
    if n == 1 and not holding:
        return "done"
    if _as_bool(parsed.get("part_dropped_on_table")) or (n is not None and n >= 2):
        return "failed"
    return "in_progress"


# --------------------------------------------------------------------------- judges
class OracleProgressJudge:
    """Privileged: done = ``check_item`` (exactly one more settled, released part of the type in the
    tray); failed = a part newly resting outside box/tray, >= 2 new parts, or another type placed."""

    name = "oracle"

    def __init__(self, env):
        self.e = getattr(env, "env", env)          # TaskAGymEnv or TaskAEnv
        self.part_type: Optional[str] = None
        self._placed0: Dict[str, int] = {}
        self._outside0: set = set()

    def _placed(self) -> Dict[str, int]:
        out = {pt: 0 for pt in PART_CATALOG}
        for p in self.e.parts:
            if self.e.check_placement(p.name):
                out[p.part_type] += 1
        return out

    def start(self, part_type: str) -> None:
        self.part_type = part_type
        self._placed0 = self._placed()
        self._outside0 = set(self.e.parts_outside_containers())

    def judge(self) -> Judgement:
        t0 = time.time()
        placed = self._placed()
        added = {pt: placed[pt] - self._placed0[pt] for pt in placed}
        new_outside = sorted(set(self.e.parts_outside_containers()) - self._outside0)
        parsed = dict(added={k: v for k, v in added.items() if v}, new_outside=new_outside)
        if self.e.check_item(self.part_type):
            status = "done"
        elif new_outside or sum(max(v, 0) for v in added.values()) >= 2 \
                or any(v > 0 for pt, v in added.items() if pt != self.part_type):
            status = "failed"
        else:
            status = "in_progress"
        return Judgement(status=status, latency_s=time.time() - t0, parsed=parsed)


class VLMProgressJudge:
    """VLM on (reference trayview image at sub-task start, current trayview image)."""

    name = "vlm"

    def __init__(self, env, backend, max_new_tokens: int = 100, prompt: str = PAIR_PROMPT):
        self.env = env                              # needs render_trayview()
        self.backend = backend                      # taska.orchestrator.vlm_backend.HFVLMBackend
        self.max_new_tokens = int(max_new_tokens)
        self.prompt = prompt
        self.part_type: Optional[str] = None
        self.ref_image: Optional[np.ndarray] = None

    def start(self, part_type: str) -> None:
        self.part_type = part_type
        self.ref_image = self.env.render_trayview()

    def judge(self) -> Judgement:
        t0 = time.time()
        image = self.env.render_trayview()
        prompt = self.prompt.format(instruction=subtask_instruction(self.part_type))
        try:
            raw = self.backend.generate([self.ref_image, image], prompt, self.max_new_tokens)
        except Exception as e:  # noqa: BLE001 - a failed call keeps the sub-task running
            return Judgement(status="in_progress", latency_s=time.time() - t0, error=f"VLM generation failed: {e!r}")
        parsed = parse_judge_json(raw)
        status = status_from_pair(parsed)
        return Judgement(status=status or "in_progress", latency_s=time.time() - t0, raw_text=raw,
                         parsed=parsed or {}, error=None if status else "unparseable VLM answer")


def make_progress_judge(kind: str, env, backend=None, judge_cfg: Optional[dict] = None) -> ProgressJudge:
    kind = (kind or "oracle").lower()
    if kind == "oracle":
        return OracleProgressJudge(env)
    if kind in {"vlm", "hf", "qwen"}:
        if backend is None:
            raise ValueError("the VLM judge needs a loaded backend (taska.orchestrator.vlm_backend)")
        cfg = dict(judge_cfg or {})
        return VLMProgressJudge(env, backend, max_new_tokens=cfg.get("max_new_tokens", 100))
    raise ValueError(f"unknown progress judge '{kind}' (oracle | vlm)")


__all__: List[str] = [
    "STATUSES", "PAIR_PROMPT", "Judgement", "ProgressJudge", "OracleProgressJudge", "VLMProgressJudge",
    "parse_judge_json", "status_from_pair", "make_progress_judge",
]
