"""Planners: turn the command read from the monitor into the sequence of VLA commands, and say what the
judge has to verify after each one.

* ``FixedPhasePlanner`` – every part becomes grasp -> lift -> place (the phases the VLA was trained on);
  the judge uses its hand-written phase questions (``taska.orchestrator.phase_judge``).
* ``VLMPhasePlanner`` – the VLM itself writes the plan from the order text and the list of skills the VLA
  knows, including, for every step, a success question and a failure question for the judge.  An
  answer that is not valid JSON or uses an unknown skill / part falls back to the fixed plan (logged).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import List, Optional

from taska.assets.parts import PART_CATALOG, display_name
from taska.orchestrator.monitor_reader import match_part_name
from taska.tasks.command_sampler import PHASES, Command


@dataclass
class PlanStep:
    part_type: str
    phase: str                       # VLA skill: grasp | lift | place
    success_check: str = ""          # question the judge answers "yes" to when the step succeeded
    failure_check: str = ""          # question the judge answers "yes" to when the step failed

    def to_dict(self) -> dict:
        return asdict(self)


def group_by_part(steps: List[PlanStep]) -> List[List[PlanStep]]:
    """Consecutive steps of one part (a new group starts at every grasp or part change)."""
    groups: List[List[PlanStep]] = []
    for s in steps:
        if not groups or s.phase == "grasp" or s.part_type != groups[-1][-1].part_type:
            groups.append([])
        groups[-1].append(s)
    return groups


class FixedPhasePlanner:
    name = "fixed"

    def plan(self, command: Command) -> dict:
        steps = [PlanStep(pt, ph) for pt in command.subtasks() for ph in PHASES]
        return dict(steps=steps, raw_text="", error=None)


PLANNER_PROMPT = (
    "A robot arm must fulfil this order read from a screen: \"{order}\". The parts lie in a brown box and "
    "must end up in a blue tray. The robot is driven by a policy that understands exactly three commands, and "
    "every command acts on one single part: grasp (close the gripper on one part of the given kind in the box), "
    "lift (raise the grasped part up out of the box) and place (carry the grasped part to the tray and release "
    "it). A part can only be lifted after it was grasped and placed after it was lifted, and every single part "
    "the order asks for needs its own commands. After every command a camera checks the result from one picture "
    "before the next command is sent. Write the plan: the commands in the order they must be sent, and for each "
    "command one yes/no question the checker answers YES when the command succeeded and one yes/no question it "
    "answers YES when the command clearly failed. Known part kinds: {kinds}. Answer ONLY with JSON in this "
    'format: {{"steps": [{{"command": "<grasp, lift or place>", "part": "<part kind>", '
    '"success_check": "<yes/no question>", "failure_check": "<yes/no question>"}}]}}'
)


class VLMPhasePlanner:
    name = "vlm"

    def __init__(self, backend, max_new_tokens: int = 1500, prompt: str = PLANNER_PROMPT):
        self.backend = backend
        self.max_new_tokens = int(max_new_tokens)
        self.prompt = prompt

    def plan(self, command: Command, image=None) -> dict:
        kinds = ", ".join(display_name(pt) for pt in PART_CATALOG)
        prompt = self.prompt.format(order=command.instruction_text, kinds=kinds)
        raw, err = "", None
        try:
            raw = self.backend.text_generate(prompt, self.max_new_tokens)
            steps = parse_plan(raw)
        except Exception as e:  # noqa: BLE001 - fall back to the fixed plan
            steps, err = None, f"planner failed: {e!r}"
        if not steps:
            err = err or "unusable plan"
            fixed = FixedPhasePlanner().plan(command)
            return dict(steps=fixed["steps"], raw_text=raw, error=err, fallback=True)
        return dict(steps=steps, raw_text=raw, error=None, fallback=False)


def parse_plan(raw: str) -> Optional[List[PlanStep]]:
    t = re.sub(r"```(?:json|JSON)?", "", raw or "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    out = []
    for s in data.get("steps") or []:
        phase = str(s.get("command", "")).strip().lower()
        pt, _ = match_part_name(str(s.get("part", "")))
        if phase not in PHASES or pt is None:
            return None
        out.append(PlanStep(pt, phase, str(s.get("success_check", "")).strip(),
                            str(s.get("failure_check", "")).strip()))
    return out or None


def make_planner(kind: str, backend=None):
    kind = (kind or "fixed").lower()
    if kind == "fixed":
        return FixedPhasePlanner()
    if kind == "vlm":
        if backend is None:
            raise ValueError("the VLM planner needs a loaded backend")
        return VLMPhasePlanner(backend)
    raise ValueError(f"unknown planner '{kind}' (fixed | vlm)")


__all__ = ["PlanStep", "group_by_part", "FixedPhasePlanner", "VLMPhasePlanner", "PLANNER_PROMPT", "parse_plan",
           "make_planner"]
