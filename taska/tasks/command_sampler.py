"""Command (지령) sampling and instruction templates (spec §7).

Two instruction levels exist:

* ``Command.instruction_text`` – the full multi-item order, consumed by the VLM
  orchestrator (or the oracle orchestrator in evaluation).
* ``subtask_instruction(part_type)`` – the single-part instruction handed to the
  VLA for one sub-episode ("pick one M6 bolt ...").  SmolVLA's tokenizer limit is
  48 tokens, so templates stay short.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from taska.assets.parts import PART_CATALOG, PART_TYPES, display_name


@dataclass
class CommandItem:
    part_type: str
    quantity: int


@dataclass
class Command:
    items: List[CommandItem]
    instruction_text: str
    seed: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "items": [asdict(i) for i in self.items],
            "instruction_text": self.instruction_text,
            "seed": self.seed,
        }

    @staticmethod
    def from_dict(d: dict) -> "Command":
        return Command(
            items=[CommandItem(**i) for i in d["items"]],
            instruction_text=d["instruction_text"],
            seed=d.get("seed"),
        )

    @property
    def total_quantity(self) -> int:
        return sum(i.quantity for i in self.items)

    def as_counts(self) -> Dict[str, int]:
        return {i.part_type: i.quantity for i in self.items}

    def subtasks(self) -> List[str]:
        """Ordered list of single-part sub-goals (one entry per object to move)."""
        out = []
        for it in self.items:
            out.extend([it.part_type] * it.quantity)
        return out


SUBTASK_TEMPLATE = "pick one {name} from the box and put it in the tray"


def subtask_instruction(part_type: str) -> str:
    return SUBTASK_TEMPLATE.format(name=display_name(part_type))


# highlight mode (taska.perception.highlight): the target parts are painted, the VLA is told the colour only
HIGHLIGHT_TEMPLATE = "pick the part highlighted in {color} from the box and put it in the tray"


def highlight_instruction(color: str) -> str:
    return HIGHLIGHT_TEMPLATE.format(color=color)


# phased sub-tasks: one pick-and-place is handed to the VLA as three commands, each judged on its own
PHASES = ("grasp", "lift", "place")
PHASE_TEMPLATES = {
    "grasp": "grasp one {name} in the box",
    "lift": "lift the grasped {name} up out of the box",
    "place": "put the grasped {name} in the tray and release it",
}
PHASE_HIGHLIGHT_TEMPLATES = {
    "grasp": "grasp the part highlighted in {color} in the box",
    "lift": "lift the grasped part up out of the box",
    "place": "put the grasped part in the tray and release it",
}


def phase_instruction(phase: str, part_type: str, color: Optional[str] = None) -> str:
    if phase not in PHASES:
        raise KeyError(phase)
    if color:
        return PHASE_HIGHLIGHT_TEMPLATES[phase].format(color=color)
    return PHASE_TEMPLATES[phase].format(name=display_name(part_type))


def command_instruction(items: Sequence[CommandItem]) -> str:
    phrases = []
    for it in items:
        name = display_name(it.part_type, plural=it.quantity != 1)
        phrases.append(f"{it.quantity} {name}")
    if len(phrases) == 1:
        body = phrases[0]
    else:
        body = ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return f"Put {body} in the tray."


def sample_command(
    rng: np.random.Generator,
    part_types: Sequence[str] = PART_TYPES,
    n_types_range=(1, 3),
    quantity_range=(1, 3),
    max_total: int = 6,
    seed: Optional[int] = None,
) -> Command:
    """Sample a multi-item command (spec §7.2) deterministically from ``rng``."""
    n_types = int(rng.integers(n_types_range[0], n_types_range[1] + 1))
    n_types = min(n_types, len(part_types))
    chosen = list(rng.choice(list(part_types), size=n_types, replace=False))
    items: List[CommandItem] = []
    remaining = max_total
    for pt in chosen:
        hi = min(quantity_range[1], remaining - (len(chosen) - len(items) - 1))
        hi = max(hi, quantity_range[0])
        q = int(rng.integers(quantity_range[0], hi + 1))
        q = max(1, min(q, remaining))
        items.append(CommandItem(part_type=str(pt), quantity=q))
        remaining -= q
        if remaining <= 0:
            break
    return Command(items=items, instruction_text=command_instruction(items), seed=seed)


def validate_command(cmd: Command) -> None:
    for it in cmd.items:
        if it.part_type not in PART_CATALOG:
            raise ValueError(f"unknown part_type {it.part_type}")
        if it.quantity < 1:
            raise ValueError("quantity must be >= 1")
