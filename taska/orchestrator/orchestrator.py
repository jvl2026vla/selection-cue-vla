"""Command orchestrator: monitor image -> reader -> Command -> ordered single-part sub-tasks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from taska.orchestrator.monitor_reader import MonitorReader, MonitorReadResult, compare_reads
from taska.tasks.command_sampler import Command, subtask_instruction


@dataclass
class PlanResult:
    command: Command                 # what the orchestrator *believes* the order is
    read: MonitorReadResult
    image: Optional[np.ndarray]      # monitorview image used for the read (None if disabled)

    def subtasks(self) -> List[str]:
        return self.command.subtasks()

    def instructions(self) -> List[str]:
        return [subtask_instruction(pt) for pt in self.subtasks()]

    def accuracy(self, truth: Command) -> dict:
        return compare_reads(self.read.counts(), truth.as_counts())


class CommandOrchestrator:
    """Reads the instruction monitor right after ``env.reset`` (arm at home, screen unobstructed)
    and turns it into the list of single-part sub-tasks for the VLA."""

    def __init__(self, env, reader: MonitorReader):
        self.env = env          # TaskAGymEnv (or TaskAEnv) with render_monitor()
        self.reader = reader

    def plan(self, save_png: Optional[str | Path] = None) -> PlanResult:
        image = None
        try:
            image = self.env.render_monitor()
        except RuntimeError:
            if self.reader.name != "oracle":
                raise
        if image is not None and save_png is not None:
            from PIL import Image
            Path(save_png).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(save_png)
        read = self.reader.read(image)
        return PlanResult(command=read.to_command(), read=read, image=image)
