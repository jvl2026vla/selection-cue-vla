"""Thin façade matching the spec §10.1 interface over TaskAEnv's checks."""
from __future__ import annotations

from typing import Optional

from taska.envs.task_a_env import TaskAEnv
from taska.tasks.command_sampler import Command


class SuccessChecker:
    def __init__(self, env: TaskAEnv):
        self.env = env

    def check_grasp(self, part_id: str) -> bool:
        return self.env.check_grasp(part_id)

    def check_placement(self, part_id: str) -> bool:
        return self.env.check_placement(part_id)

    def check_item(self, part_type: Optional[str] = None) -> bool:
        return self.env.check_item(part_type)

    def check_overall(self, command: Optional[Command] = None) -> dict:
        return self.env.check_overall(command)
