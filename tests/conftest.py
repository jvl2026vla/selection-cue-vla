"""Shared fixtures.  Run with:  MUJOCO_GL=egl pytest -q tests   (add -m slow for oracle grasp tests)"""
import pytest

from taska.envs.gym_wrapper import TaskAGymEnv


@pytest.fixture(scope="session")
def env():
    e = TaskAGymEnv()
    yield e
    e.close()
