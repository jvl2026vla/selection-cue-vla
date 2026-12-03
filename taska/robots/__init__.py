"""Registers MountedPanda with robosuite (same pattern as LIBERO's robots/__init__.py)."""
from robosuite.robots import ROBOT_CLASS_MAPPING
from robosuite.robots.single_arm import SingleArm

from .mounted_panda import MountedPanda  # noqa: F401  (import registers with REGISTERED_ROBOTS)

ROBOT_CLASS_MAPPING.update({"MountedPanda": SingleArm})

HOME_QPOS = MountedPanda(idn=0).init_qpos.copy()

__all__ = ["MountedPanda", "HOME_QPOS"]
