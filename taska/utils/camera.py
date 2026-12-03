"""Image orientation convention (plan §2-2) and camera pose helpers.

robosuite's offscreen renderer returns images vertically flipped (OpenGL origin).
``upright`` is THE single place that fixes orientation; every consumer (dataset export,
evaluation, PNG dumps) must go through it so training and inference agree.
"""
from __future__ import annotations

import numpy as np
import robosuite.utils.transform_utils as T


def upright(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[::-1])


def frame_quat_wxyz(x, y, z) -> np.ndarray:
    """(w,x,y,z) quaternion of the rotation whose columns are the unit axes x, y, z."""
    R = np.stack([np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)], axis=1)
    return T.convert_quat(T.mat2quat(R), to="wxyz")


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """(w,x,y,z) quaternion for a MuJoCo camera at ``pos`` looking at ``target``.

    MuJoCo cameras look along their local -z axis with local +y up.  Verified to reproduce
    the LIBERO ``agentview`` quaternion (0.653 0.271 0.271 0.653) for pos (0.5, 0, 1.35) and
    target (-0.05, 0, 0.80).  The same construction orients a plane geom: local +z points
    from ``target`` back toward ``pos``.
    """
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross(np.asarray(up, float), z)
    nx = np.linalg.norm(x)
    if nx < 1e-9:   # looking straight along `up`: pick any perpendicular
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
        nx = np.linalg.norm(x)
    x /= nx
    y = np.cross(z, x)
    return frame_quat_wxyz(x, y, z)
