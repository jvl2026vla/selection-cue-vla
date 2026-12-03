"""Privileged step-by-step controller that follows the current phase of a phased sub-task, with the VLA's
``reset()`` / ``act(obs, instruction)`` interface: pipeline tests, and phased-loop runs that measure the
judge without a trained VLA.

    grasp  hover above the target part, descend, close, hold closed
    lift   rise above the box, hold
    place  carry to a free tray spot, lower, open, retreat, return to the home pose, hold

Same motion rules as ``ScriptedPickPlace`` (a waypoint counts as reached within ``pos_tol``, or once
progress stalls within ``stall_tol``; at most ``phase_max_steps`` steps per waypoint).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from taska.envs.task_a_env import CLOSE, OPEN
from taska.oracle.scripted_pick_place import POS_SCALE, ROT_SCALE, ScriptedPickPlace, _wrap_half_pi


class OraclePhaseAgent:
    def __init__(self, env, rng: Optional[np.random.Generator] = None):
        self.env, self.e = env, env.env
        self.orc = ScriptedPickPlace(env, rng=rng or np.random.default_rng(0))
        self.name: Optional[str] = None
        self.home_pos = self.home_yaw = None
        self.reset()

    def reset(self):
        self.phase: Optional[str] = None
        self.wps: List[dict] = []
        self.k = self.n = self.stall = 0
        self.best = np.inf

    def _plan(self, phase: str):
        e, o = self.e, self.orc
        floor_z = e.box_floor_top[2]
        if phase == "grasp":
            self.home_pos, self.home_yaw = e.eef_pos().copy(), e.gripper_closing_axis_yaw()
            self.name = o._pick_target(e.subtask["part_type"])
            if self.name is None:
                return [dict(hold=OPEN)]
            o._rim.pop(self.name, None)
            yaw = o._grasp_yaw(self.name)
            gp = o._gp(self.name)
            z = max(gp[2], floor_z + o.min_z_above_floor)
            align = [dict(pos=[gp[0], gp[1], gp[2] + o.RIM_ALIGN_HEIGHT], yaw=yaw, grip=OPEN, **o.RIM_ALIGN)] \
                if o._is_rim(self.name) else []
            return [dict(pos=[gp[0], gp[1], floor_z + o.hover], yaw=yaw, grip=OPEN), *align,
                    dict(pos=[gp[0], gp[1], z], yaw=yaw, grip=OPEN), dict(hold=CLOSE)]
        p = e.eef_pos()
        if phase == "lift":
            return [dict(pos=[p[0], p[1], floor_z + o.hover], yaw=None, grip=CLOSE), dict(hold=CLOSE)]
        xy, tz = (o._place_target_xy(self.name, o._place_xy()) if self.name else o._place_xy()), e.tray_floor_top[2]
        half_z = o._grip_above_bottom(self.name) if self.name else 0.01
        wps = [dict(pos=[xy[0], xy[1], floor_z + o.hover], yaw=None, grip=CLOSE, gain=o.transport_gain),
               dict(pos=[xy[0], xy[1], tz + o.place_hover + half_z], yaw=None, grip=CLOSE),
               dict(hold=OPEN, n=o.grip_steps),
               dict(pos=[xy[0], xy[1], tz + o.hover], yaw=None, grip=OPEN, tol=0.02)]
        if self.home_pos is not None:
            wps.append(dict(pos=list(self.home_pos), yaw=self.home_yaw, grip=OPEN, tol=0.01, stall_tol=np.inf))
        return wps + [dict(hold=OPEN)]

    def act(self, obs, instruction) -> np.ndarray:
        e, o = self.e, self.orc
        ph = e.subtask["phase"]
        if ph != self.phase:
            self.reset()
            self.phase, self.wps = ph, self._plan(ph)
        while True:
            wp = self.wps[min(self.k, len(self.wps) - 1)]
            a = np.zeros(7, dtype=np.float32)
            if "hold" in wp:
                a[6] = wp["hold"]
                self.n += 1
                if "n" in wp and self.n >= wp["n"]:
                    self._next()
                return a
            dpos = np.asarray(wp["pos"]) - e.eef_pos()
            dist = float(np.linalg.norm(dpos))
            a[:3] = np.clip(dpos / POS_SCALE * wp.get("gain", o.pos_gain), -1.0, 1.0)
            yaw_ok = True
            if wp["yaw"] is not None:
                dyaw = _wrap_half_pi(wp["yaw"] - e.gripper_closing_axis_yaw())
                yaw_ok = abs(dyaw) < o.yaw_tol
                if not yaw_ok:
                    a[5] = np.clip(dyaw / ROT_SCALE, -1.0, 1.0)
            a[6] = wp["grip"]
            if dist < self.best - 0.0005:
                self.best, self.stall = dist, 0
            else:
                self.stall += 1
            reached = (dist < wp.get("tol", o.pos_tol) and yaw_ok) or \
                (self.stall >= o.stall_steps and yaw_ok and dist < wp.get("stall_tol", o.stall_tol))
            if reached or self.n >= o.phase_max_steps:
                self._next()
                continue
            self.n += 1
            return a

    def _next(self):
        self.k += 1
        self.n = self.stall = 0
        self.best = np.inf


__all__ = ["OraclePhaseAgent"]
