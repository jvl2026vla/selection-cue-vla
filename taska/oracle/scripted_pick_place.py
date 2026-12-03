"""Scripted pick-and-place oracle (plan §2-8).

Uses privileged object poses to move ONE part of the requested type from the box to
the tray with OSC delta actions, recording (obs, action) pairs in the exact format the
policy will see.  Successful sub-episodes are exported as LeRobot episodes.

With ``max_regrasps`` a missed grasp (``grasp_failed`` / ``timeout_descend``) is retried in place
(open, rise above the box, pick again, preferring a part not tried yet), all recorded without a
teleport, so the demos also show the recovery from a miss.

With ``diversify`` (``oracle.diversify``, phased demos) every pick draws its own motion: hover / lift /
transport heights, an approach that comes in from a side offset through a waypoint above the part, speeds,
a yaw offset of the grasp, a pause before the fingers close, the release height; and with ``push_prob`` the
target part is shoved a few cm while the hand comes down, after which the oracle stops, rises, re-reads
the part position and grasps it there (recovery demo, recorded in the grasp phase).

OSC facts that matter here (robosuite 1.4 OSC_POSE, control_delta=True):
  * action[:3] * 0.05 m  -> position goal = current EE pos + delta   (re-set every step)
  * action[3:6] * 0.5 rad -> orientation goal = delta ∘ current ori,
    BUT when the rotation delta is exactly zero the previous orientation goal is kept.
  * action[6]: -1 open, +1 close.
  * +drz rotates the finger closing axis counter-clockwise seen from above (verified).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import mujoco
import numpy as np

from taska.envs.gym_wrapper import TaskAGymEnv
from taska.assets.parts import rim_grasp_local
from taska.envs.task_a_env import CLOSE, OPEN

POS_SCALE = 0.05     # m per unit action (OSC output_max)
ROT_SCALE = 0.5      # rad per unit action

# oracle.diversify ranges (uniform; *_steps are integer ranges, inclusive); keys left out of the config use these
DIVERSIFY_DEFAULTS = dict(
    hover=(0.09, 0.15),            # pre-grasp / lift / transport / retreat height above the box floor [m]
    approach_offset=(0.0, 0.04),   # pre-grasp point this far to a random side of the part [m] ...
    mid_height=(0.03, 0.06),       # ... then a waypoint this high straight above the grasp point, then down
    gain=(0.6, 1.0),               # position gain of the approach and the lift (1.0 = the fixed oracle)
    descend_gain=(0.5, 1.0),       # position gain of the final descent
    yaw_slack=0.004,               # grasp yaw: random among the angles whose open fingers clear the neighbours and
                                   # walls by at least (best clearance - yaw_slack) [m] (_clear_grasp_yaw)
    dwell_steps=(0, 4),            # open-hand pause at the grasp height before closing
    grip_steps=(5, 8),             # closing steps (the hold after them keeps the phase length)
    transport_gain=(0.35, 0.6),
    place_hover=(0.035, 0.07),     # release height (grip site above the tray floor, + part half height) [m]
    push_prob=0.0,                 # chance per pick that the target part is shoved during the approach
    push_height=(0.035, 0.07),     # the shove happens once the hand is this low above the grasp point [m]
    push_dist=(0.02, 0.05),        # slide distance [m] (direction: random, free of the walls and other parts)
    push_steps=(3, 6),             # the slide takes this many control steps (yaw also turns up to +-0.5 rad)
    react_steps=(3, 6),            # the oracle stands still this long after noticing, then rises and re-approaches
)


@dataclass
class OracleResult:
    success: bool
    reason: str
    part_name: Optional[str]
    steps: int
    frames: List[dict] = field(default_factory=list)   # {"obs": gym obs, "action": (7,) float32}
    instruction: str = ""
    regrasps: List[str] = field(default_factory=list)   # reasons of the in-place regrasps, in order
    tail_complete: bool = True                           # False: the sub-task horizon cut the idle tail


@dataclass
class PhaseRecord:
    phase: str                                           # grasp | lift | place
    instruction: str
    frames: List[dict]
    ok: bool = False
    reason: str = ""
    steps: int = 0                                       # env steps of the phase (also when not recorded)
    info: dict = field(default_factory=dict)             # diversify: motion parameters, push / recovery


@dataclass
class PhasedOracleResult:
    part_type: str
    part_name: Optional[str]
    phases: List[PhaseRecord]
    success: bool
    reason: str

    def ok_phases(self) -> List[PhaseRecord]:
        return [p for p in self.phases if p.ok]


def _wrap_pi(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def _wrap_half_pi(a: float) -> float:
    """Wrap to [-pi/2, pi/2]: the closing axis is symmetric under 180 deg."""
    a = _wrap_pi(a)
    if a > np.pi / 2:
        a -= np.pi
    elif a < -np.pi / 2:
        a += np.pi
    return float(a)


class ScriptedPickPlace:
    def __init__(
        self,
        env: TaskAGymEnv,
        rng: Optional[np.random.Generator] = None,
        hover: float = 0.12,
        place_hover: float = 0.06,
        pos_tol: float = 0.006,
        yaw_tol: float = 0.05,
        pos_gain: float = 1.0,
        phase_max_steps: int = 60,
        grip_steps: int = 6,
        min_z_above_floor: float = 0.007,   # finger pads span site z -4.4 mm .. +11.6 mm
        grasp_z_offset: float = 0.0,
        action_noise: float = 0.0,
        stall_steps: int = 6,
        stall_tol: float = 0.02,
        transport_gain: float = 0.5,
        idle_tail_steps: int = 0,
        max_regrasps: int = 0,
        diversify: Optional[dict] = None,
    ):
        self.diversify = dict(diversify) if diversify else None
        self._push: Optional[dict] = None            # armed shove of the target part (see _arm_push)
        self._slide: List[np.ndarray] = []           # pending qpos of a shove in progress, one per step
        self._abort = None                           # _move stops when this returns True
        self.idle_tail_steps = int(idle_tail_steps)
        self.max_regrasps = int(max_regrasps)
        self.stall_steps = stall_steps
        self.stall_tol = stall_tol
        self.transport_gain = transport_gain
        self.env = env
        self.e = env.env
        self.rng = rng or np.random.default_rng(0)
        self.hover = hover
        self.place_hover = place_hover
        self.pos_tol = pos_tol
        self.yaw_tol = yaw_tol
        self.pos_gain = pos_gain
        self.phase_max_steps = phase_max_steps
        self.grip_steps = grip_steps
        self.min_z_above_floor = min_z_above_floor
        self.grasp_z_offset = grasp_z_offset
        self.action_noise = action_noise
        self._frames: List[dict] = []
        self._obs = None
        self._truncated = False
        self._record = True
        self._n_steps = 0
        self._rim: dict = {}                         # 'rim' parts: chosen grasp side in the part frame [rad]

    # ------------------------------------------------------------------ low level
    def _step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        if self.action_noise > 0:
            action = action.copy()
            action[:6] += self.rng.normal(0.0, self.action_noise, size=6).astype(np.float32)
        action = np.clip(action, -1.0, 1.0)
        if self._record:
            self._frames.append({"obs": self._obs, "action": action})
        self._obs, _, _, truncated, _ = self.env.step(action)
        self._n_steps += 1
        self._truncated = self._truncated or truncated
        self._push_hook()
        return truncated

    def _move(self, target_pos, target_yaw: Optional[float], gripper: float,
              max_steps: Optional[int] = None, tol: Optional[float] = None,
              stall_tol: Optional[float] = None) -> bool:
        max_steps = max_steps or self.phase_max_steps
        tol = tol or self.pos_tol
        stall_tol = self.stall_tol if stall_tol is None else stall_tol
        best, stall = np.inf, 0
        for _ in range(max_steps):
            if self._abort is not None and self._abort():
                return False
            dpos = np.asarray(target_pos) - self.e.eef_pos()
            dist = float(np.linalg.norm(dpos))
            a = np.zeros(7, dtype=np.float32)
            a[:3] = np.clip(dpos / POS_SCALE * self.pos_gain, -1.0, 1.0)
            yaw_ok = True
            if target_yaw is not None:
                dyaw = _wrap_half_pi(target_yaw - self.e.gripper_closing_axis_yaw())
                yaw_ok = abs(dyaw) < self.yaw_tol
                if not yaw_ok:
                    a[5] = np.clip(dyaw / ROT_SCALE, -1.0, 1.0)
            a[6] = gripper
            if dist < tol and yaw_ok:
                return True
            # OSC has a small steady-state offset; accept once progress stalls close to target
            if dist < best - 0.0005:
                best, stall = dist, 0
            else:
                stall += 1
            if stall >= self.stall_steps and yaw_ok and dist < stall_tol:
                return True
            if self._step(a):
                return False
        return bool(np.linalg.norm(np.asarray(target_pos) - self.e.eef_pos()) < stall_tol)

    def _hold(self, gripper: float, n: int):
        for _ in range(n):
            a = np.zeros(7, dtype=np.float32)
            a[6] = gripper
            if self._step(a):
                return False
        return True

    def _idle_tail(self, home_pos, home_yaw: float):
        """Demo tail (``oracle.idle_tail_s``): return to the home pose, then hold still until
        ``idle_tail_steps`` steps have passed since the release.  Teaches the VLA to stop after a
        placement while the VLM judge's verdict is pending, and leaves the tray unobstructed.

        The return stops wherever progress stalls: after a wrist flip during the sub-task, joint 6
        reaches its limit ~3 cm short of home, and pushing on would record a constant non-zero
        action while the arm stands still."""
        n0 = self._n_steps
        self._move(home_pos, home_yaw, OPEN, max_steps=self.idle_tail_steps, tol=0.01, stall_tol=np.inf)
        if not self._truncated:
            self._hold(OPEN, self.idle_tail_steps - (self._n_steps - n0))

    # ------------------------------------------------------------------ targets
    def _pick_target(self, part_type: str, tried: Sequence[str] = ()) -> Optional[str]:
        cands = [n for n in self.e.parts_of_type(part_type) if self.e.in_box(n) and not self.e.in_tray(n)]
        if not cands:
            return None
        st = self.e.subtask
        if st and "target_part" in st:      # highlight.target=one: the one painted part (TaskAEnv.begin_subtask)
            if st["target_part"] not in cands or st["target_part"] in tried:
                st["target_part"] = self.e.choose_target_part(part_type, exclude=tried)
            return st["target_part"]
        cands = [n for n in cands if n not in tried] or cands   # a regrasp prefers a part not tried yet
        others = [self.e.part_pos(p.name)[:2] for p in self.e.parts if p.name not in cands]
        if not others or len(cands) == 1:
            return cands[int(self.rng.integers(len(cands)))]
        # prefer the candidate with most clearance from other parts
        def clearance(n):
            p = self.e.part_pos(n)[:2]
            return min(np.linalg.norm(p - o) for o in others) if others else 1.0
        return max(cands, key=clearance)

    def _grasp_yaw(self, name: str) -> Optional[float]:
        """Closing-axis yaw for the grasp.

        'across' parts: perpendicular to the part's local x axis.
        symmetric parts: parallel to the nearest box wall so the open fingers
        (±4 cm along the closing axis) do not hit the wall.
        """
        spec = self.e.part_by_name[name].spec
        if spec.grasp_mode == "rim":
            return self._rim_choose(name, 0.0)
        if spec.grasp_mode == "across":
            return self.e.part_axis_yaw(name) + np.pi / 2
        pos = self.e.part_pos(name)
        c = self.e.box_floor_top
        ix, iy = self.e.box.inner_size / 2.0
        # the hand is long along the closing axis: pick the axis with more room to the walls
        room_x = ix - abs(pos[0] - c[0])
        room_y = iy - abs(pos[1] - c[1])
        return 0.0 if room_x >= room_y else np.pi / 2

    # open Panda fingers seen from above: inner faces 3.9 cm from the grip site along the closing axis, ~1.3 cm
    # thick, ~1.8 cm wide; the tips reach 4.4 mm below the grip site, i.e. down among the parts at the grasp height
    _FINGER_PTS = np.array([(a, b) for a in (0.040, 0.046, 0.052) for b in (-0.009, 0.0, 0.009)])

    def _finger_clearance(self, name: str, yaws: np.ndarray) -> np.ndarray:
        """Smallest gap [m] between the open fingers (both sides) and any other part in the box or a box wall, per
        closing-axis yaw, with the grasp point of ``name`` as the centre."""
        e = self.e
        gp = e.part_grasp_point(name)[:2]
        c = e.box_floor_top[:2]
        half = e.box_inner_half()
        others = [(e.part_pos(p.name)[:2], float(max(p.half_size[:2]))) for p in e.parts
                  if p.name != name and e.in_box(p.name)]
        out = np.empty(len(yaws))
        for k, yaw in enumerate(yaws):
            ax, perp = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
            pts = np.array([gp + sgn * a * ax + b * perp for sgn in (1, -1) for a, b in self._FINGER_PTS])
            gap = np.min(half - np.abs(pts - c))
            for o, r in others:
                gap = min(gap, float(np.min(np.linalg.norm(pts - o, axis=1))) - r)
            out[k] = gap
        return out

    def _clear_grasp_yaw(self, name: str, slack: float) -> float:
        """Closing-axis yaw for ``diversify`` picks: random among the yaws (5 deg steps) whose open fingers keep at
        least (best clearance - ``slack``) from the neighbours and walls, so the hand comes down between the parts
        of a dense box (the fixed oracle only looks at the walls)."""
        if self._is_rim(name):
            return self._rim_choose(name, slack)
        yaws = np.linspace(0.0, np.pi, 36, endpoint=False)
        gap = self._finger_clearance(name, yaws)
        ok = np.flatnonzero(gap >= gap.max() - slack)
        return float(yaws[int(self.rng.choice(ok))])

    # ------------------------------------------------------------------ rim grasps (parts.COMP_CATALOG)
    # rim grasps: the finger going into the hole has ~7 mm to the far side of the hole, while a fast 8 cm descent
    # drifts up to ~2 cm sideways, so the hand first settles right above the part (fingertips ~1.5 cm over the
    # top) within 3 mm and then comes down the short rest of the way
    RIM_ALIGN_HEIGHT = 0.03
    RIM_ALIGN = dict(tol=0.003, stall_tol=0.004)

    def _is_rim(self, name: str) -> bool:
        return self.e.part_by_name[name].spec.grasp_mode == "rim"

    def _rim_point(self, name: str, theta_local: float) -> np.ndarray:
        e = self.e
        part = e.part_by_name[name]
        return e.part_pos(name) + e.part_xmat(name) @ rim_grasp_local(part.spec, theta_local, part.scale)

    def _rim_clearance(self, name: str, theta_local: float) -> float:
        """Smallest gap [m] between the outer open finger of a rim grasp on side ``theta_local`` and the other parts
        in the box (all as tall as the part, so always in the way) and the box walls (only when the finger tips come
        down below the wall top).  The other finger is inside the hole."""
        e = self.e
        gp = self._rim_point(name, theta_local)
        a = e.part_axis_yaw(name) + theta_local
        ax, perp = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        pts = np.array([gp[:2] + s * ax + b * perp for s, b in self._FINGER_PTS])
        gap = np.inf
        if gp[2] - 0.0044 < e.box_floor_top[2] + e.box.wall_height + 0.005:
            gap = float(np.min(e.box_inner_half() - np.abs(pts - e.box_floor_top[:2])))
        for p in e.parts:
            if p.name != name and e.in_box(p.name):
                gap = min(gap, float(np.min(np.linalg.norm(pts - e.part_pos(p.name)[:2], axis=1))) - float(max(p.half_size[:2])))
        return gap

    def _rim_choose(self, name: str, slack: float) -> float:
        """Rim grasp side: random among the sides (5 deg steps) whose outer finger keeps at least (best clearance -
        ``slack``) from the walls and the other parts (the best side when slack is 0).  Kept in the part frame, so
        the grasp point follows the part if it is pushed; returns the closing-axis yaw (radial)."""
        th = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
        gap = np.array([self._rim_clearance(name, t) for t in th])
        ok = np.flatnonzero(gap >= gap.max() - slack) if slack > 0 else [int(np.argmax(gap))]
        self._rim[name] = float(th[int(self.rng.choice(ok))])
        return _wrap_pi(self.e.part_axis_yaw(name) + self._rim[name])

    def _gp(self, name: str) -> np.ndarray:
        """Grasp point: the part's catalog grasp point, or for a rim part the middle of the wall on the chosen side
        (chosen now, best side, if no side was picked yet)."""
        if not self._is_rim(name):
            return self.e.part_grasp_point(name)
        if name not in self._rim:
            self._rim_choose(name, 0.0)
        return self._rim_point(name, self._rim[name])

    def _place_target_xy(self, name: str, xy: np.ndarray) -> np.ndarray:
        """Hand xy that puts the held part's centre on ``xy``: a rim grasp holds the part ~3.5 cm off-centre."""
        if not self._is_rim(name):
            return xy
        return np.asarray(xy) + (self.e.eef_pos()[:2] - self.e.part_pos(name)[:2])

    def _grip_above_bottom(self, name: str) -> float:
        """Height of the grip site above the bottom of the held part (the release height refers to the bottom)."""
        part = self.e.part_by_name[name]
        h = float(part.half_size[2])
        return 2 * h - part.spec.grasp_depth * part.scale if self._is_rim(name) else h

    def _place_xy(self) -> np.ndarray:
        tray = self.e.tray
        c = self.e.tray_floor_top
        r = max(float(max(p.half_size[:2])) for p in self.e.parts)
        ix, iy = tray.inner_size / 2.0 - max(0.05, r + 0.01)
        occupied = [self.e.part_pos(p.name)[:2] for p in self.e.parts if self.e.in_tray(p.name)]
        best, best_d = None, -1.0
        for _ in range(64):
            xy = c[:2] + self.rng.uniform([-ix, -iy], [ix, iy])
            d = min([np.linalg.norm(xy - o) for o in occupied], default=1.0)
            if d > best_d:
                best, best_d = xy, d
            if best_d > max(0.09, 2 * r + 0.01):
                break
        return best

    # ------------------------------------------------------------------ diversify
    def _variation(self) -> dict:
        """Motion parameters of one pick (fixed oracle values without ``diversify``)."""
        if not self.diversify:
            return dict(hover=self.hover, offset=np.zeros(2), mid=None, gain=self.pos_gain, descend_gain=self.pos_gain,
                        dwell=0, grip_steps=self.grip_steps, lift_hover=self.hover,
                        lift_gain=self.pos_gain, transport_hover=self.hover, transport_gain=self.transport_gain,
                        place_hover=self.place_hover, retreat_hover=self.hover, push=False)
        d = {**DIVERSIFY_DEFAULTS, **self.diversify}
        u = lambda k: float(self.rng.uniform(*d[k]))
        n = lambda k: int(self.rng.integers(d[k][0], d[k][1] + 1))
        ang, r = self.rng.uniform(0.0, 2 * np.pi), u("approach_offset")
        return dict(hover=u("hover"), offset=r * np.array([np.cos(ang), np.sin(ang)]), mid=u("mid_height"),
                    gain=u("gain"), descend_gain=u("descend_gain"), yaw_slack=float(d["yaw_slack"]), dwell=n("dwell_steps"),
                    grip_steps=n("grip_steps"), lift_hover=u("hover"), lift_gain=u("gain"), transport_hover=u("hover"),
                    transport_gain=u("transport_gain"), place_hover=u("place_hover"), retreat_hover=u("hover"),
                    push=bool(self.rng.random() < float(d["push_prob"])), push_height=u("push_height"),
                    react=n("react_steps"))

    def _plan_slide(self, name: str):
        """qpos per step of a shove of ``name`` along the box floor, or None when no direction is free of the
        walls and the other parts along the whole path."""
        e, d = self.e, {**DIVERSIFY_DEFAULTS, **self.diversify}
        part = e.part_by_name[name]
        jn = part.joints[0]
        q = np.array(e.sim.data.get_joint_qpos(jn), dtype=float)
        c = e.box_floor_top[:2]
        half = e.box_inner_half() - 0.008
        r = float(max(part.half_size[:2]))
        others = [(e.part_pos(o.name)[:2], float(max(o.half_size[:2]))) for o in e.parts
                  if o.name != name and e.in_box(o.name)]
        for _ in range(40):
            dist, ang = self.rng.uniform(*d["push_dist"]), self.rng.uniform(0.0, 2 * np.pi)
            delta = dist * np.array([np.cos(ang), np.sin(ang)])
            path = [q[:2] + f * delta for f in np.linspace(0.2, 1.0, 5)]
            if all(np.all(np.abs(xy - c) + r <= half) and all(np.linalg.norm(xy - o) >= r + ro + 0.004 for o, ro in others)
                   for xy in path):
                break
        else:
            return None
        n = int(self.rng.integers(d["push_steps"][0], d["push_steps"][1] + 1))
        dyaw = float(self.rng.uniform(-0.5, 0.5))
        frames = []
        for k in range(1, n + 1):
            f = k / n
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, np.array([np.cos(f * dyaw / 2), 0.0, 0.0, np.sin(f * dyaw / 2)]), q[3:7])
            frames.append(np.concatenate([q[:2] + f * delta, q[2:3], quat]))
        return frames, dict(dist=round(float(dist), 4), dir_deg=round(float(np.degrees(ang)), 1),
                            yaw_deg=round(float(np.degrees(dyaw)), 1), steps=n)

    def _push_hook(self):
        """Called after every env step: plays a planned slide, or starts it once the hand is low enough above the
        target (``_push`` armed by the grasp approach)."""
        e = self.e
        if self._slide:
            jn = e.part_by_name[self._push["name"]].joints[0]
            e.sim.data.set_joint_qpos(jn, self._slide.pop(0))
            e.sim.data.set_joint_qvel(jn, np.zeros(6))
            e.sim.forward()
            return
        p = self._push
        if p is None or p["done"]:
            return
        gp, ee = self._gp(p["name"]), e.eef_pos()
        if ee[2] - gp[2] <= p["height"] and np.linalg.norm(ee[:2] - gp[:2]) <= 0.025:
            p["done"] = True
            plan = self._plan_slide(p["name"])
            if plan is None:
                p["info"]["push"] = "no_room"
                return
            self._slide, pinfo = plan
            p["info"]["push"] = dict(pinfo, hand_above_m=round(float(ee[2] - gp[2]), 4))

    def _approach_and_descend(self, name: str, v: dict, floor_z: float, info: dict):
        """Open hand from wherever it is to the grasp height on ``name``.  Returns (ok, reason, grasp point).

        Fixed oracle: hover straight above the part, re-read its position, straight down.  ``diversify``: yaw from
        ``_clear_grasp_yaw``, hover above a side offset, a waypoint ``mid`` above the part, down; with ``push`` the part is shoved on the way
        down (``_push_hook``); a part that moves more than 8 mm from where the hand is heading stops the motion,
        and after ``react`` still steps the hand rises, re-reads the part and comes down on it again."""
        e = self.e
        self._rim.pop(name, None)
        yaw = self._grasp_yaw(name) if not self.diversify else self._clear_grasp_yaw(name, v["yaw_slack"])
        gp = self._gp(name)
        z_grasp = max(gp[2] + self.grasp_z_offset, floor_z + self.min_z_above_floor)
        rim = self._is_rim(name)
        if not self.diversify:
            if not self._move([gp[0], gp[1], floor_z + self.hover], yaw, OPEN):
                return False, "timeout_pregrasp", gp
            gp = self._gp(name)
            if rim and not self._move([gp[0], gp[1], gp[2] + self.RIM_ALIGN_HEIGHT], yaw, OPEN, **self.RIM_ALIGN):
                return False, "timeout_descend", gp
            if not self._move([gp[0], gp[1], z_grasp], yaw, OPEN, tol=self.pos_tol):
                return False, "timeout_descend", gp
            return True, "ok", gp
        gain0 = self.pos_gain
        info["recoveries"] = 0
        try:
            self.pos_gain = v["gain"]
            off = v["offset"]
            if not self._move([gp[0] + off[0], gp[1] + off[1], floor_z + v["hover"]], yaw, OPEN):
                return False, "timeout_pregrasp", gp
            if v["push"]:
                self._push = dict(name=name, height=v["push_height"], done=False, info=info)
                info["push"] = "armed"
            for k in range(3):
                if k > 0:   # after a shove: the part has new neighbours
                    yaw = self._clear_grasp_yaw(name, v["yaw_slack"])
                gp = self._gp(name)
                z_grasp = max(gp[2] + self.grasp_z_offset, floor_z + self.min_z_above_floor)
                aim = gp[:2].copy()
                moved = lambda: float(np.linalg.norm(self._gp(name)[:2] - aim)) > 0.008
                self._abort = moved
                self.pos_gain = v["gain"]
                ok = self._move([gp[0], gp[1], gp[2] + v["mid"]], yaw, OPEN, **(self.RIM_ALIGN if rim else {}))
                if ok:
                    self.pos_gain = v["descend_gain"]
                    ok = self._move([gp[0], gp[1], z_grasp], yaw, OPEN, tol=self.pos_tol)
                self._abort = None
                if ok:
                    return True, "ok", gp
                if self._truncated or not moved():
                    return False, "timeout_descend", gp
                # the part moved under the hand: stand still, wait for it to settle, rise, re-read, come back
                info["recoveries"] += 1
                self._hold(OPEN, v["react"])
                while self._slide and not self._truncated:
                    self._hold(OPEN, 1)
                p, gp = e.eef_pos(), self._gp(name)
                self.pos_gain = v["gain"]
                self._move([p[0], p[1], max(p[2], gp[2] + v["mid"] + 0.02)], None, OPEN)
            return False, "timeout_descend", gp
        finally:
            self.pos_gain = gain0
            self._abort = None
            self._push = None
            self._slide = []

    # ------------------------------------------------------------------ phased
    def run_phased(self, part_type: str, record: bool = True, grasp_hold_steps: int = 30,
                   lift_hold_steps: int = 30) -> "PhasedOracleResult":
        """One pick-and-place as three recorded phases, each with its own instruction
        (``env.begin_phase``) and step counter:

          grasp  pre-grasp hover, descend, close, then hold closed for ``grasp_hold_steps``
          lift   rise above the box, then hold still for ``lift_hold_steps``
          place  transport, lower, release, retreat, idle tail (home, hold still)

        The holds teach the VLA to stop once a phase is complete while the VLM judge is deciding
        (like the idle tail after a placement).  No in-place regrasp: in the phased loop a missed
        grasp is a failed phase, and the judge sends the arm home for a fresh attempt.
        ``ok`` per phase is decided afterwards: grasp and lift are ok only if the part really came up
        with the gripper; place is ok when ``check_item`` passes."""
        e = self.e
        self._record = record
        e.begin_subtask(part_type)
        home_pos, home_yaw = e.eef_pos().copy(), e.gripper_closing_axis_yaw()
        floor_z = e.box_floor_top[2]
        phases: List[PhaseRecord] = []
        name = None

        n0 = [0]

        def close_phase():
            if phases:
                phases[-1].steps = self._n_steps - n0[0]

        def start(phase):
            close_phase()
            instr = self.env.begin_phase(phase)
            self._frames, self._truncated = [], False
            self._obs = self.env.current_obs()
            n0[0] = self._n_steps
            phases.append(PhaseRecord(phase, instr, self._frames))

        def finish(reason):
            close_phase()
            if phases and not phases[-1].reason:
                phases[-1].reason = "truncated" if self._truncated else reason
            return PhasedOracleResult(part_type=part_type, part_name=name, phases=phases,
                                      success=reason == "ok", reason=phases[-1].reason if phases else reason)

        # grasp
        start("grasp")
        name = self._pick_target(part_type)
        if name is None:
            return finish("no_candidate_in_box")
        v = self._variation()
        if self.diversify:
            phases[-1].info["motion"] = {k: (np.round(x, 4).tolist() if isinstance(x, np.ndarray) else
                                             round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}
        ok, reason, gp = self._approach_and_descend(name, v, floor_z, phases[-1].info)
        if not ok:
            return finish(reason)
        self._hold(OPEN, v["dwell"])
        self._hold(CLOSE, v["grip_steps"])
        self._hold(CLOSE, grasp_hold_steps + self.grip_steps - v["grip_steps"])
        phases[-1].reason = "truncated" if self._truncated else "ok"
        if self._truncated:
            return finish("truncated")

        # lift
        start("lift")
        z0 = e.part_pos(name)[2]
        gain = self.pos_gain
        self.pos_gain = v["lift_gain"]
        lifted_up = self._move([gp[0], gp[1], floor_z + v["lift_hover"]], None, CLOSE)
        self.pos_gain = gain
        if not lifted_up:
            return finish("timeout_lift")
        lifted = e.is_grasped(name) or e.part_pos(name)[2] - z0 > 0.03
        if not lifted:
            phases[0].ok = False
            return finish("grasp_failed")
        self._hold(CLOSE, lift_hold_steps)
        if self._truncated:
            return finish("truncated")
        if not (e.is_held(name) and e.part_pos(name)[2] - z0 > 0.03):   # slipped during the hold
            return finish("dropped_in_lift")
        phases[0].ok = phases[1].ok = True
        phases[1].reason = "ok"

        # place
        start("place")
        xy = self._place_target_xy(name, self._place_xy())
        tz = e.tray_floor_top[2]
        gain = self.pos_gain
        self.pos_gain = min(gain, v["transport_gain"])
        moved = self._move([xy[0], xy[1], floor_z + v["transport_hover"]], None, CLOSE)
        self.pos_gain = gain
        if not moved:
            return finish("timeout_transport")
        if not (e.is_grasped(name) or np.linalg.norm(e.part_pos(name) - e.eef_pos()) < 0.06):
            return finish("dropped_in_transport")
        half_z = self._grip_above_bottom(name)
        if not self._move([xy[0], xy[1], tz + v["place_hover"] + half_z], None, CLOSE):
            return finish("timeout_lower")
        self._hold(OPEN, v["grip_steps"])
        if not self._move([xy[0], xy[1], tz + v["retreat_hover"]], None, OPEN, tol=0.02):
            return finish("timeout_retreat")
        self._hold(OPEN, 4)
        if self.idle_tail_steps > 0:
            self._idle_tail(home_pos, home_yaw)
        ok = e.check_item(part_type)
        phases[2].ok = bool(ok and not self._truncated)
        return finish("ok" if phases[2].ok else ("truncated" if self._truncated else "placement_check_failed"))

    # ------------------------------------------------------------------ main
    def run_subtask(self, part_type: str, record: bool = True, begin: bool = True) -> OracleResult:
        e = self.e
        self._frames, self._truncated, self._record = [], False, record
        instruction = e.begin_subtask(part_type) if begin else e.instruction_text
        self._obs = self.env.current_obs()
        home_pos, home_yaw = e.eef_pos().copy(), e.gripper_closing_axis_yaw()

        name, tried, regrasps = None, [], []
        floor_z = e.box_floor_top[2]

        def fail(reason):
            reason = "truncated" if self._truncated else reason
            return OracleResult(False, reason, name, len(self._frames), self._frames, instruction, regrasps)

        while True:
            name = self._pick_target(part_type, tried)
            if name is None:
                return fail("no_candidate_in_box")
            tried.append(name)
            self._rim.pop(name, None)
            yaw = self._grasp_yaw(name)
            gp = self._gp(name)
            z_grasp = max(gp[2] + self.grasp_z_offset, floor_z + self.min_z_above_floor)

            # 1. pre-grasp hover, align yaw
            if not self._move([gp[0], gp[1], floor_z + self.hover], yaw, OPEN):
                return fail("timeout_pregrasp")
            # 2. descend (re-read grasp point in case the part moved)
            gp = self._gp(name)
            missed = None
            if not self._move([gp[0], gp[1], z_grasp], yaw, OPEN, tol=self.pos_tol):
                missed = "timeout_descend"
            else:
                # 3. close
                self._hold(CLOSE, self.grip_steps)
                # 4. lift
                z0 = e.part_pos(name)[2]
                if not self._move([gp[0], gp[1], floor_z + self.hover], None, CLOSE):
                    return fail("timeout_lift")
                if not (e.is_grasped(name) or e.part_pos(name)[2] - z0 > 0.03):
                    missed = "grasp_failed"
            if missed is None:
                break
            if self._truncated or len(regrasps) >= self.max_regrasps:
                return fail(missed)
            # in-place regrasp (recorded, no teleport): open, rise above the box, pick again
            regrasps.append(missed)
            self._hold(OPEN, self.grip_steps)
            p = e.eef_pos()
            self._move([p[0], p[1], floor_z + self.hover], None, OPEN)
        # 5. transport (slower to avoid slipping)
        xy = self._place_target_xy(name, self._place_xy())
        tz = e.tray_floor_top[2]
        gain = self.pos_gain
        self.pos_gain = min(gain, self.transport_gain)
        moved = self._move([xy[0], xy[1], floor_z + self.hover], None, CLOSE)
        self.pos_gain = gain
        if not moved:
            return fail("timeout_transport")
        if not (e.is_grasped(name) or np.linalg.norm(e.part_pos(name) - e.eef_pos()) < 0.06):
            return fail("dropped_in_transport")
        # 6. lower & release
        half_z = self._grip_above_bottom(name)
        if not self._move([xy[0], xy[1], tz + self.place_hover + half_z], None, CLOSE):
            return fail("timeout_lower")
        self._hold(OPEN, self.grip_steps)
        # 7. retreat
        if not self._move([xy[0], xy[1], tz + self.hover], None, OPEN, tol=0.02):
            return fail("timeout_retreat")
        self._hold(OPEN, 4)   # let the part settle
        if self.idle_tail_steps > 0:
            self._idle_tail(home_pos, home_yaw)

        ok = e.check_item(part_type)
        reason = "ok" if ok else ("truncated" if self._truncated else "placement_check_failed")
        return OracleResult(ok, reason, name, len(self._frames), self._frames, instruction, regrasps,
                            tail_complete=not (self.idle_tail_steps > 0 and self._truncated))
