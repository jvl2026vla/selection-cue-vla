"""Gymnasium wrapper exposing LeRobot-style observations (spec §8, §9, §12; plan §2-1/2-2).

obs = {
  "observation.images.agentview": uint8 (H, W, 3), upright
  "observation.images.wrist":     uint8 (H, W, 3), upright
  "observation.state":            float32 (8,) = eef_pos(3) + eef_axis_angle(3) + gripper_qpos(2)
  "joint_positions": (7,), "joint_velocities": (7,), "ee_pose": (7,) [x,y,z,qx,qy,qz,qw],
  "gripper_state": (1,) opening width [m], "instruction_text": str
}
With ``highlight.enabled`` the two images show the sub-task's target parts painted in its colour
(taska.perception.highlight); the unpainted images stay available as ``env.raw_images``.
action = float32 (7,) in [-1, 1]: OSC delta [dx,dy,dz,drx,dry,drz] (scaled to ±0.05 m / ±0.5 rad
by the controller) + gripper (-1 open, +1 close).
"""
from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import robosuite.utils.transform_utils as T

from taska.envs.task_a_env import TaskAEnv
from taska.tasks.command_sampler import Command
from taska.utils.camera import upright

STATE_NAMES = ["eef_x", "eef_y", "eef_z", "eef_ax", "eef_ay", "eef_az", "gripper_q0", "gripper_q1"]
ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
IMAGE_KEYS = {"agentview": "observation.images.agentview", "wrist": "observation.images.wrist"}


class TaskAGymEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config: Optional[dict] = None):
        super().__init__()
        self.env = TaskAEnv(config)
        H, W = self.env.cfg["camera"]["height"], self.env.cfg["camera"]["width"]
        self.horizon_subtask = int(self.env.cfg["sim"]["horizon_subtask"])
        img = spaces.Box(0, 255, (H, W, 3), np.uint8)
        self.observation_space = spaces.Dict({
            IMAGE_KEYS["agentview"]: img,
            IMAGE_KEYS["wrist"]: img,
            "observation.state": spaces.Box(-np.inf, np.inf, (8,), np.float32),
            "joint_positions": spaces.Box(-np.inf, np.inf, (7,), np.float32),
            "joint_velocities": spaces.Box(-np.inf, np.inf, (7,), np.float32),
            "ee_pose": spaces.Box(-np.inf, np.inf, (7,), np.float32),
            "gripper_state": spaces.Box(0.0, 0.1, (1,), np.float32),
            "instruction_text": spaces.Text(max_length=256),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (7,), np.float32)
        self._raw = None
        self.raw_images: dict = {}
        self.highlighter = None
        hcfg = self.env.cfg.get("highlight") or {}
        if hcfg.get("enabled"):
            from taska.perception.highlight import Highlighter
            self.highlighter = Highlighter(self.env, hcfg)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        command = (options or {}).get("command")
        if isinstance(command, dict):
            command = Command.from_dict(command)
        self._raw = self.env.reset(seed=seed, command=command)
        return self._convert(self._raw), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._raw, _, _, _ = self.env.step(action)
        status = self.env.get_success_status()
        terminated = bool(status["success"])
        st = self.env.subtask
        truncated = bool(st is not None and st["step"] >= st.get("horizon", self.horizon_subtask))
        return self._convert(self._raw), float(terminated), terminated, truncated, self._info(status)

    def render(self):
        if self._raw is None:
            return None
        return upright(self._raw[f"{self.env.agentview_cam}_image"])

    def close(self):
        if self.highlighter is not None:
            self.highlighter.close()
        self.env.close()

    # ------------------------------------------------------------------ project API (§12)
    @property
    def command(self):
        return self.env.command

    def begin_subtask(self, part_type: str) -> str:
        return self.env.begin_subtask(part_type)

    def begin_phase(self, phase: str) -> str:
        return self.env.begin_phase(phase)

    def end_subtask(self, go_home: bool = True):
        self.env.end_subtask(go_home=go_home)
        self._raw = self.env._get_observations(force_update=True)

    def check_item(self, part_type: Optional[str] = None) -> bool:
        return self.env.check_item(part_type)

    def go_home(self, mode: Optional[str] = None, on_step=None) -> int:
        n = self.env.go_home(mode=mode, on_step=on_step)
        self._raw = self.env._get_observations(force_update=True)
        return n

    def get_success_status(self) -> dict:
        return self.env.get_success_status()

    def current_obs(self) -> dict:
        self._raw = self.env._get_observations(force_update=True)
        return self._convert(self._raw)

    def render_monitor(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB image of the instruction monitor (VLM input; not a policy observation)."""
        return self.env.render_monitor(width=width, height=height)

    def render_trayview(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB image of box + tray + gripper (VLM progress judge; not a policy observation)."""
        return self.env.render_trayview(width=width, height=height)

    def render_traytop(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB image of the tray from straight above (VLM phase judge; not a policy observation)."""
        return self.env.render_traytop(width=width, height=height)

    def render_boxview(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB side image of the box and gripper (VLM phase judge; not a policy observation)."""
        return self.env.render_boxview(width=width, height=height)

    def render_wrist_hires(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """High-resolution render of the wrist camera (VLM phase judge; the policy keeps its 256x256 image)."""
        return self.env.render_wrist_hires(width=width, height=height)

    # ------------------------------------------------------------------ conversion
    def _convert(self, raw) -> dict:
        pf = self.env.robots[0].robot_model.naming_prefix
        eef_pos = np.asarray(raw[f"{pf}eef_pos"], dtype=np.float32)
        eef_quat = np.asarray(raw[f"{pf}eef_quat"], dtype=np.float64)  # xyzw
        axang = T.quat2axisangle(eef_quat).astype(np.float32)
        gq = np.asarray(raw[f"{pf}gripper_qpos"], dtype=np.float32)
        state = np.concatenate([eef_pos, axang, gq[:2]]).astype(np.float32)
        robot = self.env.robots[0]
        qpos = np.asarray(self.env.sim.data.qpos[robot._ref_joint_pos_indexes], dtype=np.float32)
        qvel = np.asarray(self.env.sim.data.qvel[robot._ref_joint_vel_indexes], dtype=np.float32)
        images = {IMAGE_KEYS["agentview"]: upright(raw[f"{self.env.agentview_cam}_image"]),
                  IMAGE_KEYS["wrist"]: upright(raw[f"{self.env.wrist_cam}_image"])}
        self.raw_images = images
        if self.highlighter is not None:
            images = self.highlighter.apply(images, {IMAGE_KEYS["agentview"]: self.env.agentview_cam,
                                                     IMAGE_KEYS["wrist"]: self.env.wrist_cam})
        return {
            **images,
            "observation.state": state,
            "joint_positions": qpos,
            "joint_velocities": qvel,
            "ee_pose": np.concatenate([eef_pos, eef_quat.astype(np.float32)]),
            "gripper_state": np.array([self.env.gripper_width()], dtype=np.float32),
            "instruction_text": self.env.instruction_text,
        }

    def _info(self, status: Optional[dict] = None) -> dict:
        st = self.env.subtask
        return {
            "command": self.env.command.to_dict() if self.env.command else None,
            "subtask": None if st is None else {k: v for k, v in st.items() if k != "tray_counts_start"},
            "success_status": status if status is not None else self.env.get_success_status(),
            "_priv_object_poses": self.env.get_object_poses(),
            "_priv_step_count": 0 if st is None else st["step"],
            "_priv_tray_counts": self.env.tray_counts(),
        }
