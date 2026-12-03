"""Task A robosuite environment (spec §2-§4, §6, §10, §12).

Scene: table + parts box + tray + N procedurally generated parts, manipulated by the
LIBERO ``MountedPanda`` with the robosuite ``OSC_POSE`` controller (the exact robot
setup of the existing LIBERO / openvla-oft experiments).

Episode structure (see plan §0):

    reset(seed)                      -> samples a multi-item Command, fills the box
    begin_subtask(part_type)         -> single-part instruction for the VLA
    step(action) ...                 -> 7-D OSC delta action [dx,dy,dz,drx,dry,drz,grip]
    check_item(part_type)            -> did exactly one more part of that type land in the tray?
    end_subtask()                    -> go_home() (robot only; objects keep their state)
    get_success_status()             -> check_overall(command)

Everything prefixed ``_priv`` / returned by ``get_object_poses()`` is simulator-privileged
information and must not be fed to the policy.
"""
from __future__ import annotations

import os
import random
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

import mujoco
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.errors import RandomizationError
from robosuite.utils.mjcf_utils import array_to_string
import robosuite.utils.transform_utils as T

import taska.robots  # noqa: F401  (registers MountedPanda)
from taska.assets.containers import Container
from taska.assets.instruction_board import InstructionBoardRenderer
from taska.assets.monitor import InstructionMonitor
from taska.assets.parts import PART_CATALOG, _build_geoms, active_catalog, make_part, use_catalog
from taska.tasks.command_sampler import (PHASES, Command, highlight_instruction, phase_instruction, sample_command,
                                        subtask_instruction, validate_command)
from taska.utils.camera import look_at_quat, upright
from taska.utils.config import load_config, merge
from taska.utils.randomization import sample_grid, sample_placements, sample_scatter

OPEN, CLOSE = -1.0, 1.0   # robosuite gripper action convention
RAND_LIGHT = "taska_rand_light"   # extra spot light added when randomization.lighting is on

_RADIUS_CACHE: Dict[tuple, float] = {}


def part_radius(part_type: str, scale: float = 1.0) -> float:
    """Footprint half size of a part type (all parts are round or hexagonal), without building the part."""
    key = (active_catalog(), part_type, float(scale))
    if key not in _RADIUS_CACHE:
        _, half, _ = _build_geoms(PART_CATALOG[part_type], scale)
        _RADIUS_CACHE[key] = float(max(half[0], half[1]))
    return _RADIUS_CACHE[key]


class TaskAEnv(SingleArmEnv):
    GRIP_OPEN_WIDTH = 0.0785      # Panda finger gap when fully open [m] (measured)
    GRIP_EMPTY_WIDTH = 0.008      # closed on nothing: the gap shrinks below this
    GRIP_STILL_SPEED = 0.001      # finger gap rate [m/s] below which the fingers have stopped closing / opening
    def __init__(self, config: Optional[dict] = None, **robosuite_kwargs):
        cfg = merge(load_config(), config)
        self.cfg = cfg
        use_catalog(str(cfg["parts"].get("catalog", "sim")))   # before any part is built
        sim, scene, cam = cfg["sim"], cfg["scene"], cfg["camera"]
        self.table_full_size = tuple(scene["table_full_size"])
        self.table_offset = tuple(scene["table_offset"])
        self.agentview_cam = cam["agentview"]
        self.wrist_cam = cam["wrist"]

        self._rng = np.random.default_rng(0)
        self._placement_rng = np.random.default_rng(0)
        self._command: Optional[Command] = None
        self._distractors: List[str] = []
        # parts to instantiate on the next (hard) reset: list of (instance_name, part_type).
        # The constructor builds a placeholder scene; reset() rebuilds it for the sampled command.
        first = cfg["command"]["part_types"][0]
        self._episode_parts: List[tuple] = [(f"{first}_0", first)]
        self.parts = []
        self.box: Optional[Container] = None
        self.tray: Optional[Container] = None
        self._subtask: Optional[dict] = None
        self._last_seed: Optional[int] = None
        # randomization.scene_mix: per-episode scene kind; dense / grid scenes are planned before the model is
        # built ({name: (xy relative to the box floor centre, yaw)}), see _plan_scene
        self._planned: Optional[Dict[str, tuple]] = None
        self.scene_info: dict = {}

        # instruction monitor: the screen texture PNG is rewritten from the sampled command on every
        # (hard) reset, before the MJCF is rebuilt, so MuJoCo re-reads it when the model is recompiled.
        self.monitor_cfg = dict(scene.get("monitor") or {"enabled": False})
        self.monitor: Optional[InstructionMonitor] = None
        self.screen_center: Optional[np.ndarray] = None
        self.monitor_cam: Optional[str] = None
        self.tray_cam: Optional[str] = None
        self.box_cam: Optional[str] = None
        self.traytop_cam: Optional[str] = None
        self._tex_dir = tempfile.mkdtemp(prefix="taska_monitor_")
        self._board_png = os.path.join(self._tex_dir, "board.png")
        self._board = InstructionBoardRenderer(self.monitor_cfg) if self.monitor_cfg.get("enabled", False) else None

        controller = load_controller_config(default_controller=sim["controller"])
        kwargs = dict(
            robots=sim["robot"],
            controller_configs=controller,
            mount_types="default",
            gripper_types="default",
            initialization_noise=None,   # randomization.robot_init_jitter is applied by _home_qpos (also on go_home)
            use_camera_obs=True,
            has_renderer=False,
            has_offscreen_renderer=True,
            render_camera=self.agentview_cam,
            render_gpu_device_id=sim["render_gpu_device_id"],
            control_freq=sim["control_freq"],
            horizon=10 ** 9,
            ignore_done=True,
            hard_reset=True,
            camera_names=[self.agentview_cam, self.wrist_cam],
            camera_heights=cam["height"],
            camera_widths=cam["width"],
            camera_depths=False,
        )
        kwargs.update(robosuite_kwargs)
        if not kwargs.get("hard_reset", True):
            raise ValueError("TaskAEnv requires hard_reset=True (per-episode monitor texture reload)")
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ model
    def _load_model(self):
        super()._load_model()
        scene, pcfg = self.cfg["scene"], self.cfg["parts"]

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=(1, 0.005, 0.0001),
            table_offset=self.table_offset,
        )
        arena.set_origin([0, 0, 0])
        self.table_top = np.array(arena.table_top_abs, dtype=float)
        if self.cfg["randomization"].get("lighting"):
            # second light whose position, strength and colour _randomize_lighting draws per episode (only added
            # when lighting randomization is on, so the default scene renders exactly as before)
            arena.worldbody.append(ET.Element("light", {
                "name": RAND_LIGHT, "type": "spot", "pos": "0 0 2", "dir": "0 0 -1", "cutoff": "45",
                "castshadow": "false", "diffuse": "0 0 0", "specular": "0 0 0"}))

        def make_container(name, c):
            cont = Container(
                name, inner_size=tuple(c["inner_size"]), wall_height=c["wall_height"],
                wall_thickness=c["wall_thickness"], rgba=tuple(c["rgba"]),
            )
            floor_top = self.table_top + np.array([c["xy"][0], c["xy"][1], 0.0])
            cont.get_obj().set("pos", array_to_string(cont.body_pos_for_floor_top(floor_top)))
            return cont, floor_top

        self.box, self.box_floor_top = make_container("box", scene["box"])
        self.tray, self.tray_floor_top = make_container("tray", scene["tray"])

        objects = [self.box, self.tray]
        if self._board is not None:
            mcfg = self.monitor_cfg
            self._board.write_png(self._command, self._board_png, flip_v=bool(mcfg.get("flip_v", False)))
            self.monitor = InstructionMonitor(
                "monitor", texture_png=self._board_png, screen_size=tuple(mcfg["screen_size"]),
                bezel=mcfg["bezel"], panel_depth=mcfg["panel_depth"], stand_height=mcfg["stand_height"],
                body_rgba=tuple(mcfg["body_rgba"]), emission=mcfg["emission"],
            )
            self.screen_center = self.table_top + np.array(
                [mcfg["xy"][0], mcfg["xy"][1], mcfg["screen_center_height"]], dtype=float)
            self.monitor.get_obj().set("pos", array_to_string(self.screen_center))
            objects.append(self.monitor)
        self._setup_cameras(arena)

        self.parts = [
            make_part(name, ptype, scale=pcfg["scale"], friction=tuple(pcfg["friction"]),
                      density=pcfg["density"], visual_mesh=bool(pcfg.get("visual_mesh", True)))
            for name, ptype in self._episode_parts
        ]

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=objects + list(self.parts),
        )
        self._make_placement_initializer()

    def _setup_cameras(self, arena):
        """Optional agentview preset (default: LIBERO pose untouched) + the monitor and tray cameras."""
        cam = self.cfg["camera"]
        preset = cam.get("agentview_preset", "libero_front") or "libero_front"
        if preset != "libero_front":
            p = cam["presets"][preset]
            pos = np.array(p["pos"], dtype=float)
            quat = np.array(p["quat"], dtype=float) if p.get("quat") is not None else look_at_quat(pos, p["target"])
            arena.set_camera(self.agentview_cam, pos=pos, quat=quat,
                             camera_attribs={"fovy": str(p.get("fovy", 45))})
        mv = cam.get("monitorview")
        if mv and self.screen_center is not None:
            cam_pos = self.screen_center + np.array([-float(mv["distance"]), 0.0, 0.0])
            arena.set_camera(mv["name"], pos=cam_pos, quat=look_at_quat(cam_pos, self.screen_center),
                             camera_attribs={"fovy": str(mv["fovy"])})
            self.monitor_cam = mv["name"]
        tv = cam.get("trayview")
        if tv:
            cam_pos = self.tray_floor_top + np.asarray(tv["pos_offset"], dtype=float)
            target = self.tray_floor_top + np.asarray(tv["target_offset"], dtype=float)
            arena.set_camera(tv["name"], pos=cam_pos, quat=look_at_quat(cam_pos, target),
                             camera_attribs={"fovy": str(tv["fovy"])})
            self.tray_cam = tv["name"]
        bv = cam.get("boxview")
        if bv:
            cam_pos = self.box_floor_top + np.asarray(bv["pos_offset"], dtype=float)
            target = self.box_floor_top + np.asarray(bv["target_offset"], dtype=float)
            arena.set_camera(bv["name"], pos=cam_pos, quat=look_at_quat(cam_pos, target),
                             camera_attribs={"fovy": str(bv["fovy"])})
            self.box_cam = bv["name"]
        tt = cam.get("traytop")
        if tt:
            cam_pos = self.tray_floor_top + np.asarray(tt["pos_offset"], dtype=float)
            target = self.tray_floor_top + np.asarray(tt["target_offset"], dtype=float)
            arena.set_camera(tt["name"], pos=cam_pos, quat=look_at_quat(cam_pos, target, up=tt.get("up", (0, 0, 1))),
                             camera_attribs={"fovy": str(tt["fovy"])})
            self.traytop_cam = tt["name"]

    # ------------------------------------------------------------------ monitor
    @property
    def monitor_texture_path(self) -> Optional[str]:
        return self._board_png if self._board is not None else None

    def render_monitor(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB uint8 image of the instruction monitor from the dedicated ``monitorview``
        camera (rendered on demand; NOT part of the policy observation)."""
        if self.monitor_cam is None:
            raise RuntimeError("instruction monitor is disabled (scene.monitor.enabled=false)")
        mv = self.cfg["camera"]["monitorview"]
        w, h = int(width or mv["width"]), int(height or mv["height"])
        return upright(self.sim.render(width=w, height=h, camera_name=self.monitor_cam))

    def render_trayview(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB uint8 image of the box, tray and gripper from the dedicated ``trayview``
        camera (VLM progress-judge input, rendered on demand; NOT part of the policy observation)."""
        if self.tray_cam is None:
            raise RuntimeError("tray camera is disabled (camera.trayview is not configured)")
        tv = self.cfg["camera"]["trayview"]
        w, h = int(width or tv["width"]), int(height or tv["height"])
        return upright(self.sim.render(width=w, height=h, camera_name=self.tray_cam))

    def render_traytop(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB image of the tray from straight above (``camera.traytop``; VLM phase judge)."""
        if self.traytop_cam is None:
            raise RuntimeError("tray-top camera is disabled (camera.traytop is not configured)")
        tt = self.cfg["camera"]["traytop"]
        w, h = int(width or tt["width"]), int(height or tt["height"])
        return upright(self.sim.render(width=w, height=h, camera_name=self.traytop_cam))

    def render_boxview(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """Upright RGB image of the box and the gripper from the side (``camera.boxview``; VLM phase judge)."""
        if self.box_cam is None:
            raise RuntimeError("box camera is disabled (camera.boxview is not configured)")
        bv = self.cfg["camera"]["boxview"]
        w, h = int(width or bv["width"]), int(height or bv["height"])
        return upright(self.sim.render(width=w, height=h, camera_name=self.box_cam))

    def render_wrist_hires(self, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        """The policy's wrist camera rendered on demand at the judge resolution (``camera.wrist_judge``)."""
        wj = self.cfg["camera"].get("wrist_judge") or {}
        w, h = int(width or wj.get("width", 2560)), int(height or wj.get("height", 1440))
        return upright(self.sim.render(width=w, height=h, camera_name=self.wrist_cam))

    def close(self):
        super().close()
        shutil.rmtree(self._tex_dir, ignore_errors=True)

    def _make_placement_initializer(self):
        """Placement region inside the box (spec §6.1/§6.3); sampling happens in _reset_internal."""
        ix, iy = self.box.inner_size / 2.0
        margin = float(self.cfg["scene"]["box"].get("placement_margin", 0.03))  # keep fingers off the walls
        c = self.box_floor_top
        self._place_low = np.array([c[0] - ix + margin, c[1] - iy + margin])
        self._place_high = np.array([c[0] + ix - margin, c[1] + iy - margin])

    @property
    def layout(self) -> str:
        return str(self.cfg["scene"]["box"].get("layout", "random"))

    def _type_column_placements(self):
        """``scene.box.layout: type_columns``: one column per part type (``command.part_types`` order, starting
        at the box wall away from the tray), each column running away from the robot, gaps equal within the
        column and between the columns and the walls, yaw 0.  The same placement every episode."""
        by_type = {pt: [p for p in self.parts if p.part_type == pt] for pt in self.cfg["command"]["part_types"]}
        types = [pt for pt in by_type if by_type[pt]]     # the constructor's placeholder scene has one part
        ix, iy = (float(v) for v in self.box.inner_size)
        c = self.box_floor_top
        widths = [2.0 * float(by_type[pt][0].half_size[1]) for pt in types]
        gap_y = (iy - sum(widths)) / (len(types) + 1)
        if gap_y < 0.005:
            raise RandomizationError(f"type columns do not fit across the box ({gap_y * 100:.1f} cm gaps)")
        out, y = {}, c[1] - iy / 2
        for pt, wy in zip(types, widths):
            y += gap_y
            parts = by_type[pt]
            wx = 2.0 * float(parts[0].half_size[0])
            gap_x = (ix - len(parts) * wx) / (len(parts) + 1)
            if gap_x < 0.005:
                raise RandomizationError(f"{len(parts)} x {pt} do not fit along the box ({gap_x * 100:.1f} cm gaps)")
            for k, p in enumerate(parts):
                x = c[0] - ix / 2 + gap_x + wx / 2 + k * (wx + gap_x)
                pos = np.array([x, y + wy / 2, c[2] + float(p.half_size[2]) + 0.003])
                out[p.name] = (pos, np.array([1.0, 0.0, 0.0, 0.0]))
            y += wy
        return out

    def _mixed_grid_cells(self) -> List[tuple]:
        """``scene.box.layout: mixed_grid`` cells as (x, y, part_type) relative to the box floor centre: ``lines``
        lines running away from the robot (constant y; default ``layout_per_type``) of ``cells`` cells (default one
        per part type), cell i of line j holding ``part_types[(i + shift * j) % n]``, so neighbours along a line,
        across lines and diagonally differ in type and the position does not tell the type.  Cell centres span
        ``layout_grid.x`` (away from the robot) and ``layout_grid.y``."""
        bc = self.cfg["scene"]["box"]
        grid = bc.get("layout_grid") or {}
        types = list(self.cfg["command"]["part_types"])
        xs = np.linspace(*grid.get("x", (-0.112, 0.112)), int(grid.get("cells") or len(types)))
        ys = np.linspace(*grid.get("y", (-0.082, 0.082)), int(grid.get("lines") or bc.get("layout_per_type", 4)))
        shift = int(grid.get("shift", 2))
        return [(x, y, types[(i + shift * j) % len(types)]) for j, y in enumerate(ys) for i, x in enumerate(xs)]

    def _fixed_layout_counts(self) -> Optional[Dict[str, int]]:
        """Parts per type of a fixed layout (None for ``layout: random``)."""
        types = list(self.cfg["command"]["part_types"])
        if self.layout == "type_columns":
            return {pt: int(self.cfg["scene"]["box"].get("layout_per_type", 5)) for pt in types}
        if self.layout == "mixed_grid":
            n = Counter(pt for _, _, pt in self._mixed_grid_cells())
            return {pt: n[pt] for pt in types if n[pt]}
        return None

    def _mixed_grid_placements(self):
        types = list(self.cfg["command"]["part_types"])
        free = {pt: [p for p in self.parts if p.part_type == pt] for pt in types}
        c = self.box_floor_top
        out = {}
        for x, y, pt in self._mixed_grid_cells():
            if free[pt]:          # the constructor's placeholder scene has one part
                p = free[pt].pop(0)
                out[p.name] = (np.array([c[0] + x, c[1] + y, c[2] + float(p.half_size[2]) + 0.003]),
                               np.array([1.0, 0.0, 0.0, 0.0]))
        left = [p.name for v in free.values() for p in v]
        if left:
            raise RandomizationError(f"mixed_grid has no cell for {left}")
        return out

    def _sample_part_placements(self):
        rnd = self.cfg["randomization"]
        if self._planned is not None:
            c = self.box_floor_top
            out = {}
            for p in self.parts:
                xy, yaw = self._planned[p.name]
                out[p.name] = (np.array([c[0] + xy[0], c[1] + xy[1], c[2] + float(p.half_size[2]) + 0.003]),
                               np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]))
            return out
        if self.layout == "type_columns":
            return self._type_column_placements()
        if self.layout == "mixed_grid":
            return self._mixed_grid_placements()
        if not rnd["part_placement"]:
            # deterministic grid (debug / randomization-off mode)
            out, n = {}, len(self.parts)
            xs = np.linspace(self._place_low[0] + 0.03, self._place_high[0] - 0.03, max(n, 1))
            for p, x in zip(self.parts, xs):
                pos = np.array([x, self.box_floor_top[1], self.box_floor_top[2] + float(p.half_size[2]) + 0.003])
                out[p.name] = (pos, np.array([1.0, 0.0, 0.0, 0.0]))
            return out
        placements = sample_placements(
            self.parts, self._place_low, self._place_high, self.box_floor_top[2],
            rng=self._placement_rng, random_yaw=rnd["part_yaw"],
            footprint=str(self.cfg["scene"]["box"].get("footprint", "aabb")),
        )
        if placements is None and str(self.cfg["scene"]["box"].get("footprint", "aabb")) == "circle":
            # big parts in a small box: random spots rarely fit 5-6 of them; scatter them over the layout_grid
            # lines x cells instead (random cells, jitter and yaw)
            grid = self.cfg["scene"]["box"].get("layout_grid") or {}
            lines, cells = int(grid.get("lines") or 2), int(grid.get("cells") or 3)
            half = self.box_inner_half() - float(self.cfg["scene"]["box"].get("placement_margin", 0.03))
            pl = sample_grid([(p.name, float(max(p.half_size[:2]))) for p in self.parts], half, lines, cells,
                             self._placement_rng)
            if pl is not None and len(pl) == len(self.parts):
                c = self.box_floor_top
                placements = {p.name: (np.array([c[0] + pl[p.name][0][0], c[1] + pl[p.name][0][1],
                                                 c[2] + float(p.half_size[2]) + 0.003]),
                                       np.array([np.cos(pl[p.name][1] / 2), 0.0, 0.0, np.sin(pl[p.name][1] / 2)]))
                              for p in self.parts}
        if placements is None:
            raise RandomizationError("Cannot place all objects ):")
        return placements

    def _setup_references(self):
        super()._setup_references()
        self.part_body_id = {p.name: self.sim.model.body_name2id(p.root_body) for p in self.parts}
        self.part_by_name = {p.name: p for p in self.parts}

    def _setup_observables(self):
        # robot + camera observables only; object state is exposed via get_object_poses()
        return super()._setup_observables()

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            placements = self._sample_part_placements()
            for p in self.parts:
                pos, quat = placements[p.name]
                self.sim.data.set_joint_qpos(p.joints[0], np.concatenate([pos, quat]))

    # ------------------------------------------------------------------ episode API
    @property
    def command(self) -> Optional[Command]:
        return self._command

    @property
    def subtask(self) -> Optional[dict]:
        return self._subtask

    @property
    def instruction_text(self) -> str:
        if self._subtask is not None:
            return self._subtask["instruction"]
        return self._command.instruction_text if self._command else ""

    def neutral_action(self, gripper: float = OPEN) -> np.ndarray:
        a = np.zeros(7, dtype=np.float32)
        a[6] = gripper
        return a

    def reset(self, seed: Optional[int] = None, command: Optional[Command] = None):
        """Reset scene, sample a command (unless given), fill the box, settle."""
        # the part catalog is process-wide: another env built in this process (e.g. comp after sim) may have switched it
        use_catalog(str(self.cfg["parts"].get("catalog", "sim")))
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._last_seed = int(seed)
        else:
            self._last_seed = None
        derived = int(self._rng.integers(0, 2 ** 31 - 1))
        np.random.seed(derived)          # robosuite internals use the global RNG
        random.seed(derived)
        # independent per-axis streams derived from the episode seed (spec §6.2)
        self._placement_rng = np.random.default_rng(derived + 1)
        self._highlight_rng = np.random.default_rng(derived + 17)    # sub-task highlight colours
        self._scene_rng = np.random.default_rng(derived + 23)        # scene kind + dense / grid plans
        self._visual_rng = np.random.default_rng(derived + 29)       # lighting and materials
        self._jitter_rng = np.random.default_rng(derived + 31)       # robot start / home pose

        ccfg = self.cfg["command"]
        fixed = self._fixed_layout_counts()      # parts per type of a fixed layout, None for random
        if command is None:
            # resample until the command has at least command.min_total parts (and, in a fixed layout, asks for no
            # more parts of a type than the box holds)
            while True:
                command = sample_command(
                    self._rng, part_types=ccfg["part_types"], n_types_range=tuple(ccfg["n_types_range"]),
                    quantity_range=tuple(ccfg["quantity_range"]), max_total=ccfg["max_total"], seed=self._last_seed,
                )
                if command.total_quantity >= int(ccfg.get("min_total", 1)) and not (
                        fixed and any(q > fixed.get(pt, 0) for pt, q in command.as_counts().items())):
                    break
        validate_command(command)
        self._command = command
        if fixed:
            over = {pt: q for pt, q in command.as_counts().items() if q > fixed.get(pt, 0)}
            if over:
                raise ValueError(f"command asks for more parts than the fixed layout holds {fixed}: {over}")
        self._distractors = [] if fixed else self._sample_distractors(command)
        self._planned = None
        mode = "fixed" if fixed else self._sample_scene_mode()
        self.scene_info = dict(mode=mode)
        if mode in ("dense", "grid"):
            for k in range(10):
                try:
                    self._episode_parts, self._planned = self._plan_scene(command, mode)
                    break
                except RandomizationError:
                    if k < 9:
                        continue
                    if mode != "dense":
                        raise
                    # a random scatter rarely fits 3-4 big parts in a small box (comp: 100 mm parts, 2 x 3 box):
                    # use a grid scene instead of failing the episode
                    self._episode_parts, self._planned = self._plan_scene(command, "grid")
                    self.scene_info.update(mode="grid", fallback="dense")
            self._distractors = []

        while True:
            if fixed:
                self._episode_parts = [(f"{pt}_{k}", pt) for pt, n in fixed.items() for k in range(n)]
            elif self._planned is None:
                self._episode_parts = self._build_episode_parts(command, self._distractors)
            try:
                np.random.seed(derived)
                self._placement_rng = np.random.default_rng(derived + 1)
                obs = super().reset()
                break
            except RandomizationError:
                if not self._distractors:
                    raise RandomizationError(
                        f"cannot place {len(self._episode_parts)} parts for command "
                        f"{command.as_counts()} in the box; enlarge scene.box or lower command.max_total"
                    )
                self._distractors.pop()   # spec §6.3: reduce part count and retry

        self._subtask = None
        self.scene_info["n_parts"] = len(self.parts)
        if self.cfg["randomization"].get("lighting"):
            self._randomize_lighting()
        if self.cfg["randomization"].get("robot_init_jitter"):
            # the episode starts from a jittered home pose (written into the state: this is the initial condition)
            robot = self.robots[0]
            self.sim.data.qpos[robot._ref_joint_pos_indexes] = self._home_qpos()
            self.sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
            self.sim.forward()
            robot.controller.update(force=True)
            robot.controller.reset_goal()
        obs = self._settle(self.cfg["sim"]["settle_steps"])
        self._home_eef_pos = self.eef_pos()      # gripper position at the home joint angles
        return obs

    # ------------------------------------------------------------------ training-data variety
    def _sample_scene_mode(self) -> str:
        """``randomization.scene_mix`` {sparse | dense | grid: weight}; unset -> sparse (the original scenes)."""
        mix = self.cfg["randomization"].get("scene_mix")
        if not mix:
            return "sparse"
        modes = list(mix)
        w = np.array([float(mix[k]) for k in modes])
        return str(modes[int(self._scene_rng.choice(len(modes), p=w / w.sum()))])

    def _plan_scene(self, command: Command, mode: str):
        """Dense / grid scene for the training data (``randomization.dense`` / ``.grid``): the command's parts, a
        look-alike part (``randomization.lookalikes``) next to each of them with ``similar_prob``, the rest of the
        extra parts of any type (also the command's types, so the box can hold more of a kind than asked for).
        Command parts are placed first; extra parts that find no room are dropped.  Returns (episode parts,
        {name: (xy relative to the box floor centre, yaw)})."""
        rc = self.cfg["randomization"]
        d = rc[mode]
        rng = self._scene_rng
        types = list(self.cfg["command"]["part_types"])
        lookalikes = rc.get("lookalikes") or {}
        scale = float(self.cfg["parts"]["scale"])
        counts: Dict[str, int] = {}
        names: List[tuple] = []

        def add(pt):
            k = counts.get(pt, 0)
            counts[pt] = k + 1
            names.append((f"{pt}_{k}", pt))
            return names[-1][0]

        cmd_names = [add(pt) for pt in command.subtasks()]
        if mode == "grid":
            lines = int(rng.choice(d["lines"]))
            cells = int(rng.choice(d["cells"]))
            n_extra = max(0, int(round(rng.uniform(*d["fill"]) * lines * cells)) - len(cmd_names))
        else:
            n_extra = int(rng.integers(d["extra_parts"][0], d["extra_parts"][1] + 1))
        anchors = {}
        for name, (_, pt) in zip(cmd_names, names[:len(cmd_names)]):
            if len(names) - len(cmd_names) < n_extra and lookalikes.get(pt) and rng.random() < float(d["similar_prob"]):
                anchors[add(str(rng.choice(lookalikes[pt])))] = name
        while len(names) - len(cmd_names) < n_extra:
            add(str(rng.choice(types)))
        margin = float(rng.uniform(*d["margin"]))
        half = self.box_inner_half() - margin
        parts = [(n, part_radius(pt, scale)) for n, pt in names]
        if mode == "grid":
            pl = sample_grid(parts, half, lines, cells, rng, anchors=anchors)
            self.scene_info.update(lines=lines, cells=cells)
        else:
            gap = float(rng.uniform(*d["gap"]))
            pl = sample_scatter(parts, half, rng, gap=gap, anchors=anchors)
            self.scene_info.update(gap=round(gap, 4))
        missing = [n for n in cmd_names if n not in pl]
        if missing:
            raise RandomizationError(f"{mode} scene has no room for the command parts {missing}")
        self.scene_info.update(margin=round(margin, 4), lookalikes=sum(n in pl for n in anchors))
        return [(n, pt) for n, pt in names if n in pl], pl

    def box_inner_half(self) -> np.ndarray:
        return np.asarray(self.cfg["scene"]["box"]["inner_size"], dtype=float) / 2.0

    def _randomize_lighting(self):
        """Per-episode lighting and surface reflection (``randomization.lighting_ranges``): direction, strength
        and shadow of the main (directional) light, position / strength / shadow of the extra spot light, one
        colour temperature for both, headlight (ambient fill) strength, and the specular highlight of the parts'
        metal and of the table top (whose reflectance also varies)."""
        lr = self.cfg["randomization"].get("lighting_ranges") or {}
        rng = self._visual_rng
        m = self.sim.model._model
        u = lambda key, default: float(rng.uniform(*lr.get(key, default)))
        t = float(rng.uniform(-1.0, 1.0))               # colour temperature: -1 warm .. 0 neutral .. +1 cool
        warm, cool = np.array([1.0, 0.82, 0.62]), np.array([0.78, 0.88, 1.0])
        tint = 1.0 + (t if t > 0 else -t) * ((cool if t > 0 else warm) - 1.0)
        info = dict(color_temp=round(t, 3))

        az, el = rng.uniform(0.0, 2 * np.pi), np.radians(u("main_elevation_deg", (40.0, 85.0)))
        d = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        m.light_dir[0] = d
        m.light_pos[0] = self.table_top - 2.0 * d
        main = u("main_diffuse", (0.3, 0.85))
        m.light_diffuse[0] = main * tint
        m.light_specular[0] = u("specular", (0.1, 0.5))
        m.light_castshadow[0] = bool(rng.random() < float(lr.get("main_shadow_prob", 0.5)))
        # the directional shadow map covers +-shadowclip * model extent; the extent is ~10 m (floor plane), so the
        # default 1.0 gives blocky shadow edges, 0.12 covers the table and the arm
        m.vis.map.shadowclip = float(lr.get("shadowclip", 0.12))
        info.update(main_az_deg=round(float(np.degrees(az)), 1), main_el_deg=round(float(np.degrees(el)), 1),
                    main_diffuse=round(main, 3), main_shadow=bool(m.light_castshadow[0]))

        li = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, RAND_LIGHT)
        if li >= 0:
            lo, hi = np.array(lr.get("spot_offset_low", (-0.6, -0.7, 0.6))), np.array(lr.get("spot_offset_high", (0.6, 0.7, 1.2)))
            pos = self.table_top + rng.uniform(lo, hi)
            aim = self.table_top + np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.25, 0.25), 0.0])
            m.light_pos[li] = pos
            m.light_dir[li] = (aim - pos) / np.linalg.norm(aim - pos)
            spot = u("spot_diffuse", (0.0, 0.35))
            m.light_diffuse[li] = spot * tint
            m.light_specular[li] = 0.5 * spot
            m.light_castshadow[li] = bool(rng.random() < float(lr.get("spot_shadow_prob", 0.3)))
            info.update(spot_pos=[round(float(v), 3) for v in pos], spot_diffuse=round(spot, 3),
                        spot_shadow=bool(m.light_castshadow[li]))

        amb, head = u("ambient", (0.03, 0.2)), u("head_diffuse", (0.15, 0.45))
        m.vis.headlight.ambient[:] = amb * (0.5 + 0.5 * tint)
        m.vis.headlight.diffuse[:] = head * (0.5 + 0.5 * tint)
        m.vis.headlight.specular[:] = u("head_specular", (0.1, 0.5))
        info.update(ambient=round(amb, 3), head_diffuse=round(head, 3))

        for mat, keys in (("taska_metal", ("metal_specular", "metal_shininess", None)),
                          ("table_ceramic", ("table_specular", "table_shininess", "table_reflectance"))):
            mi = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat)
            if mi < 0:
                continue
            defaults = {"metal_specular": (0.3, 1.0), "metal_shininess": (0.2, 0.9), "table_specular": (0.0, 0.5),
                        "table_shininess": (0.0, 0.6), "table_reflectance": (0.0, 0.15)}
            m.mat_specular[mi] = u(keys[0], defaults[keys[0]])
            m.mat_shininess[mi] = u(keys[1], defaults[keys[1]])
            info[keys[0]], info[keys[1]] = round(float(m.mat_specular[mi]), 3), round(float(m.mat_shininess[mi]), 3)
            if keys[2]:
                m.mat_reflectance[mi] = u(keys[2], defaults[keys[2]])
                info[keys[2]] = round(float(m.mat_reflectance[mi]), 3)
        self.sim.forward()
        self.scene_info["lighting"] = info

    def _home_qpos(self) -> np.ndarray:
        """Home joint angles; with ``randomization.robot_init_jitter`` a random pose near home (every episode start
        and every return home): per-joint uniform noise (``robot_jitter.joint_rad``), redrawn until the gripper
        lies ``robot_jitter.eef_m`` away from its home position with the hand at most ``max_tilt_deg`` off
        vertical (the scripted grasps only turn the hand about the vertical)."""
        robot = self.robots[0]
        q0 = np.asarray(robot.init_qpos, dtype=float)
        rc = self.cfg["randomization"]
        if not rc.get("robot_init_jitter"):
            return q0
        j = rc.get("robot_jitter") or {}
        mag = np.asarray(j.get("joint_rad", (0.08, 0.08, 0.08, 0.08, 0.03, 0.03, 0.3)), dtype=float)
        lo, hi = j.get("eef_m", (0.0, 0.05))
        max_tilt = np.radians(float(j.get("max_tilt_deg", 3.0)))
        q_idx = robot._ref_joint_pos_indexes
        saved_q, saved_v = self.sim.data.qpos.copy(), self.sim.data.qvel.copy()

        def fk(q):
            self.sim.data.qpos[q_idx] = q
            self.sim.forward()
            sid = robot.eef_site_id
            return (np.array(self.sim.data.site_xpos[sid]),
                    np.array(self.sim.data.site_xmat[sid]).reshape(3, 3)[:, 2])

        p0, z0 = fk(q0)
        best = q0
        for _ in range(500):
            q = q0 + self._jitter_rng.uniform(-1.0, 1.0, len(q0)) * mag
            p, z = fk(q)
            if lo <= np.linalg.norm(p - p0) <= hi and np.arccos(np.clip(np.dot(z, z0), -1.0, 1.0)) <= max_tilt:
                best = q
                break
        self.sim.data.qpos[:] = saved_q
        self.sim.data.qvel[:] = saved_v
        self.sim.forward()
        return best

    def _sample_distractors(self, command: Command) -> List[str]:
        ccfg = self.cfg["command"]
        lo, hi = ccfg["distractors_range"]
        n = int(self._rng.integers(lo, hi + 1)) if hi > 0 else 0
        others = [pt for pt in ccfg["part_types"] if pt not in command.as_counts()]
        if not others or n == 0:
            return []
        return [str(x) for x in self._rng.choice(others, size=n, replace=True)]

    @staticmethod
    def _build_episode_parts(command: Command, distractors: Sequence[str]) -> List[tuple]:
        counts: Dict[str, int] = {}
        out = []
        for pt in command.subtasks() + list(distractors):
            k = counts.get(pt, 0)
            out.append((f"{pt}_{k}", pt))
            counts[pt] = k + 1
        return out

    def _settle(self, n: int):
        obs = None
        for _ in range(max(n, 1)):
            obs, _, _, _ = super().step(self.neutral_action(OPEN))
        self.timestep = 0
        return obs

    def step(self, action):
        obs, reward, done, info = super().step(np.asarray(action, dtype=np.float64))
        if self._subtask is not None:
            self._subtask["step"] += 1
        return obs, reward, done, info

    # ------------------------------------------------------------------ sub-task API
    def begin_subtask(self, part_type: str) -> str:
        if part_type not in PART_CATALOG:
            raise KeyError(part_type)
        hcfg = self.cfg.get("highlight") or {}
        color = None
        if hcfg.get("enabled"):
            names = sorted(hcfg.get("colors") or {"red": 0})
            color = names[int(self._highlight_rng.integers(len(names)))]
        self._subtask = dict(
            part_type=part_type,
            instruction=highlight_instruction(color) if color else subtask_instruction(part_type),
            highlight_color=color,
            phase=None,
            step=0,
            tray_counts_start=self.tray_counts(),
        )
        if color and hcfg.get("target", "all") == "one":
            # the one part to paint and pick (privileged: the oracle segmenter paints it, the oracle grasps it)
            self._subtask["target_part"] = self.choose_target_part(part_type)
        return self._subtask["instruction"]

    def choose_target_part(self, part_type: str, exclude: Sequence[str] = ()) -> Optional[str]:
        """The box part of ``part_type`` with the most room to every other part (the oracle's choice,
        ScriptedPickPlace._pick_target); parts in ``exclude`` only if nothing else is left."""
        cands = [n for n in self.parts_of_type(part_type) if self.in_box(n) and not self.in_tray(n)]
        cands = [n for n in cands if n not in exclude] or cands
        if not cands:
            return None
        others = [self.part_pos(p.name)[:2] for p in self.parts if p.name not in cands]
        if not others:
            return cands[0]
        return max(cands, key=lambda n: min(np.linalg.norm(self.part_pos(n)[:2] - o) for o in others))

    def begin_phase(self, phase: str) -> str:
        """Phased sub-task: switch the current sub-task to ``phase`` (grasp | lift | place).  The VLA gets
        the phase instruction (same highlight colour for all three phases of one part), the step counter
        restarts and ``sim.horizon_phase[phase]`` becomes the truncation horizon.  The tray counts of
        ``begin_subtask`` stay the reference of ``check_item``."""
        if self._subtask is None:
            raise RuntimeError("begin_phase() needs begin_subtask() first")
        if phase not in PHASES:
            raise KeyError(phase)
        st = self._subtask
        st["phase"] = phase
        st["instruction"] = phase_instruction(phase, st["part_type"], st["highlight_color"])
        st["step"] = 0
        st["horizon"] = int((self.cfg["sim"].get("horizon_phase") or {}).get(phase, self.cfg["sim"]["horizon_subtask"]))
        return st["instruction"]

    def end_subtask(self, go_home: bool = True):
        if go_home:
            self.go_home()
        self._subtask = None

    def go_home(self, open_steps: int = 5, settle_steps: int = 5, mode: Optional[str] = None,
                on_step: Optional[Callable[[], None]] = None) -> int:
        """Home return between sub-tasks (spec §3.4); objects are never touched directly.

        mode (default ``sim.home_mode``):
          teleport - open the gripper, write the MountedPanda home joint angles into the state, settle.
          joint    - open the gripper, lift straight up with the OSC controller, then drive the joints
                     to the home angles along a minimum-jerk trajectory (joint PD + gravity/Coriolis
                     compensation, like a real arm's "move to home" command), settle.  Held parts drop
                     where they are and the arm may push parts on its way, as on a real robot.
        ``on_step`` is called after every control step (e.g. to record video frames).
        Returns the number of control steps the return took.
        """
        mode = mode or self.cfg["sim"].get("home_mode", "teleport")
        robot = self.robots[0]
        n = 0

        def ctrl_step(action):
            nonlocal n
            super(TaskAEnv, self).step(action)
            n += 1
            if on_step is not None:
                on_step()

        for _ in range(open_steps):
            ctrl_step(self.neutral_action(OPEN))
        q_home = self._home_qpos()
        if mode == "teleport":
            self.sim.data.qpos[robot._ref_joint_pos_indexes] = q_home
            self.sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
            if robot.gripper is not None:
                self.sim.data.qpos[robot._ref_gripper_joint_pos_indexes] = robot.gripper.init_qpos
                self.sim.data.qvel[robot._ref_gripper_joint_vel_indexes] = 0.0
            self.sim.forward()
        elif mode == "joint":
            hcfg = self.cfg["sim"].get("home_joint") or {}
            lift_z = self._home_eef_pos[2] - 0.02
            for _ in range(int(hcfg.get("lift_max_steps", 30))):
                dz = lift_z - self.eef_pos()[2]
                if dz <= 0.005:
                    break
                a = self.neutral_action(OPEN)
                a[2] = np.clip(dz / 0.05, 0.0, 1.0)      # OSC_POSE: action 1.0 = 5 cm per step
                ctrl_step(a)
            n += self._joint_move(q_home, peak_vel=float(hcfg.get("peak_joint_vel", 1.0)),
                                  min_time=float(hcfg.get("min_time_s", 1.0)), hold_s=float(hcfg.get("hold_s", 0.3)),
                                  on_step=on_step)
        else:
            raise ValueError(f"unknown home mode {mode!r}")
        robot.controller.update(force=True)   # refresh cached EE pose before resetting the goal
        robot.controller.reset_goal()
        for _ in range(settle_steps):
            ctrl_step(self.neutral_action(OPEN))
        self._update_observables(force=True)
        return n

    def _joint_move(self, q_goal, peak_vel: float = 1.0, min_time: float = 1.0, hold_s: float = 0.3,
                    kp: float = 150.0, on_step: Optional[Callable[[], None]] = None) -> int:
        """Drive the arm joints to ``q_goal`` along a minimum-jerk trajectory whose fastest joint peaks
        at ``peak_vel`` rad/s, then hold for ``hold_s``.  Torque = M (kp e + kd e_dot) + bias (the
        robosuite joint-position controller law), clipped to the actuator limits; the gripper is
        kept open.  Bypasses the OSC controller; returns the number of control steps taken."""
        robot = self.robots[0]
        c = robot.controller
        q_idx, v_idx = robot._ref_joint_pos_indexes, robot._ref_joint_vel_indexes
        q0 = np.array(self.sim.data.qpos[q_idx])
        dq = np.asarray(q_goal, dtype=float) - q0
        T_move = max(min_time, 1.875 * float(np.abs(dq).max()) / peak_vel)   # min-jerk peak = 1.875 x mean
        n_sub = int(round(self.control_timestep / self.model_timestep))
        n_ctrl = int(np.ceil((T_move + hold_s) / self.control_timestep))
        kd = 2.0 * np.sqrt(kp)
        low, high = robot.torque_limits
        t = 0.0
        for _ in range(n_ctrl):
            for _ in range(n_sub):
                t += self.model_timestep
                s = min(t / T_move, 1.0)
                q_ref = q0 + dq * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
                qd_ref = dq * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T_move
                self.sim.forward()
                c.update(force=True)
                tau = c.mass_matrix @ (kp * (q_ref - c.joint_pos) + kd * (qd_ref - c.joint_vel)) \
                    + c.torque_compensation
                self.sim.data.ctrl[robot._ref_joint_actuator_indexes] = np.clip(tau, low, high)
                robot.grip_action(gripper=robot.gripper, gripper_action=np.array([OPEN]))
                self.sim.step()
                self._update_observables()
            self.timestep += 1
            self.cur_time += self.control_timestep
            if on_step is not None:
                on_step()
        return n_ctrl

    # ------------------------------------------------------------------ privileged state
    def part_pos(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.part_body_id[name]])

    def part_quat_xyzw(self, name: str) -> np.ndarray:
        return T.convert_quat(np.array(self.sim.data.body_xquat[self.part_body_id[name]]), to="xyzw")

    def part_xmat(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.body_xmat[self.part_body_id[name]]).reshape(3, 3)

    def part_linvel(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.get_body_xvelp(self.part_by_name[name].root_body))

    def part_grasp_point(self, name: str) -> np.ndarray:
        p = self.part_by_name[name]
        return self.part_pos(name) + self.part_xmat(name) @ p.grasp_offset_local

    def part_axis_yaw(self, name: str) -> float:
        """World yaw of the part's local x axis (grasp-across direction reference)."""
        ax = self.part_xmat(name)[:, 0]
        return float(np.arctan2(ax[1], ax[0]))

    def get_object_poses(self) -> Dict[str, dict]:
        return {
            p.name: dict(part_type=p.part_type, pos=self.part_pos(p.name), quat_xyzw=self.part_quat_xyzw(p.name))
            for p in self.parts
        }

    def eef_pos(self) -> np.ndarray:
        return np.array(self._eef_xpos)

    def eef_xmat(self) -> np.ndarray:
        return np.array(self._eef_xmat)

    def gripper_closing_axis_yaw(self) -> float:
        """World planar angle of the finger sliding axis.

        Measured on the PandaGripper: finger1 -> finger2 direction equals the grip_site
        x axis (not y).  At the home pose this is world +y.
        """
        ax = self.eef_xmat()[:, 0]
        return float(np.arctan2(ax[1], ax[0]))

    def gripper_width(self) -> float:
        q = self.sim.data.qpos[self.robots[0]._ref_gripper_joint_pos_indexes]
        return float(q[0] - q[1])

    def gripper_speed(self) -> float:
        """|d(finger gap)/dt| [m/s]; about 0.08 while closing freely, ~0 once clamped or fully open/closed."""
        v = self.sim.data.qvel[self.robots[0]._ref_gripper_joint_vel_indexes]
        return float(abs(v[0] - v[1]))

    # ------------------------------------------------------------------ region tests
    def _in_region(self, pos, floor_top, cont: Container, z_lo=0.01, z_hi=0.10) -> bool:
        ix, iy = cont.inner_size / 2.0
        return bool(
            abs(pos[0] - floor_top[0]) <= ix and abs(pos[1] - floor_top[1]) <= iy
            and (floor_top[2] - z_lo) <= pos[2] <= (floor_top[2] + z_hi)
        )

    def in_tray(self, name: str) -> bool:
        return self._in_region(self.part_pos(name), self.tray_floor_top, self.tray)

    def in_box(self, name: str) -> bool:
        return self._in_region(self.part_pos(name), self.box_floor_top, self.box)

    def parts_of_type(self, part_type: str) -> List[str]:
        return [p.name for p in self.parts if p.part_type == part_type]

    def tray_counts(self) -> Dict[str, int]:
        counts = {pt: 0 for pt in PART_CATALOG}
        for p in self.parts:
            if self.in_tray(p.name):
                counts[p.part_type] += 1
        return counts

    def is_grasped(self, name: str) -> bool:
        return bool(self._check_grasp(gripper=self.robots[0].gripper,
                                      object_geoms=self.part_by_name[name].contact_geoms))

    def is_held(self, name: str) -> bool:
        """Grasped, or touching any gripper geom.  ``is_grasped`` needs both finger *pads* in
        contact, which misses rings held by the finger bodies (gear_ring hovering over the tray)."""
        return self.is_grasped(name) or bool(self.check_contact(self.robots[0].gripper, self.part_by_name[name]))

    def held_parts(self) -> List[str]:
        """Parts the closed gripper holds: touching the gripper while the fingers are clearly narrower
        than fully open (an open finger brushing a part during the descent does not count)."""
        if self.gripper_width() > self.GRIP_OPEN_WIDTH - 0.01:
            return []
        return [p.name for p in self.parts if self.is_held(p.name)]

    def is_settled(self, name: str, vel_thresh: float = 0.03) -> bool:
        return float(np.linalg.norm(self.part_linvel(name))) < vel_thresh

    def parts_outside_containers(self) -> List[str]:
        """Settled, not-held parts lying outside both the box and the tray (dropped on the table/floor)."""
        return [p.name for p in self.parts
                if not self.in_box(p.name) and not self.in_tray(p.name)
                and not self.is_held(p.name) and self.is_settled(p.name)]

    # ------------------------------------------------------------------ success checks (§10)
    def check_grasp(self, name: str) -> bool:
        """Gripper closed on the part and the part is lifted off its support."""
        return self.is_grasped(name) and self.gripper_width() < 0.075

    def check_placement(self, name: str, vel_thresh: float = 0.03) -> bool:
        return self.in_tray(name) and not self.is_held(name) and self.is_settled(name, vel_thresh)

    def check_item(self, part_type: Optional[str] = None) -> bool:
        """Exactly one more settled part of ``part_type`` in the tray than at subtask start,
        and no other type count changed."""
        if self._subtask is None:
            return False
        part_type = part_type or self._subtask["part_type"]
        start = self._subtask["tray_counts_start"]
        placed_now = {pt: 0 for pt in PART_CATALOG}
        for p in self.parts:
            if self.check_placement(p.name):
                placed_now[p.part_type] += 1
        for pt in PART_CATALOG:
            expected = start[pt] + (1 if pt == part_type else 0)
            if placed_now[pt] != expected:
                return False
        return True

    def check_overall(self, command: Optional[Command] = None) -> dict:
        command = command or self._command
        strict = self.cfg["command"]["strict_counts"]
        placed = {pt: 0 for pt in PART_CATALOG}
        for p in self.parts:
            if self.check_placement(p.name):
                placed[p.part_type] += 1
        per_item, ok_all, reasons = [], True, []
        required = command.as_counts()
        for pt, q in required.items():
            ok = placed[pt] == q if strict else placed[pt] >= q
            per_item.append(dict(part_type=pt, required=q, placed=placed[pt], ok=ok))
            if not ok:
                ok_all = False
                reasons.append(f"{pt}: required {q}, placed {placed[pt]}")
        if strict:
            for pt, n in placed.items():
                if pt not in required and n > 0:
                    ok_all = False
                    reasons.append(f"{pt}: {n} unrequested part(s) in tray")
        return dict(success=ok_all, per_item=per_item, placed=placed,
                    reason="ok" if ok_all else "; ".join(reasons))

    def get_success_status(self) -> dict:
        return self.check_overall()

    # ------------------------------------------------------------------ misc
    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return bool(self.check_overall()["success"]) if self._command else False
