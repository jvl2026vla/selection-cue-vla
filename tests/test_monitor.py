"""Instruction monitor: camera helper, per-reset texture, monitorview render, agentview untouched."""
from pathlib import Path

import numpy as np

from taska.assets.monitor import SCREEN_QUAT_WXYZ
from taska.envs.gym_wrapper import IMAGE_KEYS, TaskAGymEnv
from taska.tasks.command_sampler import Command, CommandItem
from taska.utils.camera import look_at_quat

CMD_A = Command(items=[CommandItem("flange_nut", 2), CommandItem("gear_ring", 1)], instruction_text="a")
CMD_B = Command(items=[CommandItem("hex_nut", 3)], instruction_text="b")


def test_look_at_reproduces_libero_agentview():
    q = look_at_quat([0.5, 0.0, 1.35], [-0.05, 0.0, 0.80])
    assert np.allclose(q, [0.653, 0.271, 0.271, 0.653], atol=1e-3)


def test_screen_quat_faces_minus_x():
    assert np.allclose(np.abs(SCREEN_QUAT_WXYZ), 0.5, atol=1e-6)
    # local +z must map to world -x
    import robosuite.utils.transform_utils as T
    R = T.quat2mat(T.convert_quat(SCREEN_QUAT_WXYZ, to="xyzw"))
    assert np.allclose(R @ np.array([0, 0, 1.0]), [-1, 0, 0], atol=1e-6)
    assert np.allclose(R @ np.array([0, 1.0, 0]), [0, 0, 1], atol=1e-6)


def test_board_texture_changes_with_command(env):
    env.reset(seed=20, options={"command": CMD_A})
    png_a = Path(env.env.monitor_texture_path).read_bytes()
    img_a = env.render_monitor()
    env.reset(seed=20, options={"command": CMD_B})
    png_b = Path(env.env.monitor_texture_path).read_bytes()
    img_b = env.render_monitor()
    assert png_a != png_b
    assert np.abs(img_a.astype(int) - img_b.astype(int)).mean() > 1.0


def test_monitorview_render(env):
    env.reset(seed=21, options={"command": CMD_A})
    img = env.render_monitor()
    cam = env.env.cfg["camera"]["monitorview"]
    assert img.shape == (cam["height"], cam["width"], 3) and img.dtype == np.uint8
    assert img.std() > 20
    bright = (img.min(axis=-1) > 140).mean()            # white table area of the board
    assert bright > 0.35, bright
    teal = (img[..., 1].astype(int) - img[..., 0].astype(int)) > 60   # accent strip (0,150,136) + green glyphs
    assert teal.sum() > 1000, teal.sum()
    # explicit size override works too (offscreen buffer grows lazily)
    small = env.render_monitor(width=320, height=200)
    assert small.shape == (200, 320, 3)


def test_monitor_not_visible_in_default_agentview(env):
    obs_on, _ = env.reset(seed=22, options={"command": CMD_A})
    e_off = TaskAGymEnv({"scene": {"monitor": {"enabled": False}}})
    try:
        obs_off, _ = e_off.reset(seed=22, options={"command": CMD_A})
    finally:
        e_off.close()
    for k in IMAGE_KEYS.values():
        assert np.array_equal(obs_on[k], obs_off[k]), k
