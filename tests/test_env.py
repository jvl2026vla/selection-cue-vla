"""Acceptance tests from spec §13 (1-8) plus go_home / subtask checks.

Run:  MUJOCO_GL=egl pytest -q tests
"""
import numpy as np

from taska.assets.parts import PART_CATALOG
from taska.envs.gym_wrapper import IMAGE_KEYS, TaskAGymEnv
from taska.tasks.command_sampler import Command, CommandItem, sample_command


def _poses(info):
    return {k: np.array(v["pos"]) for k, v in info["_priv_object_poses"].items()}


def test_1_reproducibility(env):
    _, i1 = env.reset(seed=123)
    _, i2 = env.reset(seed=123)
    assert i1["command"] == i2["command"]
    p1, p2 = _poses(i1), _poses(i2)
    assert p1.keys() == p2.keys()
    for k in p1:
        assert np.allclose(p1[k], p2[k], atol=1e-6)


def test_2_observation_schema(env):
    obs, _ = env.reset(seed=1)
    H, W = env.env.cfg["camera"]["height"], env.env.cfg["camera"]["width"]
    expected = {
        IMAGE_KEYS["agentview"]: ((H, W, 3), np.uint8),
        IMAGE_KEYS["wrist"]: ((H, W, 3), np.uint8),
        "observation.state": ((8,), np.float32),
        "joint_positions": ((7,), np.float32),
        "joint_velocities": ((7,), np.float32),
        "ee_pose": ((7,), np.float32),
        "gripper_state": ((1,), np.float32),
    }
    assert set(obs.keys()) == set(expected) | {"instruction_text"}
    for k, (shape, dtype) in expected.items():
        assert obs[k].shape == shape, k
        assert obs[k].dtype == dtype, k
    assert isinstance(obs["instruction_text"], str) and obs["instruction_text"]


def test_3_action_response(env):
    obs0, _ = env.reset(seed=2)
    rng = np.random.default_rng(0)
    obs = obs0
    for _ in range(100):
        obs, _, _, _, _ = env.step(rng.uniform(-1, 1, size=7).astype(np.float32))
    assert np.abs(obs["joint_positions"] - obs0["joint_positions"]).max() > 0.05
    assert not np.array_equal(obs[IMAGE_KEYS["agentview"]], obs0[IMAGE_KEYS["agentview"]])


def test_4_go_home(env):
    env.reset(seed=3)
    for _ in range(20):
        a = np.zeros(7, np.float32); a[0] = 0.5; a[5] = 0.5; a[6] = -1
        env.step(a)
    env.go_home()
    q = env.current_obs()["joint_positions"]
    assert np.abs(q - env.env.robots[0].init_qpos).max() < 0.01


def _teleport_to_tray(env, name, xy_offset=(0.0, 0.0)):
    e = env.env
    obj = e.part_by_name[name]
    pos = e.tray_floor_top + np.array([xy_offset[0], xy_offset[1], float(obj.half_size[2]) + 0.002])
    e.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([pos, [1, 0, 0, 0]]))
    e.sim.forward()


def test_5_success_when_teleported(env):
    cmd = Command(items=[CommandItem("flange_nut", 1), CommandItem("spacer_ring", 2)], instruction_text="x")
    env.reset(seed=4, options={"command": cmd})
    e = env.env
    names = ["flange_nut_0", "spacer_ring_0", "spacer_ring_1"]
    for i, n in enumerate(names):
        _teleport_to_tray(env, n, xy_offset=(-0.08 + 0.08 * i, 0.0))
    for _ in range(10):
        env.step(e.neutral_action())
    st = env.get_success_status()
    assert st["success"], st


def test_6_failure_cases(env):
    cmd = Command(items=[CommandItem("hex_nut", 2)], instruction_text="x")
    env.reset(seed=5, options={"command": cmd})
    assert not env.get_success_status()["success"]          # empty tray
    _teleport_to_tray(env, "hex_nut_0")
    for _ in range(10):
        env.step(env.env.neutral_action())
    assert not env.get_success_status()["success"]          # wrong quantity (1 of 2)


def test_6b_subtask_check_item(env):
    cmd = Command(items=[CommandItem("dome_nut", 1), CommandItem("spacer_ring", 1)], instruction_text="x")
    env.reset(seed=6, options={"command": cmd})
    env.begin_subtask("dome_nut")
    assert not env.check_item()
    _teleport_to_tray(env, "dome_nut_0")
    for _ in range(10):
        env.step(env.env.neutral_action())
    assert env.check_item()
    assert not env.check_item("spacer_ring")
    env.end_subtask()


def test_7_randomization_axes_independent(env):
    """Only part placement on: positions change with the seed, yaw stays 0, camera/light/robot fixed."""
    cfg = {"randomization": {"part_placement": True, "part_yaw": False}}
    e2 = TaskAGymEnv(cfg)
    try:
        cmd = Command(items=[CommandItem("gear_ring", 2)], instruction_text="x")
        obs1, i1 = e2.reset(seed=7, options={"command": cmd})
        cam1 = e2.env.sim.model.cam_pos.copy(); light1 = e2.env.sim.model.light_pos.copy()
        q1 = obs1["joint_positions"].copy()
        yaws1 = [abs(e2.env.part_axis_yaw(n)) for n in i1["_priv_object_poses"]]
        obs2, i2 = e2.reset(seed=8, options={"command": cmd})
        p1, p2 = _poses(i1), _poses(i2)
        assert any(not np.allclose(p1[k], p2[k], atol=1e-4) for k in p1)     # placement changed
        assert max(yaws1) < 0.05                                             # yaw axis off
        assert np.allclose(cam1, e2.env.sim.model.cam_pos)                  # camera unchanged
        assert np.allclose(light1, e2.env.sim.model.light_pos)              # lighting unchanged
        assert np.allclose(q1, obs2["joint_positions"], atol=1e-3)          # robot init unchanged
    finally:
        e2.close()


def test_8_camera_render(env):
    obs, _ = env.reset(seed=9)
    for k in IMAGE_KEYS.values():
        img = obs[k]
        assert img.shape[:2] == (env.env.cfg["camera"]["height"], env.env.cfg["camera"]["width"])
        assert img.mean() > 5 and img.std() > 5, f"{k} looks black/flat"


def test_command_sampler_closed_set():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = sample_command(rng)
        assert 1 <= len(c.items) <= 3
        assert c.total_quantity <= 6
        for it in c.items:
            assert it.part_type in PART_CATALOG and it.quantity >= 1
        assert c.instruction_text.startswith("Put ")
