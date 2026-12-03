"""Training-data variety (randomization.scene_mix / lighting / robot_init_jitter, oracle.diversify).

Run:  MUJOCO_GL=egl pytest -q tests/test_data_variety.py
"""
import mujoco
import numpy as np
import pytest

from taska.envs.gym_wrapper import TaskAGymEnv
from taska.envs.task_a_env import RAND_LIGHT, part_radius
from taska.oracle.scripted_pick_place import ScriptedPickPlace
from taska.utils.config import load_config

VARIETY = ["highlight.enabled=true", "randomization.lighting=true", "randomization.robot_init_jitter=true",
           "randomization.scene_mix={sparse: 0.3, dense: 0.4, grid: 0.3}"]


@pytest.fixture(scope="module")
def venv():
    e = TaskAGymEnv(load_config(None, VARIETY))
    yield e
    e.close()


def _box_layout(e):
    c = e.box_floor_top[:2]
    return [(e.part_pos(p.name)[:2] - c, part_radius(p.part_type)) for p in e.parts]


def test_default_config_keeps_the_original_scene(env):
    env.reset(seed=5)
    e = env.env
    m = e.sim.model._model
    assert e.scene_info["mode"] == "sparse"
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, RAND_LIGHT) < 0
    assert not m.light_castshadow[0]
    q = e.sim.data.qpos[e.robots[0]._ref_joint_pos_indexes]
    assert np.abs(q - e.robots[0].init_qpos).max() < 0.01


def test_dense_and_grid_scenes_are_overlap_free_and_hold_the_command(venv):
    e = venv.env
    seen = set()
    for seed in range(300, 316):
        venv.reset(seed=seed)
        mode = e.scene_info["mode"]
        seen.add(mode)
        if mode not in ("dense", "grid"):
            continue
        half = e.box_inner_half()
        lay = _box_layout(e)
        for i, (xy, r) in enumerate(lay):
            assert np.all(np.abs(xy) + r <= half + 1e-3)
            for xy2, r2 in lay[i + 1:]:
                assert np.linalg.norm(xy - xy2) >= r + r2 - 1e-3
        names = {p.name for p in e.parts}
        for pt, q in venv.command.as_counts().items():
            assert sum(n.startswith(pt + "_") for n in names) >= q
        assert all(e.in_box(p.name) for p in e.parts)
        assert len(e.parts) >= len(venv.command.subtasks()) + (1 if mode == "grid" else 0)
    assert {"dense", "grid"} <= seen


def test_lighting_is_drawn_per_episode_and_reproducible(venv):
    e = venv.env
    venv.reset(seed=400)
    a = dict(e.scene_info["lighting"])
    m = e.sim.model._model
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, RAND_LIGHT) >= 0
    venv.reset(seed=401)
    b = dict(e.scene_info["lighting"])
    venv.reset(seed=400)
    assert e.scene_info["lighting"] == a
    assert a != b
    assert 0.3 <= a["main_diffuse"] <= 0.85 and 40 <= a["main_el_deg"] <= 85


def test_robot_start_and_home_pose_jitter(venv):
    e = venv.env
    r = e.robots[0]
    venv.reset(seed=500)
    q_idx = r._ref_joint_pos_indexes
    q_start = np.array(e.sim.data.qpos[q_idx])
    saved = e.sim.data.qpos.copy()
    e.sim.data.qpos[q_idx] = r.init_qpos
    e.sim.forward()
    p_home, z_home = e.eef_pos(), e.eef_xmat()[:, 2]
    e.sim.data.qpos[:] = saved
    e.sim.forward()
    for _ in range(3):
        q = e._home_qpos()
        e.sim.data.qpos[q_idx] = q
        e.sim.forward()
        assert np.linalg.norm(e.eef_pos() - p_home) <= 0.05 + 1e-6
        assert np.degrees(np.arccos(np.clip(np.dot(e.eef_xmat()[:, 2], z_home), -1, 1))) <= 3.0 + 1e-6
        e.sim.data.qpos[:] = saved
        e.sim.forward()
    assert np.abs(q_start - r.init_qpos).max() > 1e-4
    venv.go_home()
    q_after = np.array(e.sim.data.qpos[q_idx])
    assert np.abs(q_after - q_start).max() > 1e-3        # a fresh home pose on every return


def test_diversified_oracle_recovers_from_a_shove(venv):
    """push_prob 1: the target is shoved during the approach, the oracle re-reads it and still lifts it."""
    e = venv.env
    for seed in range(206, 216):         # sparse scenes in this seed range (see the dense/grid test above)
        venv.reset(seed=seed)
        if e.scene_info["mode"] == "sparse":
            break
    oracle = ScriptedPickPlace(venv, rng=np.random.default_rng(3), diversify={"push_prob": 1.0})
    pt = venv.command.subtasks()[0]
    res = oracle.run_phased(pt, grasp_hold_steps=10, lift_hold_steps=10)
    g = res.phases[0]
    assert isinstance(g.info["push"], dict), g.info
    assert g.info["recoveries"] >= 1
    assert g.info["push"]["dist"] >= 0.02
    assert g.ok and res.phases[1].ok, res.reason
    venv.end_subtask()


def test_clear_grasp_yaw_avoids_neighbours(venv):
    """The chosen closing axis is one of the yaws whose open fingers clear the neighbours and walls best."""
    e = venv.env
    venv.reset(seed=301)
    oracle = ScriptedPickPlace(venv, rng=np.random.default_rng(0), diversify={})
    for p in e.parts:
        yaws = np.linspace(0.0, np.pi, 36, endpoint=False)
        gap = oracle._finger_clearance(p.name, yaws)
        y = oracle._clear_grasp_yaw(p.name, 0.004)
        k = int(np.argmin(np.abs(yaws - y)))
        assert gap[k] >= gap.max() - 0.004 - 1e-9
