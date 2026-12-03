"""Closed loop: trayview camera, held-part placement check, progress judges, loop control, demo idle tail."""
import numpy as np
import pytest

from taska.envs.gym_wrapper import IMAGE_KEYS
from taska.orchestrator import (CommandOrchestrator, LoopConfig, OracleMonitorReader, OracleProgressJudge,
                                latency_steps, parse_judge_json, run_command_episode, status_from_pair)
from taska.tasks.command_sampler import Command, CommandItem
from taska.utils.logging import EpisodeLogger

from test_reader import _vlm_available


def _settle(env, n=10):
    for _ in range(n):
        env.step(env.env.neutral_action())


def _teleport(env, name, pos):
    e = env.env
    e.sim.data.set_joint_qpos(e.part_by_name[name].joints[0], np.concatenate([pos, [1, 0, 0, 0]]))
    e.sim.forward()


def _to_tray(env, name, xy=(0.0, 0.0)):
    e = env.env
    h = float(e.part_by_name[name].half_size[2])
    _teleport(env, name, e.tray_floor_top + np.array([xy[0], xy[1], h + 0.002]))


def _to_table(env, name):
    e = env.env   # table gap between the box (y < -0.06) and the tray (y > 0.06)
    h = float(e.part_by_name[name].half_size[2])
    _teleport(env, name, np.array([-0.05, 0.0, e.table_top[2] + h + 0.003]))


def test_trayview_render(env):
    env.reset(seed=40)
    img = env.render_trayview()
    tv = env.env.cfg["camera"]["trayview"]
    assert img.shape == (tv["height"], tv["width"], 3) and img.dtype == np.uint8
    assert img.std() > 10
    obs = env.current_obs()
    assert not any("tray" in k for k in obs if k.startswith("observation.images")), list(obs)
    assert set(IMAGE_KEYS.values()) <= set(obs)


def test_oracle_judge_statuses(env):
    cmd = Command(items=[CommandItem("hex_nut", 2)], instruction_text="x")
    env.reset(seed=41, options={"command": cmd})
    judge = OracleProgressJudge(env)
    env.begin_subtask("hex_nut")
    judge.start("hex_nut")
    assert judge.judge().status == "in_progress"
    _to_tray(env, "hex_nut_0")
    _settle(env)
    assert judge.judge().status == "done"
    env.end_subtask()

    env.begin_subtask("hex_nut")
    judge.start("hex_nut")
    assert judge.judge().status == "in_progress"          # the first nut is already counted
    _to_table(env, "hex_nut_1")
    _settle(env)
    j = judge.judge()
    assert j.status == "failed" and j.parsed["new_outside"] == ["hex_nut_1"], j
    env.end_subtask()


class TeleportAgent:
    """Test double for the VLA: on its first action of a sub-task it teleports one box part of the
    instructed type into the tray, then outputs zero actions."""

    def __init__(self, env):
        self.env, self.n = env, 0

    def reset(self):
        self.n = 0

    def act(self, obs, instruction):
        e = self.env.env
        if self.n == 0:
            pt = e.subtask["part_type"]
            name = next(n for n in e.parts_of_type(pt) if e.in_box(n))
            k = sum(e.in_tray(p.name) for p in e.parts)
            _to_tray(self.env, name, xy=(-0.1 + 0.07 * k, 0.0))
        self.n += 1
        return e.neutral_action().astype(np.float32)


class IdleAgent:
    def reset(self):
        pass

    def act(self, obs, instruction):
        return np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


def test_closed_loop_all_done(env, tmp_path):
    cmd = Command(items=[CommandItem("flange_nut", 1), CommandItem("spacer_ring", 2)], instruction_text="x")
    orch = CommandOrchestrator(env, OracleMonitorReader(env))
    loop = LoopConfig(horizon_subtask=40, horizon_command_extra=2, control_freq=10)
    logger = EpisodeLogger(tmp_path / "ep", save_video=False)
    r = _run_with_command(env, cmd, TeleportAgent(env), orch, OracleProgressJudge(env), logger, loop, seed=42)
    assert r["success"] and r["end_reason"] == "judged_all_done", r
    assert [a["outcome"] for a in r["attempts"]] == ["done"] * 3
    assert all(a["truth_done_at_stop"] for a in r["attempts"])
    assert r["judge"]["premature_done"] == 0 and r["judge"]["agree"] == r["judge"]["n"]
    assert r["steps_used"] < loop.horizon_subtask


def test_closed_loop_budget(env, tmp_path):
    cmd = Command(items=[CommandItem("dome_nut", 2)], instruction_text="x")
    orch = CommandOrchestrator(env, OracleMonitorReader(env))
    loop = LoopConfig(horizon_subtask=6, horizon_command_extra=1, control_freq=10)
    logger = EpisodeLogger(tmp_path / "ep", save_video=False)
    r = _run_with_command(env, cmd, IdleAgent(), orch, OracleProgressJudge(env), logger, loop, seed=43)
    assert r["budget"] == 6 * (2 + 1) and r["steps_used"] == r["budget"]
    assert r["end_reason"] == "budget" and not r["success"]
    assert [a["outcome"] for a in r["attempts"]] == ["timeout"] * 3
    assert all(a["part_type"] == "dome_nut" for a in r["attempts"])   # the same part is retried


def _run_with_command(env, cmd, agent, orch, judge, logger, loop, seed):
    """run_command_episode resets the env itself; wrap reset so it keeps the given command."""
    orig = env.reset

    def reset(seed=None, options=None):
        return orig(seed=seed, options={"command": cmd})

    env.reset = reset
    try:
        return run_command_episode(env, agent, orch, judge, logger, loop, seed)
    finally:
        del env.reset


def test_latency_steps():
    assert latency_steps(0.0, 10) == 1
    assert latency_steps(0.1, 10) == 1
    assert latency_steps(0.11, 10) == 2
    assert latency_steps(1.6, 10) == 16


@pytest.mark.parametrize("raw,expected", [
    ('```json\n{"new_tray_parts": 1, "gripper_holding_part": false, "part_dropped_on_table": false,'
     ' "status": "done"}\n```', "done"),
    ('{"new_tray_parts": 1, "gripper_holding_part": true, "part_dropped_on_table": false}', "in_progress"),
    ('{"new_tray_parts": 0, "gripper_holding_part": false, "part_dropped_on_table": true}', "failed"),
    ('{"new_tray_parts": "2", "gripper_holding_part": "false", "part_dropped_on_table": "no"}', "failed"),
    ('{"new_tray_parts": 0, "gripper_holding_part": false, "part_dropped_on_table": false,'
     ' "status": "done"}', "in_progress"),
    ("I cannot tell.", None),
])
def test_status_from_pair(raw, expected):
    assert status_from_pair(parse_judge_json(raw)) == expected


@pytest.mark.slow
def test_held_part_over_tray_is_not_placed(env):
    """Rings held by the finger bodies are not ``is_grasped``; ``check_placement`` must still say no."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    cmd = Command(items=[CommandItem("gear_ring", 1)], instruction_text="x")
    env.reset(seed=100009, options={"command": cmd})
    e = env.env
    seen = {"held_over_tray": 0}

    class Probe(ScriptedPickPlace):
        def _step(self, action):
            r = super()._step(action)
            for p in e.parts:
                if e.in_tray(p.name) and e.is_held(p.name):
                    seen["held_over_tray"] += 1
                    assert not e.check_placement(p.name)
                    assert not e.check_item("gear_ring")
            return r

    res = Probe(env, rng=np.random.default_rng(0)).run_subtask("gear_ring", record=False)
    assert res.success, res.reason
    assert seen["held_over_tray"] > 0
    env.end_subtask()


@pytest.mark.slow
def test_oracle_idle_tail_returns_home_and_holds(env):
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    cmd = Command(items=[CommandItem("flange_nut", 1)], instruction_text="x")
    env.reset(seed=44, options={"command": cmd})
    e = env.env
    home = e.eef_pos().copy()
    base = ScriptedPickPlace(env, rng=np.random.default_rng(0)).run_subtask("flange_nut", record=True)
    assert base.success, base.reason
    env.reset(seed=44, options={"command": cmd})
    res = ScriptedPickPlace(env, rng=np.random.default_rng(0), idle_tail_steps=80).run_subtask("flange_nut")
    assert res.success, res.reason
    assert res.steps == base.steps + 80
    assert np.linalg.norm(e.eef_pos() - home) < 0.02
    tail = np.stack([f["action"] for f in res.frames[-20:]])
    assert np.allclose(tail[:, :6], 0.0) and np.all(tail[:, 6] < 0)   # still, gripper open
    env.end_subtask()


@pytest.mark.slow
@pytest.mark.skipif(not _vlm_available(), reason="Qwen2.5-VL-7B not cached or no GPU with >= 20 GB free")
def test_vlm_judge_sees_placement(env):
    from taska.orchestrator import VLMProgressJudge
    from taska.orchestrator.vlm_backend import make_vlm_backend

    cmd = Command(items=[CommandItem("hex_nut", 1)], instruction_text="x")
    env.reset(seed=45, options={"command": cmd})
    judge = VLMProgressJudge(env, make_vlm_backend(env.env.cfg.get("vlm")))
    env.begin_subtask("hex_nut")
    judge.start("hex_nut")
    assert judge.judge().status == "in_progress"
    _to_tray(env, "hex_nut_0")
    _settle(env)
    j = judge.judge()
    assert j.status == "done", j.raw_text
    env.end_subtask()


@pytest.mark.slow
def test_oracle_idle_tail_holds_when_joint_limit_blocks_home(env):
    """Seed 0, first sub-task: the wrist flips during the pick, joint 6 ends at its limit ~3 cm short
    of home.  The tail must stop there and record zero actions instead of pushing for 8 s."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    env.reset(seed=0)
    e = env.env
    rob = e.robots[0]
    pt = env.command.subtasks()[0]
    res = ScriptedPickPlace(env, rng=np.random.default_rng(0), idle_tail_steps=80).run_subtask(pt)
    assert res.success, res.reason
    lo, hi = e.sim.model.jnt_range[rob._ref_joint_indexes].T
    q = e.sim.data.qpos[rob._ref_joint_pos_indexes]
    assert np.minimum(q - lo, hi - q).min() < 0.01            # the blocked case is what is tested
    tail = np.stack([f["action"] for f in res.frames[-40:]])
    assert np.allclose(tail[:, :6], 0.0) and np.all(tail[:, 6] < 0)
    env.end_subtask()


@pytest.mark.slow
def test_oracle_regrasp_in_place(env):
    """Seed 8, first sub-task (gear_ring): two missed grasps, then success, all in one recorded
    episode without a teleport and within the sub-task horizon.  Without regrasps it fails."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    env.reset(seed=8)
    pt = env.command.subtasks()[0]
    base = ScriptedPickPlace(env, rng=np.random.default_rng(0), idle_tail_steps=80).run_subtask(pt, record=False)
    assert not base.success and base.reason == "grasp_failed"
    env.end_subtask()

    env.reset(seed=8)
    res = ScriptedPickPlace(env, rng=np.random.default_rng(0), idle_tail_steps=80, max_regrasps=2).run_subtask(pt)
    assert res.success, res.reason
    assert res.regrasps == ["grasp_failed", "grasp_failed"] and res.tail_complete
    assert res.steps <= env.horizon_subtask
    pos = np.stack([f["obs"]["observation.state"][:3] for f in res.frames])
    assert np.linalg.norm(np.diff(pos, axis=0), axis=1).max() < 0.05          # continuous, no teleport
    grip = np.stack([f["action"][6] for f in res.frames])
    assert int(np.sum(np.diff((grip > 0).astype(int)) == 1)) == 3            # closed three times
    env.end_subtask()


@pytest.mark.slow
def test_joint_home_undoes_wrist_flip_without_teleport(env):
    """Seed 0, first sub-task ends with the wrist flipped (joint 6 at its limit).  go_home(mode="joint")
    must bring every joint back to the home angles by motion alone: continuous gripper path, joint
    speeds within the trajectory limit, the placed part left in the tray."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    env.reset(seed=0)
    e = env.env
    rob = e.robots[0]
    pt = env.command.subtasks()[0]
    assert ScriptedPickPlace(env, rng=np.random.default_rng(0), idle_tail_steps=80).run_subtask(pt).success
    q_idx, v_idx = rob._ref_joint_pos_indexes, rob._ref_joint_vel_indexes
    assert np.abs(e.sim.data.qpos[q_idx] - rob.init_qpos).max() > 0.5       # far from home (flipped)
    tray0 = e.tray_counts()
    path, speed = [], []

    def on_step():
        path.append(e.eef_pos())
        speed.append(np.abs(e.sim.data.qvel[v_idx]).max())

    n = e.go_home(mode="joint", on_step=on_step)
    assert n <= 100
    assert np.abs(e.sim.data.qpos[q_idx] - rob.init_qpos).max() < 3e-3
    assert np.linalg.norm(e.eef_pos() - e._home_eef_pos) < 2e-3
    assert np.linalg.norm(np.diff(np.stack(path), axis=0), axis=1).max() < 0.06    # no jump
    assert max(speed) < 1.6
    assert e.tray_counts() == tray0
    env.end_subtask(go_home=False)
