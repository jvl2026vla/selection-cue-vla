"""Phased sub-tasks: phase instructions, judge cameras, phase judges, planners, phased oracle demos and the
phased closed loop (grasp -> lift -> place, joint-move home after a failure)."""
import numpy as np
import pytest

from taska.envs.task_a_env import CLOSE, OPEN
from taska.orchestrator import CommandOrchestrator, OracleMonitorReader
from taska.orchestrator.phase_judge import (FINGERS_PROMPT, TRAY_LIST_PROMPT, TRAYTOP_COUNT_PROMPT, GatedPhaseJudge,
                                            OraclePhaseJudge, status_from_phase)
from taska.orchestrator.phase_loop import PhaseLoopConfig, run_phased_episode
from taska.orchestrator.planner import FixedPhasePlanner, PlanStep, group_by_part, parse_plan
from taska.tasks.command_sampler import Command, CommandItem, phase_instruction
from taska.utils.logging import EpisodeLogger

from test_closed_loop import IdleAgent, _settle, _to_table, _to_tray


def test_phase_instructions():
    assert phase_instruction("grasp", "hex_nut") == "grasp one hex nut in the box"
    assert phase_instruction("grasp", "hex_nut", "red") == "grasp the part highlighted in red in the box"
    assert "tray" in phase_instruction("place", "gear_ring", "green")
    with pytest.raises(KeyError):
        phase_instruction("push", "hex_nut")


def test_begin_phase_sets_instruction_and_horizon(env):
    env.reset(seed=40)
    pt = env.command.subtasks()[0]
    env.begin_subtask(pt)
    for ph in ("grasp", "lift", "place"):
        assert env.begin_phase(ph) == phase_instruction(ph, pt)
        st = env.env.subtask
        assert st["phase"] == ph and st["step"] == 0 and st["horizon"] == env.env.cfg["sim"]["horizon_phase"][ph]
    env.end_subtask(go_home=False)


def test_judge_cameras_render_2k(env):
    env.reset(seed=40)
    for f in (env.render_trayview, env.render_boxview, env.render_wrist_hires, env.render_traytop):
        img = f()
        assert img.shape == (1440, 2560, 3) and img.dtype == np.uint8 and img.std() > 10


def test_status_from_phase():
    assert status_from_phase("grasp", {"part_between_fingers": True, "fingers_closed_empty": False}) == "done"
    assert status_from_phase("grasp", {"part_between_fingers": False, "fingers_closed_empty": True}) == "failed"
    assert status_from_phase("grasp", {"part_between_fingers": "false", "fingers_closed_empty": "no"}) == "in_progress"
    assert status_from_phase("lift", {"part_between_fingers": True, "lifted_above_box": True}) == "done"
    assert status_from_phase("lift", {"part_between_fingers": True, "lifted_above_box": False}) == "in_progress"
    assert status_from_phase("lift", {"part_between_fingers": False, "lifted_above_box": True}) == "failed"
    assert status_from_phase("place", {"new_tray_parts": 1, "gripper_holding_part": False}) == "done"
    assert status_from_phase("place", {"new_tray_parts": 0, "part_dropped_on_table": True}) == "failed"
    assert status_from_phase("place", {"success": False, "failure": True}) == "failed"
    assert status_from_phase("grasp", None) is None


def test_planners():
    cmd = Command(items=[CommandItem("hex_nut", 2), CommandItem("gear_ring", 1)], instruction_text="x")
    steps = FixedPhasePlanner().plan(cmd)["steps"]
    assert [s.phase for s in steps] == ["grasp", "lift", "place"] * 3
    groups = group_by_part(steps)
    assert [g[0].part_type for g in groups] == ["hex_nut", "hex_nut", "gear_ring"]
    raw = ('```json\n{"steps": [{"command": "grasp", "part": "hex nut", "success_check": "a?", "failure_check": "b?"},'
           ' {"command": "lift", "part": "Hex Nut", "success_check": "c?", "failure_check": "d?"}]}\n```')
    p = parse_plan(raw)
    assert [(s.part_type, s.phase, s.success_check) for s in p] == [("hex_nut", "grasp", "a?"), ("hex_nut", "lift", "c?")]
    assert parse_plan('{"steps": [{"command": "grasp|lift|place", "part": "hex nut"}]}') is None
    assert parse_plan("no json") is None


def test_oracle_phase_judge(env):
    """grasp: closed on nothing -> failed; lift: in_progress while down, failed after letting go;
    place: part on the table -> failed, part in the tray and released -> done."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    cmd = Command(items=[CommandItem("hex_nut", 1)], instruction_text="x")
    env.reset(seed=41, options={"command": cmd})
    e = env.env
    orc = ScriptedPickPlace(env)
    orc._record = False
    judge = OraclePhaseJudge(env)
    env.begin_subtask("hex_nut")
    env.begin_phase("grasp")
    judge.start("hex_nut", "grasp")
    assert judge.judge().status == "in_progress"
    orc._hold(CLOSE, 12)                                   # closed in the air above the box
    assert judge.judge().status == "failed"
    orc._hold(OPEN, 10)
    assert judge.judge().status == "in_progress"

    env.begin_phase("place")
    judge.start("hex_nut", "place")
    _to_table(env, "hex_nut_0")
    _settle(env)
    assert judge.judge().status == "failed"
    _to_tray(env, "hex_nut_0")
    _settle(env)
    judge.start("hex_nut", "place")                       # fresh reference: nothing outside any more
    assert judge.judge().status == "done"
    env.end_subtask(go_home=False)


def test_oracle_grasp_done_waits_for_the_fingers_to_stop(env):
    """A finger touching the part while the gripper is still closing is not a grasp yet (the part can still be
    pushed away): the first grasp "done" comes once the finger gap has stopped changing."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    env.reset(seed=42, options={"command": Command(items=[CommandItem("hex_nut", 1)], instruction_text="x")})
    e = env.env
    orc = ScriptedPickPlace(env)
    orc._record = False
    judge = OraclePhaseJudge(env)
    env.begin_subtask("hex_nut")
    env.begin_phase("grasp")
    judge.start("hex_nut", "grasp")
    log, step = [], orc._step

    def logged(a):
        r = step(a)
        if e.subtask["phase"] == "grasp":
            log.append((e.gripper_width(), e.gripper_speed(), judge.judge().status))
        return r

    orc._step = logged
    res = orc.run_phased("hex_nut", grasp_hold_steps=10)
    assert res.phases[0].ok
    first = next(i for i, (_, _, st) in enumerate(log) if st == "done")
    assert log[first][1] < e.GRIP_STILL_SPEED and log[first - 1][1] >= e.GRIP_STILL_SPEED
    assert abs(log[first][0] - log[-1][0]) < 0.002                      # already the settled grasp width
    env.end_subtask(go_home=False)


class ScriptedBackend:
    """Fake VLM: answers the finger / tray-count questions from queues and records the image sizes."""

    def __init__(self, fingers=(), counts=()):
        self.fingers, self.counts, self.calls = list(fingers), list(counts), []

    def generate(self, images, prompt, max_new_tokens=256):
        self.calls.append((prompt, images[0].shape))
        if prompt == FINGERS_PROMPT:
            return '{"fingers": "%s"}' % self.fingers.pop(0)
        assert prompt in (TRAY_LIST_PROMPT, TRAYTOP_COUNT_PROMPT)
        return '{"parts_in_tray": %d}' % self.counts.pop(0)


def test_gated_phase_judge(env):
    """The model is asked only once the robot state opens the gate: grasp after the gripper closed and the arm
    stopped; lift fails from the gripper opening alone; place compares tray counts once the gripper reopened."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    cmd = Command(items=[CommandItem("hex_nut", 1)], instruction_text="x")
    env.reset(seed=41, options={"command": cmd})
    orc = ScriptedPickPlace(env)
    orc._record = False
    be = ScriptedBackend(fingers=["closed_empty"], counts=[0, 0, 1, 0])
    judge = GatedPhaseJudge(env, be, identity="none", empty_check="vlm")
    env.begin_subtask("hex_nut")
    env.begin_phase("grasp")
    judge.start("hex_nut", "grasp")
    j = judge.judge()
    assert j.status == "in_progress" and not j.called and not be.calls        # open gripper: no model call
    orc._hold(CLOSE, 12)                                                      # close on nothing in the air
    for _ in range(judge.still_steps + 5):
        j = judge.judge()
        if j.called:
            break
        orc._hold(CLOSE, 1)
    assert j.called and j.status == "failed"
    prompt, shape = be.calls[-1]
    assert prompt == FINGERS_PROMPT and shape == (530, 1600, 3)              # wrist crop of the 2560x1440 image
    sensor = GatedPhaseJudge(env, be, identity="none")                       # default: shut fingers = empty
    sensor.start("hex_nut", "grasp")
    for _ in range(sensor.still_steps):
        j = sensor.judge()
    assert j.status == "failed" and not j.called and j.parsed["gate"] == "fingers_shut"

    env.begin_phase("lift")
    judge.start("hex_nut", "lift")
    orc._hold(OPEN, 10)
    j = judge.judge()
    assert j.status == "failed" and not j.called and j.parsed["gate"] == "gripper_opened"

    env.begin_phase("place")
    orc._hold(CLOSE, 12)
    judge.start("hex_nut", "place")                                           # counts the tray: 0
    assert be.calls[-1] == (TRAY_LIST_PROMPT, (850, 1080, 3))                # crop of the 2560x1440 trayview
    orc._hold(OPEN, 15)                            # release; the hand is over the box, clear of the tray
    statuses = []
    for _ in range(judge.still_steps + judge.place_wait_steps + 5):
        j = judge.judge()
        if j.called:
            statuses.append(j.status)
        if j.status != "in_progress":
            break
        orc._hold(OPEN, 1)
    assert statuses == ["in_progress", "done"]                                # +0 once (still falling?), then +1
    judge.start("hex_nut", "place")                  # the model now misses the part: the confirmed count wins
    assert judge._tray0 == 1
    judge.reset_episode()
    assert judge._confirmed == 0
    env.end_subtask(go_home=False)


class FakeSegmenter:
    name = "yolo"

    def __init__(self, part_type):
        self.part_type = part_type

    def instances(self, cam_name, image):
        from taska.perception.highlight import Instance
        return [Instance(self.part_type, np.ones(image.shape[:2], bool))]


def test_gated_judge_blocked_fingers_need_no_model(env):
    """Closing on a real part stops the fingers well apart: the grasp is then judged from the robot state plus a
    check of the held kind (YOLO on the policy wrist image, or the VLM); a wrong kind fails the grasp."""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    for identity, name, want in (("none", None, "done"), ("vlm", "gear ring", "failed"), ("vlm", "hex nut", "done"),
                                 ("yolo", "gear_ring", "failed"), ("yolo", "hex_nut", "done")):
        env.reset(seed=42, options={"command": Command(items=[CommandItem("hex_nut", 1)], instruction_text="x")})
        e = env.env
        orc = ScriptedPickPlace(env)
        orc._record = False
        be = ScriptedBackend()
        judge = GatedPhaseJudge(env, be, identity=identity,
                                segmenter=FakeSegmenter(name) if identity == "yolo" else None)
        orig = be.generate
        be.generate = lambda images, prompt, n=256: ('{"part": "%s"}' % name if "Which kind" in prompt
                                                     else orig(images, prompt, n))
        env.begin_subtask("hex_nut")
        env.begin_phase("grasp")
        judge.start("hex_nut", "grasp")
        verdicts, step = [], orc._step

        def logged(a):
            r = step(a)
            if e.subtask["phase"] == "grasp" and not verdicts:
                j = judge.judge()
                if j.status != "in_progress":
                    verdicts.append(j)
            return r

        orc._step = logged
        orc.run_phased("hex_nut")
        j = verdicts[0]
        assert j.status == want and j.called == (identity == "vlm")
        assert j.parsed["width"] >= e.GRIP_EMPTY_WIDTH
        env.end_subtask(go_home=False)


@pytest.mark.slow
def test_phased_oracle_demo_records_three_phases(env):
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    env.reset(seed=700000)
    pt = env.command.subtasks()[0]
    res = ScriptedPickPlace(env, rng=np.random.default_rng(0), idle_tail_steps=80).run_phased(pt)
    assert res.success and [p.phase for p in res.phases] == ["grasp", "lift", "place"]
    assert all(p.ok and len(p.frames) == p.steps for p in res.phases)
    for p in res.phases[:2]:                               # the grasp and lift phases end holding still, closed
        tail = np.stack([f["action"] for f in p.frames[-30:]])
        assert np.allclose(tail[:, :6], 0.0) and np.all(tail[:, 6] > 0)
    assert res.phases[0].instruction == phase_instruction("grasp", pt)
    env.end_subtask()


@pytest.mark.slow
def test_phased_loop_oracle_agent(env, tmp_path):
    from taska.oracle.phase_agent import OraclePhaseAgent

    cmd = Command(items=[CommandItem("flange_nut", 1), CommandItem("hex_nut", 1)], instruction_text="x")
    orig = env.reset
    env.reset = lambda seed=None, options=None: orig(seed=seed, options={"command": cmd})
    try:
        r = run_phased_episode(env, OraclePhaseAgent(env), CommandOrchestrator(env, OracleMonitorReader(env)),
                               FixedPhasePlanner(), OraclePhaseJudge(env), EpisodeLogger(tmp_path / "ep", save_video=False),
                               PhaseLoopConfig(), seed=44)
    finally:
        del env.reset
    assert r["success"] and r["end_reason"] == "judged_all_done", r
    done = [a for a in r["attempts"] if a["outcome"] == "done"]
    assert len(done) == 2 and all(a["truth_done_at_stop"] for a in done)
    assert all([p["phase"] for p in a["phases"]] == ["grasp", "lift", "place"] for a in done)
    assert r["judge"]["agree"] == r["judge"]["n"]
    assert all(a["home_steps"] > 0 for a in r["attempts"])        # every attempt ends with a joint-move home


def test_phased_loop_timeout_goes_home_and_retries(env, tmp_path):
    cmd = Command(items=[CommandItem("dome_nut", 1)], instruction_text="x")
    loop = PhaseLoopConfig(horizon_phase={"grasp": 12, "lift": 5, "place": 5}, horizon_subtask=40,
                           horizon_command_extra=1, min_judge_step=2)
    orig = env.reset
    env.reset = lambda seed=None, options=None: orig(seed=seed, options={"command": cmd})
    try:
        r = run_phased_episode(env, IdleAgent(), CommandOrchestrator(env, OracleMonitorReader(env)),
                               FixedPhasePlanner(), OraclePhaseJudge(env), EpisodeLogger(tmp_path / "ep", save_video=False),
                               loop, seed=45)
    finally:
        del env.reset
    assert not r["success"] and r["end_reason"] == "budget"
    assert all(a["outcome"] in ("grasp_timeout", "grasp_budget") for a in r["attempts"]) and len(r["attempts"]) >= 2
    assert r["steps_used"] >= r["budget"]
