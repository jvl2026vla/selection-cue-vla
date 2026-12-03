import numpy as np
import pytest

from taska.envs.gym_wrapper import IMAGE_KEYS, TaskAGymEnv
from taska.perception.highlight import fill_outer, in_box_from_image
from taska.tasks.command_sampler import highlight_instruction
from taska.utils.config import load_config

from test_closed_loop import _settle, _to_tray


@pytest.fixture(scope="module")
def hl_env():
    e = TaskAGymEnv(load_config(None, ["highlight.enabled=true"]))
    yield e
    e.close()


def _changed(env, key):
    return np.any(env.current_obs()[key] != env.raw_images[key], axis=-1)


def test_highlight_paints_only_target_parts_in_box(hl_env):
    env, e = hl_env, hl_env.env
    env.reset(seed=20002)                       # gear_ring, flange_nut, dome_nut, spacer_ring in the box
    instr = env.begin_subtask("gear_ring")
    color = e.subtask["highlight_color"]
    assert instr == highlight_instruction(color) and "gear" not in instr
    seg = env.highlighter.segmenter
    for key, cam in ((IMAGE_KEYS["agentview"], e.agentview_cam), (IMAGE_KEYS["wrist"], e.wrist_cam)):
        changed = _changed(env, key)
        inst = seg.instances(cam, env.raw_images[key])
        gear = np.any([i.mask for i in inst if i.part_type == "gear_ring"], axis=0)
        others = np.any([i.mask for i in inst if i.part_type != "gear_ring"], axis=0)
        assert changed.sum() > 20 and not (changed & ~gear).any() and not (changed & others).any()
    e.end_subtask(go_home=False)
    obs = env.current_obs()
    assert all(np.array_equal(obs[k], env.raw_images[k]) for k in IMAGE_KEYS.values())


def test_oracle_masks_match_rendered_parts(hl_env):
    """A part's mask lies inside where the camera image changes when that part is hidden (the
    collision geoms robosuite does not draw must not leak into the masks)."""
    env, e = hl_env, hl_env.env
    env.reset(seed=20002)
    m, seg = e.sim.model, env.highlighter.segmenter
    env.current_obs()
    base = dict(env.raw_images)
    for p in e.parts:
        vg = [m.geom_name2id(g) for g in p.visual_geoms]
        g0 = m.geom_group[vg].copy()
        m.geom_group[vg] = 3                                     # hidden in the policy cameras
        env.current_obs()
        hidden = dict(env.raw_images)
        m.geom_group[vg] = g0
        for key, cam in ((IMAGE_KEYS["agentview"], e.agentview_cam), (IMAGE_KEYS["wrist"], e.wrist_cam)):
            changed = fill_outer(np.any(base[key] != hidden[key], axis=-1))
            inst = [i for i in seg.instances(cam, base[key]) if i.part_type == p.part_type]
            mask = max(inst, key=lambda i: (i.mask & changed).sum()).mask
            assert mask.sum() > 50 and (mask & ~changed).sum() <= 0.005 * mask.sum(), (p.name, key)
    env.current_obs()


def test_highlight_skips_parts_in_tray(hl_env):
    env, e = hl_env, hl_env.env
    env.reset(seed=20002)
    gear = e.parts_of_type("gear_ring")[0]
    _to_tray(env, gear)
    _settle(env)
    env.begin_subtask("gear_ring")
    seg = env.highlighter.segmenter
    inst = [i for i in seg.instances(e.agentview_cam, env.raw_images[IMAGE_KEYS["agentview"]])
            if i.part_type == "gear_ring"]
    assert len(inst) == 1 and not in_box_from_image(e, e.agentview_cam, inst[0].mask)
    assert not _changed(env, IMAGE_KEYS["agentview"]).any()
    others = [i for i in seg.instances(e.agentview_cam, env.raw_images[IMAGE_KEYS["agentview"]])
              if i.part_type != "gear_ring"]
    assert others and all(in_box_from_image(e, e.agentview_cam, i.mask) for i in others)
    e.end_subtask(go_home=False)


FOCUS = ["highlight.enabled=true", "highlight.target=one", "highlight.background=gray"]


def _painted_parts(env, gt, outside=0.0):
    """Simulator parts under the painted pixels, per camera (``gt``: oracle segmenter of the same env);
    at most ``outside`` of the painted pixels may lie off every part (YOLO mask edges)."""
    from taska.perception.highlight import to_gray
    obs, e, out = env.current_obs(), env.env, {}
    for key, cam in ((IMAGE_KEYS["agentview"], e.agentview_cam), (IMAGE_KEYS["wrist"], e.wrist_cam)):
        raw = env.raw_images[key]
        changed = np.any(obs[key] != to_gray(raw), axis=-1)
        out[key] = {i.name for i in gt.instances(cam, raw) if (i.mask & changed).sum() > 0.3 * i.mask.sum()}
        off = (changed & ~np.any([i.mask for i in gt.instances(cam, raw)], axis=0)).sum()
        assert off <= outside * changed.sum(), (key, off, changed.sum())
    return out


def test_focus_one_paints_the_oracle_target_on_gray():
    from taska.oracle.scripted_pick_place import ScriptedPickPlace
    env = TaskAGymEnv(load_config(None, FOCUS))
    try:
        e = env.env
        env.reset(seed=10000)                   # two gear rings in the box
        assert len([n for n in e.parts_of_type("gear_ring") if e.in_box(n)]) == 2
        env.begin_subtask("gear_ring")
        target = e.subtask["target_part"]
        assert target == e.choose_target_part("gear_ring")
        assert ScriptedPickPlace(env)._pick_target("gear_ring") == target
        painted = _painted_parts(env, env.highlighter.segmenter)
        assert all(v == {target} for v in painted.values()), painted
        e.end_subtask(go_home=False)
    finally:
        env.close()


def test_focus_one_yolo_paints_one_part_in_both_cameras():
    import os
    from taska.perception.highlight import OracleSegmenter
    cfg = load_config(None, FOCUS + ["highlight.segmenter=yolo"])
    if not os.path.exists(cfg["highlight"]["yolo"]["weights"]):
        pytest.skip("no YOLO weights")
    env = TaskAGymEnv(cfg)
    try:
        e = env.env
        gt = OracleSegmenter(e)
        for seed, pt in ((10000, "gear_ring"), (10001, "dome_nut")):
            env.reset(seed=seed)
            env.begin_subtask(pt)
            env.begin_phase("grasp")
            painted = _painted_parts(env, gt, outside=0.25)
            assert painted[IMAGE_KEYS["agentview"]] == painted[IMAGE_KEYS["wrist"]] == {e.subtask["target_part"]}, painted
            e.end_subtask(go_home=False)
    finally:
        env.close()
