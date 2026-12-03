"""Part catalog (5 reference parts), procedural meshes, icons, and oracle graspability."""
import mujoco
import numpy as np
import pytest

from taska.assets.meshes import build_part_mesh, mesh_xml_attrs
from taska.assets.parts import PART_CATALOG, PART_TYPES, catalog_hash, make_part
from taska.tasks.command_sampler import Command, CommandItem

REFERENCE_PARTS = ["flange_nut", "gear_ring", "spacer_ring", "hex_nut", "dome_nut"]


def test_catalog_is_the_reference_set():
    assert PART_TYPES == REFERENCE_PARTS
    for pt in REFERENCE_PARTS:
        s = PART_CATALOG[pt]
        assert s.korean_name and s.label_en and s.grasp_mode == "any"
        assert max(s.dims.get(k, 0) for k in s.dims if k.endswith("_r") or k == "r") <= 0.03   # fits the 8 cm gripper
    assert len(catalog_hash()) == 12


@pytest.mark.parametrize("pt", REFERENCE_PARTS)
def test_mesh_compiles_and_matches_collision_extent(pt):
    spec = PART_CATALOG[pt]
    V, F = build_part_mesh(spec, 1.0)
    assert F.min() >= 0 and F.max() < len(V)
    attrs = mesh_xml_attrs(V, F)
    assert len(attrs["vertex"]) + len(attrs["face"]) < 60_000
    xml = (f'<mujoco><asset><mesh name="m" inertia="convex" vertex="{attrs["vertex"]}" face="{attrs["face"]}"/>'
           '</asset><worldbody><body><freejoint/><geom type="mesh" mesh="m" mass="1e-8"/></body></worldbody></mujoco>')
    mujoco.MjModel.from_xml_string(xml)
    p = make_part("x", pt)
    ext = (V.max(0) - V.min(0)) / 2.0
    assert np.all(ext <= p.half_size + 1e-6)
    assert np.allclose(ext[2], p.half_size[2], atol=3e-3)


@pytest.mark.parametrize("pt", REFERENCE_PARTS)
def test_part_object_has_mesh_visual_and_primitive_collision(pt):
    p = make_part("part", pt)
    vis = [g for g in p.get_obj().iter("geom") if g.get("group") == "1"]
    col = [g for g in p.get_obj().iter("geom") if g.get("group") in (None, "0")]
    assert len(vis) == 1 and vis[0].get("type") == "mesh"
    assert vis[0].get("contype") == "0" and vis[0].get("conaffinity") == "0"
    assert vis[0].get("mesh") == p.mesh_name and vis[0].get("material") == "taska_metal"   # unprefixed (shared)
    assert col and all(g.get("type") in {"box", "cylinder", "sphere"} for g in col)
    assert set(g.get("name") for g in col) == set(p.contact_geoms)
    names = [(a.tag, a.get("name")) for a in p.asset]
    assert ("mesh", p.mesh_name) in names and ("material", "taska_metal") in names


def test_shared_mesh_assets_dedup_in_env(env):
    cmd = Command(items=[CommandItem("hex_nut", 3)], instruction_text="x")
    env.reset(seed=11, options={"command": cmd})
    m = env.env.sim.model
    mesh_names = [mujoco.mj_id2name(m._model, mujoco.mjtObj.mjOBJ_MESH, i) for i in range(m._model.nmesh)]
    assert mesh_names.count("taska_hex_nut_s1000_vis") == 1
    assert len(env.env.parts_of_type("hex_nut")) == 3


def test_icons_exist_and_are_not_flat():
    from PIL import Image

    from taska.assets.part_icons import ensure_icons

    paths = ensure_icons()
    assert set(paths) == set(REFERENCE_PARTS)
    for p in paths.values():
        a = np.asarray(Image.open(p).convert("RGBA"))
        assert a.shape[-1] == 4 and a[..., 3].mean() > 10 and a[..., 3].mean() < 245


@pytest.mark.slow
@pytest.mark.parametrize("pt", REFERENCE_PARTS)
def test_oracle_can_grasp_each_type(env, pt):
    """Each reference part is graspable/placeable by the scripted oracle at least once in 3 seeds.
    (Report failure modes; do NOT tune the scene to pass.)"""
    from taska.oracle.scripted_pick_place import ScriptedPickPlace

    oracle = ScriptedPickPlace(env, rng=np.random.default_rng(0))
    reasons = []
    for seed in range(3):
        env.reset(seed=100 + seed, options={"command": Command(items=[CommandItem(pt, 1)], instruction_text="x")})
        res = oracle.run_subtask(pt, record=False)
        env.end_subtask()
        reasons.append(res.reason)
        if res.success:
            break
    print(f"{pt}: {reasons}")
    assert "ok" in reasons, f"{pt} never grasped: {reasons}"
