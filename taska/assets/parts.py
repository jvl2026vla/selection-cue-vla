"""Part catalog: flange nut, gear ring, spacer ring, hex nut, dome nut.

Every part is a robosuite ``CompositeObject`` whose *collision* geometry is a union of
MuJoCo primitives (hexagonal prisms = three boxes rotated by 0/60/120 deg, rings and
flanges = cylinders, dome = sphere), so grasp physics is the same validated setup as
before.  The *visual* geometry is a procedurally generated mesh (holes, gear teeth,
dome) embedded inline in the MJCF (see meshes.py) and rendered in group 1.

Sizes are *simulation* sizes (~2.5x real hardware) so the Panda parallel-jaw gripper
can grasp them reliably; ``scale`` multiplies everything.
"""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
from robosuite.models.objects import CompositeObject
from robosuite.utils.mjcf_utils import array_to_string
from robosuite.utils.transform_utils import axisangle2quat, convert_quat

from taska.assets.meshes import MESH_VERSION, build_part_mesh, mesh_volume, mesh_xml_attrs

# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #

# metallic grey tones (subtle per-type differences; shape is the main cue)
_ZINC = (0.80, 0.80, 0.78, 1.0)
_DARK_STEEL = (0.42, 0.43, 0.47, 1.0)
_SILVER = (0.70, 0.71, 0.74, 1.0)
_STEEL = (0.60, 0.61, 0.65, 1.0)
_CHROME = (0.75, 0.76, 0.80, 1.0)

METAL_MATERIAL = "taska_metal"      # shared (unprefixed) MJCF material for all part meshes


@dataclass(frozen=True)
class PartSpec:
    part_type: str
    display_name: str          # singular English name used in instructions
    plural_name: str
    korean_name: str           # 한글 표기 (instruction board)
    label_en: str              # upper-case English label (instruction board)
    kind: str                  # flange_nut | gear_ring | ring | hex_nut | dome_nut
    dims: Dict[str, float]     # metres; keys starting with "n_" are counts (not scaled)
    rgba: tuple
    density: float = 2500.0    # kg/m^3 (lighter than steel on purpose: grasp stability)
    # local-frame offset (before yaw) from the body origin to the preferred grasp point
    grasp_offset: tuple = (0.0, 0.0, 0.0)
    # 'across' -> gripper closing axis must be perpendicular to the part's local x axis
    # 'any'    -> rotationally symmetric, no yaw alignment needed
    # 'rim'    -> too wide for the open fingers: one finger goes into the hole, the other outside, and the fingers
    #             pinch the wall between them (closing axis radial; ``rim_grasp_point``)
    grasp_mode: str = "any"
    grasp_depth: float = 0.0   # 'rim': grip site this far below the part top [m]


PART_CATALOG: Dict[str, PartSpec] = {
    "flange_nut": PartSpec(
        part_type="flange_nut", display_name="flange nut", plural_name="flange nuts",
        korean_name="플랜지 너트", label_en="FLANGE NUT", kind="flange_nut",
        dims=dict(hex_r=0.017, hex_h=0.014, flange_r=0.024, flange_t=0.004, hole_r=0.008),
        rgba=_ZINC,
    ),
    "gear_ring": PartSpec(
        part_type="gear_ring", display_name="gear ring", plural_name="gear rings",
        korean_name="기어 링", label_en="GEAR RING", kind="gear_ring",
        dims=dict(tip_r=0.024, root_r=0.020, hole_r=0.012, h=0.012, n_teeth=14),
        rgba=_DARK_STEEL,
    ),
    "spacer_ring": PartSpec(
        part_type="spacer_ring", display_name="spacer ring", plural_name="spacer rings",
        korean_name="스페이서 링", label_en="SPACER RING", kind="ring",
        dims=dict(out_r=0.021, in_r=0.014, h=0.010),
        rgba=_SILVER,
    ),
    "hex_nut": PartSpec(
        part_type="hex_nut", display_name="hex nut", plural_name="hex nuts",
        korean_name="육각 너트", label_en="HEX NUT", kind="hex_nut",
        dims=dict(r=0.020, h=0.016, hole_r=0.009),
        rgba=_STEEL,
    ),
    "dome_nut": PartSpec(
        part_type="dome_nut", display_name="dome nut", plural_name="dome nuts",
        korean_name="돔 너트", label_en="DOME NUT", kind="dome_nut",
        dims=dict(hex_r=0.018, hex_h=0.012, dome_r=0.013),
        rgba=_CHROME, grasp_offset=(0.0, 0.0, -0.003),
    ),
}

PART_TYPES: List[str] = list(PART_CATALOG.keys())
SIM_CATALOG: Dict[str, PartSpec] = dict(PART_CATALOG)

# Competition parts (spec received 2026-10-08): 3D-printed FDM/PLA, grey, at most 300 g, every type listed as outer
# diameter 100 mm, thickness 50 mm, hole diameter 50 mm.  The outer diameter is taken as the bounding diameter (hex
# corners, gear tips, flange rim), so every type fits the 100 x 100 x 50 mm envelope with a 50 mm through hole and
# the types differ by their outer shape only.  Too wide for the Panda's 78.5 mm opening -> 'rim' grasps.
# The density is an infill-like effective value: a solid PLA spacer ring (1.24 g/cm^3) would weigh 365 g.
_PLA_GREY = (0.60, 0.60, 0.60, 1.0)
_PLA_DENSITY = 900.0
COMP_CATALOG: Dict[str, PartSpec] = {
    "flange_nut": PartSpec(
        part_type="flange_nut", display_name="flange nut", plural_name="flange nuts",
        korean_name="플랜지 너트", label_en="FLANGE NUT", kind="flange_tube",
        dims=dict(hex_r=0.046, flange_r=0.050, flange_t=0.008, h=0.050, hole_r=0.025),
        rgba=_PLA_GREY, density=_PLA_DENSITY, grasp_mode="rim", grasp_depth=0.012,
    ),
    "gear_ring": PartSpec(
        part_type="gear_ring", display_name="gear ring", plural_name="gear rings",
        korean_name="기어 링", label_en="GEAR RING", kind="gear_tube",
        dims=dict(tip_r=0.050, root_r=0.044, hole_r=0.025, h=0.050, n_teeth=14),
        rgba=_PLA_GREY, density=_PLA_DENSITY, grasp_mode="rim", grasp_depth=0.012,
    ),
    "spacer_ring": PartSpec(
        part_type="spacer_ring", display_name="spacer ring", plural_name="spacer rings",
        korean_name="스페이서 링", label_en="SPACER RING", kind="ring_tube",
        dims=dict(out_r=0.050, in_r=0.025, h=0.050),
        rgba=_PLA_GREY, density=_PLA_DENSITY, grasp_mode="rim", grasp_depth=0.012,
    ),
    "hex_nut": PartSpec(
        part_type="hex_nut", display_name="hex nut", plural_name="hex nuts",
        korean_name="육각 너트", label_en="HEX NUT", kind="hex_tube",
        dims=dict(r=0.050, h=0.050, hole_r=0.025),
        rgba=_PLA_GREY, density=_PLA_DENSITY, grasp_mode="rim", grasp_depth=0.012,
    ),
    # hex body below, a spherical dome from the hex flats up to the 50 mm hole at the top; the dome wall thins to
    # nothing at the top, so the rim grasp holds the hex body
    "dome_nut": PartSpec(
        part_type="dome_nut", display_name="dome nut", plural_name="dome nuts",
        korean_name="돔 너트", label_en="DOME NUT", kind="dome_tube",
        dims=dict(hex_r=0.050, hex_h=0.025, h=0.050, hole_r=0.025),
        rgba=_PLA_GREY, density=_PLA_DENSITY, grasp_mode="rim", grasp_depth=0.032,
    ),
}
CATALOGS = {"sim": SIM_CATALOG, "comp": COMP_CATALOG}
_active_catalog = ["sim"]


def use_catalog(name: str) -> None:
    """Switch the part catalog for the whole process (``parts.catalog``): PART_CATALOG is updated in place so
    every module that imported it sees the new specs.  Called by TaskAEnv before it builds any part."""
    if name not in CATALOGS:
        raise KeyError(f"parts.catalog must be one of {list(CATALOGS)}, got {name!r}")
    if _active_catalog[0] != name:
        PART_CATALOG.clear()
        PART_CATALOG.update(CATALOGS[name])
        _active_catalog[0] = name


def active_catalog() -> str:
    return _active_catalog[0]


def catalog_hash() -> str:
    """Stable hash of the catalog + mesh generator version (icon cache key)."""
    payload = json.dumps({k: asdict(v) for k, v in PART_CATALOG.items()}, sort_keys=True)
    payload += f"|mesh{MESH_VERSION}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Collision primitives
# --------------------------------------------------------------------------- #

def _zquat(angle: float) -> np.ndarray:
    """(w,x,y,z) quaternion for a rotation about z."""
    return convert_quat(axisangle2quat(np.array([0.0, 0.0, angle])), to="wxyz")


def _xquat(angle: float) -> np.ndarray:
    return convert_quat(axisangle2quat(np.array([angle, 0.0, 0.0])), to="wxyz")


def _hex_prism_boxes(circumradius: float, half_height: float, axis: str):
    """Three boxes whose union is a hexagonal prism (flats at +-apothem along x for axis='z').

    axis='z': prism axis along z, boxes rotated about z.
    axis='x': prism axis along x, boxes rotated about x.
    """
    a = circumradius * np.cos(np.pi / 6)   # apothem
    b = circumradius / 2.0
    sizes, quats = [], []
    for k in range(3):
        ang = k * np.pi / 3
        if axis == "z":
            sizes.append((a, b, half_height))
            quats.append(_zquat(ang))
        else:
            sizes.append((half_height, a, b))
            quats.append(_xquat(ang))
    return sizes, quats


@dataclass
class _GeomList:
    types: List[str] = field(default_factory=list)
    sizes: List[tuple] = field(default_factory=list)
    locs: List[tuple] = field(default_factory=list)
    quats: List[Optional[np.ndarray]] = field(default_factory=list)
    names: List[str] = field(default_factory=list)

    def add(self, gtype, size, loc, quat=None, name=None):
        self.types.append(gtype)
        self.sizes.append(tuple(float(s) for s in size))
        self.locs.append(tuple(float(l) for l in loc))
        self.quats.append(quat)
        self.names.append(name or f"g{len(self.names)}")


def scaled_dims(spec: PartSpec, s: float) -> Dict[str, float]:
    return {k: (v * s if not k.startswith("n_") else v) for k, v in spec.dims.items()}


TUBE_KINDS = ("hex_tube", "ring_tube", "gear_tube", "flange_tube", "dome_tube")
TUBE_SEGMENTS = 16
DOME_LAYERS = 3


def dome_profile(d: Dict[str, float]):
    """dome_tube: (zc, R) of the sphere through (hex apothem, hex_h) and (hole_r, h), z from the part bottom."""
    a, z0, r1, z1 = d["hex_r"] * np.cos(np.pi / 6), d["hex_h"], d["hole_r"], d["h"]
    zc = (r1 ** 2 + z1 ** 2 - a ** 2 - z0 ** 2) / (2 * (z1 - z0))
    return zc, float(np.sqrt(a ** 2 + (z0 - zc) ** 2))


def tube_layers(spec: PartSpec, s: float = 1.0):
    """Collision layers of a tube part from the bottom: (z0, z1, outer radius, hexagonal).  Hexagonal layers use the
    radius as circumradius; the dome is cut into DOME_LAYERS rings at the profile radius of each layer's middle;
    gear teeth are not modelled (mean of tip and root radius, as for the sim gear ring)."""
    d = scaled_dims(spec, s)
    H = d["h"]
    k = spec.kind
    if k == "hex_tube":
        return [(0.0, H, d["r"], True)]
    if k == "ring_tube":
        return [(0.0, H, d["out_r"], False)]
    if k == "gear_tube":
        return [(0.0, H, 0.5 * (d["tip_r"] + d["root_r"]), False)]
    if k == "flange_tube":
        return [(0.0, d["flange_t"], d["flange_r"], False), (d["flange_t"], H, d["hex_r"], True)]
    if k == "dome_tube":
        zc, R = dome_profile(d)
        out = [(0.0, d["hex_h"], d["hex_r"], True)]
        zs = np.linspace(d["hex_h"], H, DOME_LAYERS + 1)
        for z0, z1 in zip(zs[:-1], zs[1:]):
            zm = (z0 + z1) / 2
            out.append((float(z0), float(z1), float(np.sqrt(R ** 2 - (zm - zc) ** 2)), False))
        return out
    raise ValueError(f"not a tube kind: {k}")


def outer_radius(spec: PartSpec, theta: float, z: float, s: float = 1.0) -> float:
    """Distance from the axis to the outside surface of a tube part at local angle ``theta`` (0 = a hex flat /
    local +x) and height ``z`` above the part bottom, from its collision layers."""
    for z0, z1, r, hexagonal in tube_layers(spec, s):
        if z0 - 1e-9 <= z <= z1 + 1e-9:
            if hexagonal:
                a = r * np.cos(np.pi / 6)
                return float(a / np.cos(((theta + np.pi / 6) % (np.pi / 3)) - np.pi / 6))
            return float(r)
    raise ValueError(f"z = {z} outside the part")


def rim_grasp_local(spec: PartSpec, theta: float, s: float = 1.0) -> np.ndarray:
    """'rim' grasp point in the part frame (origin = bounding-box centre) for the outer finger on the side at local
    angle ``theta``: the middle of the wall at the grasp height (``grasp_depth`` below the top)."""
    d = scaled_dims(spec, s)
    H, r_in = d["h"], d.get("hole_r", d.get("in_r"))
    z = H - spec.grasp_depth * s
    r_mid = 0.5 * (r_in + outer_radius(spec, theta, z, s))
    return np.array([r_mid * np.cos(theta), r_mid * np.sin(theta), z - H / 2])


def _build_geoms(spec: PartSpec, s: float):
    """Return (collision geoms, total_half_size, grasp_offset) for a part spec at scale s.

    Geom locations are relative to the bounding-box centre (= body origin)."""
    d = scaled_dims(spec, s)
    g = _GeomList()

    if spec.kind == "hex_nut":
        half = (d["r"], d["r"], d["h"] / 2)
        sizes, quats = _hex_prism_boxes(d["r"], d["h"] / 2, axis="z")
        for i, (sz, q) in enumerate(zip(sizes, quats)):
            g.add("box", sz, (0, 0, 0), q, f"hex{i}")

    elif spec.kind == "ring":
        half = (d["out_r"], d["out_r"], d["h"] / 2)
        g.add("cylinder", (d["out_r"], d["h"] / 2), (0, 0, 0), None, "ring")

    elif spec.kind == "gear_ring":
        r_col = 0.5 * (d["tip_r"] + d["root_r"])      # mean radius of the toothed rim
        half = (d["tip_r"], d["tip_r"], d["h"] / 2)
        g.add("cylinder", (r_col, d["h"] / 2), (0, 0, 0), None, "rim")

    elif spec.kind == "flange_nut":
        H = d["hex_h"] + d["flange_t"]
        half = (d["flange_r"], d["flange_r"], H / 2)
        z_hex = H / 2 - d["hex_h"] / 2
        z_fl = -H / 2 + d["flange_t"] / 2
        sizes, quats = _hex_prism_boxes(d["hex_r"], d["hex_h"] / 2, axis="z")
        for i, (sz, q) in enumerate(zip(sizes, quats)):
            g.add("box", sz, (0, 0, z_hex), q, f"hex{i}")
        g.add("cylinder", (d["flange_r"], d["flange_t"] / 2), (0, 0, z_fl), None, "flange")

    elif spec.kind == "dome_nut":
        H = d["hex_h"] + d["dome_r"]
        half = (d["hex_r"], d["hex_r"], H / 2)
        z_hex = -H / 2 + d["hex_h"] / 2
        z_dome = -H / 2 + d["hex_h"]
        sizes, quats = _hex_prism_boxes(d["hex_r"], d["hex_h"] / 2, axis="z")
        for i, (sz, q) in enumerate(zip(sizes, quats)):
            g.add("box", sz, (0, 0, z_hex), q, f"hex{i}")
        g.add("sphere", (d["dome_r"],), (0, 0, z_dome), None, "dome")

    elif spec.kind in TUBE_KINDS:
        # parts with a through hole the fingers can enter: every layer is a ring of boxes around the hole
        H, r_in = d["h"], d["hole_r"] if "hole_r" in d else d["in_r"]
        r_bound = d.get("tip_r", max(r for _, _, r, _ in tube_layers(spec, s)))   # gear teeth count for the footprint
        half = (r_bound, r_bound, H / 2)
        for k, (z0, z1, r_out, hexagonal) in enumerate(tube_layers(spec, s)):
            zc, hz = (z0 + z1) / 2 - H / 2, (z1 - z0) / 2
            if hexagonal:     # one box per flat: exact hexagonal outside, hexagonal hole of apothem r_in
                a = r_out * np.cos(np.pi / 6)
                for i in range(6):
                    ang = i * np.pi / 3
                    rc = (a + r_in) / 2
                    g.add("box", ((a - r_in) / 2, r_out / 2, hz), (rc * np.cos(ang), rc * np.sin(ang), zc),
                          _zquat(ang), f"l{k}h{i}")
            else:             # TUBE_SEGMENTS boxes whose outer corners lie on the circle r_out
                n = TUBE_SEGMENTS
                a, w = r_out * np.cos(np.pi / n), r_out * np.sin(np.pi / n)
                for i in range(n):
                    ang = (i + 0.5) * 2 * np.pi / n
                    rc = (a + r_in) / 2
                    g.add("box", ((a - r_in) / 2, w, hz), (rc * np.cos(ang), rc * np.sin(ang), zc),
                          _zquat(ang), f"l{k}c{i}")

    else:
        raise ValueError(f"unknown part kind {spec.kind}")

    grasp = tuple(float(v) * s for v in spec.grasp_offset)
    return g, half, grasp


# --------------------------------------------------------------------------- #
# Object
# --------------------------------------------------------------------------- #

class PartObject(CompositeObject):
    """A single part instance.

    Attributes:
        part_type: catalog key
        spec: PartSpec
        grasp_offset_local: (3,) offset from body origin to grasp point, local frame
        scale: applied scale
        half_size: (3,) bounding-box half size

    With ``visual_mesh=True`` (default) the primitives are collision-only (group 0, hidden
    by robosuite's renderer) and a shared inline mesh asset provides the appearance.
    """

    def __init__(self, name: str, part_type: str, scale: float = 1.0,
                 friction=(1.0, 0.005, 0.0001), density: Optional[float] = None,
                 visual_mesh: bool = True):
        spec = PART_CATALOG[part_type]
        geoms, half, grasp = _build_geoms(spec, scale)
        self.part_type = part_type
        self.spec = spec
        self.scale = scale
        self.visual_mesh = bool(visual_mesh)
        self.grasp_offset_local = np.array(grasp)
        self.half_size = np.array(half)
        self.mesh_name = f"taska_{part_type}_{spec.kind}_s{int(round(scale * 1000))}_vis"
        self._shared_names = {self.mesh_name, METAL_MATERIAL}
        n = len(geoms.types)
        density = float(density if density is not None else spec.density)
        if spec.kind in TUBE_KINDS:
            # the boxes of a tube overlap near the hole and MuJoCo counts overlaps twice: scale the density so the
            # mass is the part's true volume (from the closed visual mesh) times the catalog density
            boxes = sum(8.0 * sx * sy * sz for (sx, sy, sz) in geoms.sizes)
            density *= mesh_volume(*build_part_mesh(spec, scale)) / boxes
        super().__init__(
            name=name,
            total_size=list(half),
            geom_types=geoms.types,
            geom_sizes=geoms.sizes,
            geom_locations=geoms.locs,
            geom_quats=geoms.quats,
            geom_names=geoms.names,
            geom_rgbas=[spec.rgba] * n,
            geom_frictions=[friction] * n,
            rgba=spec.rgba,
            density=density,
            solref=(0.01, 1.0),
            solimp=(0.95, 0.99, 0.001),
            locations_relative_to_center=True,
            joints="default",
            obj_types="collision" if self.visual_mesh else "all",
        )
        if self.visual_mesh:
            V, F = build_part_mesh(spec, scale)
            self.asset.append(ET.Element("mesh", {"name": self.mesh_name, "inertia": "convex",
                                                  **mesh_xml_attrs(V, F)}))
            matte = spec.kind in TUBE_KINDS      # printed PLA, not metal
            self.asset.append(ET.Element("material", {"name": METAL_MATERIAL, "specular": "0.15" if matte else "0.9",
                                                      "shininess": "0.1" if matte else "0.6", "reflectance": "0"}))

    # robosuite hooks -------------------------------------------------------------
    def _get_object_subtree(self):
        obj = super()._get_object_subtree()
        if self.visual_mesh:
            obj.append(ET.Element("geom", {
                "name": "vis_mesh", "type": "mesh", "mesh": self.mesh_name, "material": METAL_MATERIAL,
                "group": "1", "contype": "0", "conaffinity": "0", "mass": "1e-8",
                "rgba": array_to_string(np.array(self.spec.rgba)),
            }))
        return obj

    def exclude_from_prefixing(self, inp):
        # shared mesh / material assets keep their names so merge_assets dedups them
        if isinstance(inp, str) and inp in self._shared_names:
            return True
        return super().exclude_from_prefixing(inp)

    @property
    def horizontal_radius(self):
        # CompositeObject uses norm of xy half-size; keep that (conservative) behaviour
        return float(np.linalg.norm(self.half_size[:2]))


def make_part(name: str, part_type: str, scale: float = 1.0, **kw) -> PartObject:
    if part_type not in PART_CATALOG:
        raise KeyError(f"unknown part_type '{part_type}', known: {PART_TYPES}")
    return PartObject(name=name, part_type=part_type, scale=scale, **kw)


def display_name(part_type: str, plural: bool = False) -> str:
    spec = PART_CATALOG[part_type]
    return spec.plural_name if plural else spec.display_name


def korean_name(part_type: str) -> str:
    return PART_CATALOG[part_type].korean_name


def board_label(part_type: str, korean: bool = True) -> str:
    """Row label as shown on the instruction board, e.g. '플랜지 너트 (FLANGE NUT)'."""
    spec = PART_CATALOG[part_type]
    return f"{spec.korean_name} ({spec.label_en})" if korean else spec.label_en
