"""Procedural visual meshes for the part catalog (numpy only).

The meshes are embedded inline in the MJCF as ``<mesh name=".." vertex=".." face=".."/>``
(supported by MuJoCo >= 2.3, verified on 3.8.1), so no mesh files are written to disk.
They are *visual only*: collision geometry stays with MuJoCo primitives (see parts.py).

Conventions
    * All outlines are (n, 2) arrays, counter-clockwise when seen from +z.
    * Faces are triangles with outward normals (right-hand rule).
    * Vertices are in the part body frame (bounding-box centre = origin); MuJoCo
      re-centres meshes internally and compensates the geom pose.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

MESH_VERSION = 1

VF = Tuple[np.ndarray, np.ndarray]


# --------------------------------------------------------------------------- outlines
def circle(r: float, n: int, phase: float = 0.0) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + phase
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def hexagon(circumradius: float, per_edge: int = 8) -> np.ndarray:
    """Regular hexagon with flats at x = +-apothem (same orientation as ``_hex_prism_boxes``),
    each edge sampled with ``per_edge`` points -> 6 * per_edge points, CCW."""
    corners = circle(circumradius, 6, phase=np.pi / 6)
    pts = []
    for k in range(6):
        a, b = corners[k], corners[(k + 1) % 6]
        for t in np.linspace(0.0, 1.0, per_edge, endpoint=False):
            pts.append(a + (b - a) * t)
    return np.asarray(pts)


def gear_outline(r_tip: float, r_root: float, n_teeth: int,
                 tip_frac: float = 0.35, root_frac: float = 0.35) -> np.ndarray:
    """Spur-gear silhouette with trapezoidal teeth: 4 points per tooth, CCW."""
    assert root_frac + tip_frac < 1.0
    pts = []
    pitch = 2.0 * np.pi / n_teeth
    for k in range(n_teeth):
        a0 = k * pitch
        # root segment [a0, a0 + root_frac*pitch], tip segment centred in the remaining span
        c = a0 + root_frac * pitch + (1.0 - root_frac) * pitch / 2.0
        pts.append((r_root, a0))
        pts.append((r_root, a0 + root_frac * pitch))
        pts.append((r_tip, c - tip_frac * pitch / 2.0))
        pts.append((r_tip, c + tip_frac * pitch / 2.0))
    return np.array([(r * np.cos(a), r * np.sin(a)) for r, a in pts])


# --------------------------------------------------------------------------- solids
def extrude(outer: np.ndarray, z0: float, z1: float, inner: Optional[np.ndarray] = None) -> VF:
    """Extrude a CCW outline from z0 to z1.  With ``inner`` (same point count, CCW, strictly
    inside) the result is a tube with annular caps; otherwise caps are triangle fans."""
    n = len(outer)
    ob = np.column_stack([outer, np.full(n, z0)])
    ot = np.column_stack([outer, np.full(n, z1)])
    faces = []
    if inner is not None:
        assert len(inner) == n, "inner outline must have the same number of points as outer"
        ib = np.column_stack([inner, np.full(n, z0)])
        it = np.column_stack([inner, np.full(n, z1)])
        V = np.vstack([ob, ot, ib, it])
        OB, OT, IB, IT = 0, n, 2 * n, 3 * n
        for i in range(n):
            j = (i + 1) % n
            faces += [(OB + i, OB + j, OT + j), (OB + i, OT + j, OT + i)]          # outer wall
            faces += [(IB + i, IT + j, IB + j), (IB + i, IT + i, IT + j)]          # inner wall (reversed)
            faces += [(OT + i, OT + j, IT + j), (OT + i, IT + j, IT + i)]          # top annulus
            faces += [(OB + i, IB + j, OB + j), (OB + i, IB + i, IB + j)]          # bottom annulus (reversed)
    else:
        cb = np.array([[0.0, 0.0, z0]])
        ct = np.array([[0.0, 0.0, z1]])
        V = np.vstack([ob, ot, cb, ct])
        OB, OT, CB, CT = 0, n, 2 * n, 2 * n + 1
        for i in range(n):
            j = (i + 1) % n
            faces += [(OB + i, OB + j, OT + j), (OB + i, OT + j, OT + i)]
            faces += [(OT + i, OT + j, CT)]
            faces += [(OB + i, CB, OB + j)]
    return V, np.asarray(faces, dtype=np.int64)


def hemisphere(r: float, z0: float, n_lon: int = 48, n_lat: int = 10) -> VF:
    """Upper hemisphere of radius r whose base circle lies at z0 (base left open)."""
    rings = []
    for k in range(n_lat):
        phi = (k / n_lat) * (np.pi / 2)
        rings.append(np.column_stack([circle(r * np.cos(phi), n_lon), np.full(n_lon, z0 + r * np.sin(phi))]))
    V = np.vstack(rings + [np.array([[0.0, 0.0, z0 + r]])])
    apex = n_lat * n_lon
    faces = []
    for k in range(n_lat - 1):
        A, B = k * n_lon, (k + 1) * n_lon
        for i in range(n_lon):
            j = (i + 1) % n_lon
            faces += [(A + i, A + j, B + j), (A + i, B + j, B + i)]
    A = (n_lat - 1) * n_lon
    for i in range(n_lon):
        j = (i + 1) % n_lon
        faces.append((A + i, A + j, apex))
    return V, np.asarray(faces, dtype=np.int64)


def lathe(profile: np.ndarray, r_in: float, n: int = 48) -> VF:
    """Solid of revolution with a through hole: ``profile`` (m, 2) of (r, z) points along the outside from the
    bottom up (z increasing), the hole a cylinder of radius ``r_in`` between the lowest and highest z; flat annular
    bottom and top (the top annulus is empty when the profile ends at r_in)."""
    m = len(profile)
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    cs, sn = np.cos(a), np.sin(a)
    z0, z1 = float(profile[0, 1]), float(profile[-1, 1])
    rings = [np.column_stack([r * cs, r * sn, np.full(n, z)]) for r, z in profile]
    rings += [np.column_stack([r_in * cs, r_in * sn, np.full(n, z1)]),
              np.column_stack([r_in * cs, r_in * sn, np.full(n, z0)])]
    V = np.vstack(rings)
    faces = []
    loop = list(range(m)) + [m, m + 1, 0]      # outside up, top annulus in, hole down, bottom annulus out
    for k in range(len(loop) - 1):
        A, B = loop[k] * n, loop[k + 1] * n
        for i in range(n):
            j = (i + 1) % n
            faces += [(A + i, A + j, B + j), (A + i, B + j, B + i)]
    return V, np.asarray(faces, dtype=np.int64)


def mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    """Enclosed volume of a closed, outward-oriented triangle mesh (divergence theorem)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def merge(*parts: VF) -> VF:
    vs, fs, off = [], [], 0
    for V, F in parts:
        vs.append(V)
        fs.append(F + off)
        off += len(V)
    return np.vstack(vs), np.vstack(fs)


# --------------------------------------------------------------------------- catalog dispatch
def build_part_mesh(spec, scale: float = 1.0) -> VF:
    """Visual mesh for a ``PartSpec`` in the same body frame as its collision primitives."""
    d = {k: (v * scale if not k.startswith("n_") else v) for k, v in spec.dims.items()}
    eps = 0.0002 * scale   # overlap so stacked solids do not z-fight on shared faces
    kind = spec.kind
    if kind == "hex_nut":
        h = d["h"]
        return extrude(hexagon(d["r"], 8), -h / 2, h / 2, inner=circle(d["hole_r"], 48, phase=np.pi / 6))
    if kind == "ring":
        h = d["h"]
        return extrude(circle(d["out_r"], 48), -h / 2, h / 2, inner=circle(d["in_r"], 48))
    if kind == "gear_ring":
        h, n = d["h"], int(d["n_teeth"])
        outline = gear_outline(d["tip_r"], d["root_r"], n)
        return extrude(outline, -h / 2, h / 2, inner=circle(d["hole_r"], 4 * n))
    if kind == "flange_nut":
        H = d["hex_h"] + d["flange_t"]
        zb = -H / 2
        flange = extrude(circle(d["flange_r"], 48), zb, zb + d["flange_t"], inner=circle(d["hole_r"], 48))
        hexp = extrude(hexagon(d["hex_r"], 8), zb + d["flange_t"] - eps, zb + H,
                       inner=circle(d["hole_r"], 48, phase=np.pi / 6))
        return merge(flange, hexp)
    if kind == "dome_nut":
        H = d["hex_h"] + d["dome_r"]
        zb = -H / 2
        hexp = extrude(hexagon(d["hex_r"], 8), zb, zb + d["hex_h"])
        dome = hemisphere(d["dome_r"], zb + d["hex_h"] - eps, 48, 10)
        return merge(hexp, dome)
    # competition tube parts (parts.COMP_CATALOG): the hole goes through, origin at the bounding-box centre
    if kind in ("hex_tube", "ring_tube", "gear_tube", "flange_tube", "dome_tube"):
        H = d["h"]
        r_in = d.get("hole_r", d.get("in_r"))
        hole = lambda n, phase=0.0: circle(r_in, n, phase)
        if kind == "hex_tube":
            return extrude(hexagon(d["r"], 8), -H / 2, H / 2, inner=hole(48, np.pi / 6))
        if kind == "ring_tube":
            return extrude(circle(d["out_r"], 64), -H / 2, H / 2, inner=hole(64))
        if kind == "gear_tube":
            n = int(d["n_teeth"])
            return extrude(gear_outline(d["tip_r"], d["root_r"], n), -H / 2, H / 2, inner=hole(4 * n))
        if kind == "flange_tube":
            ft = d["flange_t"]
            flange = extrude(circle(d["flange_r"], 64), -H / 2, -H / 2 + ft, inner=hole(64))
            hexp = extrude(hexagon(d["hex_r"], 8), -H / 2 + ft - eps, H / 2, inner=hole(48, np.pi / 6))
            return merge(flange, hexp)
        # dome_tube: hex body with the hole, then the dome profile from the hex flats up to the hole
        hh = d["hex_h"]
        hexp = extrude(hexagon(d["hex_r"], 8), -H / 2, -H / 2 + hh, inner=hole(48, np.pi / 6))
        a = d["hex_r"] * np.cos(np.pi / 6)
        zc = (r_in ** 2 + H ** 2 - a ** 2 - hh ** 2) / (2 * (H - hh))
        R = np.sqrt(a ** 2 + (hh - zc) ** 2)
        zs = np.linspace(hh - eps, H, 12)
        prof = np.column_stack([np.sqrt(np.maximum(R ** 2 - (zs - zc) ** 2, r_in ** 2)), zs - H / 2])
        prof[-1, 0] = r_in
        return merge(hexp, lathe(prof, r_in, 48))
    raise ValueError(f"unknown mesh kind {kind}")


def mesh_xml_attrs(V: np.ndarray, F: np.ndarray, precision: int = 5) -> dict:
    fmt = f"{{:.{precision}f}}"
    return {
        "vertex": " ".join(fmt.format(float(c)) for c in np.asarray(V).ravel()),
        "face": " ".join(str(int(i)) for i in np.asarray(F).ravel()),
    }


def mesh_stats(V: np.ndarray, F: np.ndarray) -> dict:
    return dict(n_vertices=int(len(V)), n_faces=int(len(F)),
                xml_bytes=len(mesh_xml_attrs(V, F)["vertex"]) + len(mesh_xml_attrs(V, F)["face"]))
