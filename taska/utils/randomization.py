"""Deterministic, overlap-free part placement (spec §6.3).

Rejection sampling with axis-aligned bounding boxes of the *yaw-rotated* part footprint,
which packs elongated parts (bolts) far better than robosuite's circular-radius check.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def rotated_aabb_half(half_xy: Sequence[float], yaw: float) -> np.ndarray:
    hx, hy = float(half_xy[0]), float(half_xy[1])
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return np.array([hx * c + hy * s, hx * s + hy * c])


def sample_placements(
    parts: Sequence,
    region_low: Sequence[float],
    region_high: Sequence[float],
    floor_z: float,
    rng: np.random.Generator,
    random_yaw: bool = True,
    gap: float = 0.008,
    z_offset: float = 0.003,
    max_tries: int = 4000,
    footprint: str = "aabb",
) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Return {part.name: (pos(3,), quat_wxyz(4,))} or None if it cannot place all parts.

    ``parts`` need ``.name`` and ``.half_size`` (3,).  Larger parts are placed first.  ``footprint``: aabb (the
    yaw-rotated bounding box, the original scenes) | circle (radius max(half_size[:2]); round and hexagonal parts
    whose rotated boxes would waste most of a small box)
    """
    if footprint == "circle":
        return _sample_circles(parts, region_low, region_high, floor_z, rng, random_yaw, gap, z_offset, max_tries)
    order = sorted(parts, key=lambda p: -float(np.prod(p.half_size[:2])))
    low = np.asarray(region_low, dtype=float)
    high = np.asarray(region_high, dtype=float)
    placed: List[Tuple[np.ndarray, np.ndarray]] = []   # (center_xy, aabb_half_xy)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for p in order:
        ok = False
        for _ in range(max_tries):
            yaw = float(rng.uniform(0.0, 2 * np.pi)) if random_yaw else 0.0
            ah = rotated_aabb_half(p.half_size[:2], yaw) + gap / 2
            lo, hi = low + ah, high - ah
            if np.any(hi < lo):
                break
            xy = rng.uniform(lo, hi)
            overlaps = any(bool(np.all(np.abs(xy - c) < (ah + oh))) for c, oh in placed)
            if not overlaps:
                placed.append((xy, ah))
                pos = np.array([xy[0], xy[1], floor_z + float(p.half_size[2]) + z_offset])
                quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
                out[p.name] = (pos, quat)
                ok = True
                break
        if not ok:
            return None
    return out


# --------------------------------------------------------------------------- #
# Training-data scene variety (randomization.scene_mix): dense scatter and jittered grid
# --------------------------------------------------------------------------- #
# Parts are round or hexagonal, so a circle of the footprint half size is an exact overlap test (the AABB test
# above grows by up to sqrt(2) with the yaw and packs a dense box badly).  Positions are relative to the box
# floor centre; ``half`` is the half extent of the region that part centres + radius must stay inside.

def _fits(xy, r, half, placed, gap) -> bool:
    if np.any(np.abs(xy) + r > half):
        return False
    return all(np.linalg.norm(xy - c) >= r + rc + gap for c, rc in placed)


def sample_scatter(
    parts: Sequence[Tuple[str, float]],
    half: Sequence[float],
    rng: np.random.Generator,
    gap: float = 0.008,
    anchors: Optional[Dict[str, str]] = None,
    neighbor_reach: float = 0.03,
    max_tries: int = 400,
) -> Dict[str, Tuple[np.ndarray, float]]:
    """Uniform overlap-free scatter, in the given order.  ``parts`` = (name, radius); ``anchors`` maps a part to an
    earlier one it should lie next to (centre gap at most ``neighbor_reach`` beyond touching; anywhere if that
    fails).  A part that finds no room is left out: returns {name: (xy (2,), yaw)} for the parts that fit."""
    half = np.asarray(half, dtype=float)
    anchors = anchors or {}
    placed: List[Tuple[np.ndarray, float]] = []
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    radius = dict(parts)
    for name, r in parts:
        a = anchors.get(name)
        xy = None
        if a in out:
            ra = radius[a]
            for _ in range(max_tries // 4):
                ang = rng.uniform(0.0, 2 * np.pi)
                d = ra + r + gap + rng.uniform(0.0, neighbor_reach)
                cand = out[a][0] + d * np.array([np.cos(ang), np.sin(ang)])
                if _fits(cand, r, half, placed, gap):
                    xy = cand
                    break
        if xy is None:
            for _ in range(max_tries):
                cand = rng.uniform(-(half - r), half - r)
                if _fits(cand, r, half, placed, gap):
                    xy = cand
                    break
        if xy is None:
            continue
        placed.append((xy, r))
        out[name] = (xy, float(rng.uniform(0.0, 2 * np.pi)))
    return out


def grid_cells(half: Sequence[float], lines: int, cells: int, r_max: float) -> List[np.ndarray]:
    """Cell centres of a ``lines`` (constant y) x ``cells`` (along x) grid spanning the region, centres kept
    ``r_max`` inside it; row-major (line j, cell i)."""
    hx, hy = float(half[0]) - r_max, float(half[1]) - r_max
    xs = np.linspace(-hx, hx, cells)
    ys = np.linspace(-hy, hy, lines)
    return [np.array([x, y]) for y in ys for x in xs]


def sample_grid(
    parts: Sequence[Tuple[str, float]],
    half: Sequence[float],
    lines: int,
    cells: int,
    rng: np.random.Generator,
    anchors: Optional[Dict[str, str]] = None,
    min_gap: float = 0.004,
) -> Dict[str, Tuple[np.ndarray, float]]:
    """Jittered grid: every part gets its own cell (``anchors``: a cell next to the anchor's, along a line or
    across lines, when one is free), then moves randomly inside its cell without reaching a neighbour cell's
    part, random yaw.  Parts beyond the cell count are left out."""
    anchors = anchors or {}
    r_max = max(r for _, r in parts)
    centres = grid_cells(half, lines, cells, r_max)
    pitch = np.array([
        (centres[1][0] - centres[0][0]) if cells > 1 else 2 * float(half[0]),
        (centres[cells][1] - centres[0][1]) if lines > 1 else 2 * float(half[1]),
    ])
    free = list(rng.permutation(len(centres)))
    cell_of: Dict[str, int] = {}
    for name, r in parts:
        if not free:
            break
        k = None
        a = anchors.get(name)
        if a in cell_of:
            j, i = divmod(cell_of[a], cells)
            nb = [(j + dj) * cells + (i + di) for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0))
                  if 0 <= j + dj < lines and 0 <= i + di < cells]
            nb = [c for c in nb if c in free]
            if nb:
                k = nb[int(rng.integers(len(nb)))]
        if k is None:
            k = free[0]
        free.remove(k)
        cell_of[name] = k
    radius = dict(parts)
    out = {}
    for name, k in cell_of.items():
        jit = np.maximum(pitch / 2 - radius[name] - min_gap / 2, 0.0)
        xy = centres[k] + rng.uniform(-jit, jit)
        xy = np.clip(xy, -(np.asarray(half) - radius[name]), np.asarray(half) - radius[name])
        out[name] = (xy, float(rng.uniform(0.0, 2 * np.pi)))
    return out


def _sample_circles(parts, region_low, region_high, floor_z, rng, random_yaw, gap, z_offset, max_tries):
    order = sorted(parts, key=lambda p: -float(max(p.half_size[:2])))
    low, high = np.asarray(region_low, dtype=float), np.asarray(region_high, dtype=float)
    placed: List[Tuple[np.ndarray, float]] = []
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for p in order:
        r = float(max(p.half_size[:2]))
        lo, hi = low + r, high - r
        if np.any(hi < lo):
            return None
        for _ in range(max_tries):
            xy = rng.uniform(lo, hi)
            if all(np.linalg.norm(xy - c) >= r + rc + gap for c, rc in placed):
                break
        else:
            return None
        yaw = float(rng.uniform(0.0, 2 * np.pi)) if random_yaw else 0.0
        placed.append((xy, r))
        out[p.name] = (np.array([xy[0], xy[1], floor_z + float(p.half_size[2]) + z_offset]),
                       np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]))
    return out
