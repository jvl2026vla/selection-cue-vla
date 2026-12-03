"""Part icons for the instruction board: each catalog part rendered once with ``mujoco.Renderer``
from a 3/4 top view, with an alpha mask from a segmentation pass.

Icons are cached under ``taska/assets/_generated/icons/<catalog>/`` (gitignored, one folder per
``parts.catalog`` so sim and comp runs can share the checkout) keyed by ``parts.catalog_hash()`` and
regenerated automatically when the catalog changes.
Requires MUJOCO_GL=egl (headless).  Generate explicitly with ``scripts/render_part_icons.py``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

from taska.assets.meshes import build_part_mesh, mesh_xml_attrs
from taska.assets.parts import PART_CATALOG, active_catalog, catalog_hash
from taska.utils.camera import look_at_quat

ICON_ROOT = Path(__file__).resolve().parent / "_generated" / "icons"
DEFAULT_SIZE = 192


def icon_mjcf(spec, scale: float = 1.0, elevation_deg: float = 50.0, azimuth_deg: float = -35.0,
              fovy: float = 30.0, fill: float = 0.72, offscreen: int = 512) -> str:
    V, F = build_part_mesh(spec, scale)
    attrs = mesh_xml_attrs(V, F)
    half = (V.max(0) - V.min(0)) / 2.0
    radius = float(np.linalg.norm(half))
    dist = radius / np.tan(np.radians(fovy / 2.0)) / fill
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    cam_pos = dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    quat = look_at_quat(cam_pos, (0.0, 0.0, 0.0))
    rgba = " ".join(f"{c:.3f}" for c in spec.rgba)
    return f"""
<mujoco>
  <visual>
    <global offwidth="{offscreen}" offheight="{offscreen}"/>
    <headlight ambient="0.25 0.25 0.25" diffuse="0.25 0.25 0.25" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <mesh name="part" inertia="convex" vertex="{attrs['vertex']}" face="{attrs['face']}"/>
    <material name="metal" specular="0.9" shininess="0.6" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 0.5" dir="-0.5 0.5 -0.7" diffuse="0.55 0.55 0.55" specular="0.5 0.5 0.5"/>
    <light pos="-0.3 0.2 0.4" dir="0.5 -0.3 -0.7" diffuse="0.25 0.25 0.25"/>
    <body name="part">
      <geom name="part" type="mesh" mesh="part" material="metal" rgba="{rgba}"/>
    </body>
    <camera name="icon" pos="{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}"
            quat="{' '.join(f'{q:.6f}' for q in quat)}" fovy="{fovy}"/>
  </worldbody>
</mujoco>"""


def render_icon(part_type: str, size: int = DEFAULT_SIZE, scale: float = 1.0, supersample: int = 2) -> np.ndarray:
    """RGBA uint8 (size, size, 4) icon with transparent background."""
    import mujoco  # local import: EGL context only when needed

    spec = PART_CATALOG[part_type]
    res = size * supersample
    model = mujoco.MjModel.from_xml_string(icon_mjcf(spec, scale, offscreen=res))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, res, res)
    try:
        renderer.update_scene(data, camera="icon")
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="icon")
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
    finally:
        renderer.close()
    mask = (seg[..., 0] >= 0).astype(np.uint8) * 255
    rgba = np.dstack([rgb, mask])
    img = Image.fromarray(rgba, "RGBA")
    # crop to the rendered part (+ margin) and re-square so icons fill their canvas uniformly
    bbox = img.getbbox()
    if bbox is not None:
        l, t, r, b = bbox
        side = max(r - l, b - t)
        margin = int(0.08 * side)
        cx, cy = (l + r) // 2, (t + b) // 2
        half = side // 2 + margin
        img = img.crop((cx - half, cy - half, cx + half, cy + half))
    img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img)


def icon_dir() -> Path:
    return ICON_ROOT / active_catalog()


def icon_path(part_type: str) -> Path:
    return icon_dir() / f"{part_type}.png"


def _hash_file() -> Path:
    return icon_dir() / "catalog_hash.txt"


def icons_up_to_date() -> bool:
    if not _hash_file().exists() or _hash_file().read_text().strip() != catalog_hash():
        return False
    return all(icon_path(pt).exists() for pt in PART_CATALOG)


def _replace_atomic(path: Path, write) -> None:
    """Write via a per-process temp file + rename: runs starting together never read a half-written file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def ensure_icons(size: int = DEFAULT_SIZE, scale: float = 1.0, force: bool = False) -> Dict[str, Path]:
    """Render missing/outdated icons; returns {part_type: png path}."""
    if force or not icons_up_to_date():
        icon_dir().mkdir(parents=True, exist_ok=True)
        for pt in PART_CATALOG:
            img = Image.fromarray(render_icon(pt, size=size, scale=scale), "RGBA")
            _replace_atomic(icon_path(pt), lambda t: img.save(t, format="PNG"))
        _replace_atomic(_hash_file(), lambda t: t.write_text(catalog_hash()))
    return {pt: icon_path(pt) for pt in PART_CATALOG}


def load_icons(size: int = DEFAULT_SIZE) -> Dict[str, Image.Image]:
    paths = ensure_icons(size=size)
    return {pt: Image.open(p).convert("RGBA") for pt, p in paths.items()}
