"""Instruction monitor (지령 모니터): a static screen whose texture is a PNG instruction board.

Body origin = centre of the screen surface; the screen normal is local +z which the
``SCREEN_QUAT_WXYZ`` orientation maps to world -x (facing the robot).  The screen itself is
a textured *plane* geom (allowed because the body is static); the bezel/panel, pillar and
foot are boxes.  Everything that must be visible is in geom group 1 (robosuite's offscreen
renderer hides group 0).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from robosuite.models.objects import CompositeObject
from robosuite.utils.mjcf_utils import CustomMaterial, array_to_string

from taska.utils.camera import look_at_quat

# local +z -> world -x (screen faces the robot at -x), local +y -> world +z
SCREEN_QUAT_WXYZ = look_at_quat((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


class InstructionMonitor(CompositeObject):
    def __init__(
        self,
        name: str,
        texture_png: str | Path,
        screen_size=(0.32, 0.20),
        bezel: float = 0.012,
        panel_depth: float = 0.02,
        stand_height: float = 0.028,
        body_rgba=(0.12, 0.12, 0.13, 1.0),
        emission: float = 0.8,
        tex_name: str = "taska_screen_tex",
        mat_name: str = "taska_screen_mat",
    ):
        self.screen_size = np.array(screen_size, dtype=float)
        self.bezel = float(bezel)
        self.panel_depth = float(panel_depth)
        self.stand_height = float(stand_height)
        self.texture_png = str(Path(texture_png).resolve())
        self._mat_name = mat_name
        w, h = self.screen_size / 2.0
        b, pd, sh = self.bezel, self.panel_depth, self.stand_height
        foot_t = 0.004
        z_bezel_bottom = -(h + b)
        geom_sizes = [
            (pd / 2, w + b, h + b),                    # panel (bezel + back), 1 mm behind the screen plane
            (0.012, 0.02, sh / 2),                     # pillar
            (0.02, 0.09, foot_t),                      # foot
        ]
        geom_locs = [
            (pd / 2 + 0.001, 0.0, 0.0),
            (0.012, 0.0, z_bezel_bottom - sh / 2),
            (0.012, 0.0, z_bezel_bottom - sh - foot_t),
        ]
        self._foot_bottom_z = z_bezel_bottom - sh - 2 * foot_t
        total_half = (0.032, w + b, (h + b) + sh + 2 * foot_t)
        super().__init__(
            name=name,
            total_size=list(total_half),
            geom_types=["box", "box", "box"],
            geom_sizes=geom_sizes,
            geom_locations=geom_locs,
            geom_names=["panel", "pillar", "foot"],
            geom_rgbas=[tuple(body_rgba)] * 3,
            rgba=tuple(body_rgba),
            density=1000.0,
            locations_relative_to_center=True,
            joints=None,                       # static
            obj_types=["all", "visual", "visual"],
        )
        material = CustomMaterial(
            texture=None, tex_name=tex_name, mat_name=mat_name,
            tex_attrib={"type": "2d", "file": self.texture_png},
            mat_attrib={"texrepeat": "1 1", "texuniform": "false", "emission": str(float(emission)),
                        "specular": "0.1", "shininess": "0.1", "reflectance": "0"},
        )
        self.append_material(material)

    def _get_object_subtree(self):
        obj = super()._get_object_subtree()
        w, h = self.screen_size / 2.0
        obj.append(ET.Element("geom", {
            "name": "screen", "type": "plane",
            "size": array_to_string(np.array([w, h, 0.01])),
            "pos": "0 0 0",
            "quat": array_to_string(SCREEN_QUAT_WXYZ),
            "group": "1", "contype": "0", "conaffinity": "0",
            "material": self._mat_name,
        }))
        return obj

    @property
    def bottom_z_offset(self) -> float:
        """Screen centre -> bottom of the foot (negative)."""
        return float(self._foot_bottom_z)

    @property
    def top_z_offset(self) -> float:
        return float(self.screen_size[1] / 2.0 + self.bezel)
