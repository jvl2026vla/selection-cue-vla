"""Static open-top containers (parts box and tray) built from box primitives."""
from __future__ import annotations

import numpy as np
from robosuite.models.objects import CompositeObject


class Container(CompositeObject):
    """Open-top container fixed to the world (no free joint).

    Args:
        name: unique object name
        inner_size: (x, y) inner floor size in meters
        wall_height: height of the walls above the floor plate
        wall_thickness: wall/floor thickness
        rgba: colour
        floor_collision_depth: depth of the (invisible) collision slab under the floor top
        floor_visual_lift: the visual floor plate's top sits this far above the collision top
    The body origin is at the *centre of the floor plate top surface*, so placing
    the body at ``(x, y, table_top_z)`` puts the floor plate on the table.
    """

    def __init__(self, name, inner_size=(0.30, 0.25), wall_height=0.05,
                 wall_thickness=0.01, rgba=(0.35, 0.25, 0.15, 1.0),
                 friction=(1.0, 0.005, 0.0001), floor_collision_depth=0.10,
                 floor_visual_lift=0.0005):
        self.inner_size = np.array(inner_size, dtype=float)
        self.wall_height = float(wall_height)
        self.wall_thickness = float(wall_thickness)
        ix, iy = self.inner_size / 2.0
        t = self.wall_thickness
        h = self.wall_height
        d = max(t, float(floor_collision_depth))

        # geometry expressed relative to the body origin = centre of floor plate top surface
        geom_types, geom_sizes, geom_locs, geom_names, obj_types = [], [], [], [], []

        def add(size, loc, gname, obj_type="all"):
            geom_types.append("box")
            geom_sizes.append(tuple(size))
            geom_locs.append(tuple(loc))
            geom_names.append(gname)
            obj_types.append(obj_type)

        # Floor: thin visual plate + deep collision slab (same top surface).  A thin (~1 cm)
        # collision plate resting on the table let a ring released by the gripper tunnel past
        # the plate's mid-plane within one sim step; MuJoCo's convex collider then pushes the
        # part *down* while the table pushes it up and it wedges ~1 cm inside the floor.  The
        # slab extends into the table (both static -> no contacts, group 0 -> not rendered) so
        # its mid-plane is unreachable.  Geom names stay "<name>_floor" / "<name>_floor_vis".
        # The floor top is flush with the table top, so the visual plate is lifted a hair
        # (``floor_visual_lift``) or it z-fights with the table (white patches in every camera).
        lift = float(floor_visual_lift)
        add((ix + t, iy + t, t / 2), (0, 0, -t / 2 + lift), "floor", "visual")
        add((ix + t, iy + t, d / 2), (0, 0, -d / 2), "floor", "collision")
        add((t / 2, iy + t, h / 2), (+ix + t / 2, 0, h / 2), "wall_px")
        add((t / 2, iy + t, h / 2), (-ix - t / 2, 0, h / 2), "wall_nx")
        add((ix + t, t / 2, h / 2), (0, +iy + t / 2, h / 2), "wall_py")
        add((ix + t, t / 2, h / 2), (0, -iy - t / 2, h / 2), "wall_ny")

        # bounding half size: the composite's origin must coincide with the bbox centre for
        # robosuite; we handle that by using locations_relative_to_center and shifting the
        # bbox centre in the body frame (bbox centre is at z = (h - t)/2).
        total_half = (ix + t, iy + t, (h + t) / 2)
        zc = (h - t) / 2
        geom_locs = [(x, y, z - zc) for (x, y, z) in geom_locs]
        self._origin_shift = np.array([0.0, 0.0, zc])   # body origin -> floor top offset
        n = len(geom_types)

        super().__init__(
            name=name,
            total_size=list(total_half),
            geom_types=geom_types,
            geom_sizes=geom_sizes,
            geom_locations=geom_locs,
            geom_names=geom_names,
            geom_rgbas=[rgba] * n,
            geom_frictions=[friction] * n,
            obj_types=obj_types,
            rgba=rgba,
            density=1000.0,
            locations_relative_to_center=True,
            joints=None,            # static
        )

    # --- placement helpers -------------------------------------------------------
    def body_pos_for_floor_top(self, floor_top_xyz):
        """Body position such that the floor top surface centre is at ``floor_top_xyz``."""
        return np.asarray(floor_top_xyz, dtype=float) + self._origin_shift

    def floor_top_from_body_pos(self, body_pos):
        return np.asarray(body_pos, dtype=float) - self._origin_shift

    def inner_aabb(self, floor_top_xyz, z_margin_below=0.005, z_margin_above=None):
        """Axis-aligned inner region: (low(3,), high(3,))."""
        c = np.asarray(floor_top_xyz, dtype=float)
        ix, iy = self.inner_size / 2.0
        top = self.wall_height if z_margin_above is None else z_margin_above
        low = np.array([c[0] - ix, c[1] - iy, c[2] - z_margin_below])
        high = np.array([c[0] + ix, c[1] + iy, c[2] + top + 0.05])
        return low, high
