"""Target highlighting: the VLA sees the parts it should pick painted in a colour.

The orchestrator (VLM) decides which part type the current sub-task needs; a segmenter finds the
part instances in each policy camera image; every instance of that type lying in the box is
alpha-blended with the sub-task colour, and the VLA is told "pick the part highlighted in <colour>
from the box and put it in the tray".  Parts already in the tray (or carried over it) stay unpainted.

``highlight.target: one`` paints a single part instead (several painted parts leave the VLA to guess which one
the demo picks):
  oracle - ``env.subtask["target_part"]``, the part the oracle grasps (TaskAEnv.choose_target_part: most room
           to every other part); in the lift and place phases the part of that type in the hand
  yolo   - chosen from the policy front image by the same rule (detections' floor positions from the camera
           rays), then tracked: each frame and camera, the target-type detection whose camera ray passes
           closest to the tracked point (within ``track_radius``); the point follows the matched detection
           on the box floor during the grasp phase and the gripper (robot kinematics) once the part is held.
           Nothing is painted in a frame where the target is not found.
``highlight.background: gray`` shows everything except the painted part in greyscale.

Segmenters (same interface, same box rule, so they differ only in what they detect):
  oracle - simulator segmentation (privileged ground truth; demo collection and upper-bound evals)
  yolo   - an Ultralytics YOLO-seg model trained on simulator-labelled images (scripts/make_yolo_dataset.py)

"In the box" is decided from the image alone: the mask centroid's camera ray is intersected with
the box floor plane and tested against the box interior (calibrated cameras + known cell layout).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

COLORS: Dict[str, tuple] = {"red": (230, 40, 40), "green": (40, 200, 60), "yellow": (240, 220, 40)}


@dataclass
class Instance:
    part_type: str
    mask: np.ndarray            # (H, W) bool
    score: float = 1.0
    name: Optional[str] = None  # oracle segmenter: the simulator part


def to_gray(image: np.ndarray) -> np.ndarray:
    """Greyscale (ITU-R 601 luma) image with 3 identical channels."""
    g = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.repeat(np.clip(np.round(g), 0, 255).astype(np.uint8)[..., None], 3, axis=-1)


def overlay(image: np.ndarray, mask: np.ndarray, rgb: Sequence[int], alpha: float) -> np.ndarray:
    out = image.copy()
    out[mask] = ((1.0 - alpha) * out[mask] + alpha * np.asarray(rgb, dtype=np.float32)).astype(np.uint8)
    return out


def camera_ray(env, cam_name: str, u: float, v: float, H: int, W: int):
    """World-frame ray (origin, direction) through pixel (u, v) of an upright H x W image."""
    sim = env.sim
    cid = sim.model.camera_name2id(cam_name)
    pos = np.array(sim.data.cam_xpos[cid])
    R = np.array(sim.data.cam_xmat[cid]).reshape(3, 3)
    f = 0.5 * H / np.tan(np.deg2rad(sim.model.cam_fovy[cid]) / 2)
    d_cam = np.array([(u - W / 2) / f, (H / 2 - v) / f, -1.0])        # MuJoCo cameras look along -z
    return pos, R @ d_cam


def mask_ray(env, cam_name: str, mask: np.ndarray):
    """Camera ray through the mask centroid, or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    H, W = mask.shape
    return camera_ray(env, cam_name, xs.mean() + 0.5, ys.mean() + 0.5, H, W)


def floor_point(env, cam_name: str, mask: np.ndarray) -> Optional[np.ndarray]:
    """Where the mask centroid's camera ray meets the plane 1 cm above the box floor."""
    ray = mask_ray(env, cam_name, mask)
    if ray is None:
        return None
    o, d = ray
    z = env.box_floor_top[2] + 0.01
    if abs(d[2]) < 1e-9 or (z - o[2]) / d[2] <= 0:
        return None
    return o + d * (z - o[2]) / d[2]


def ray_distance(ray, p: np.ndarray) -> float:
    o, d = ray
    d = d / np.linalg.norm(d)
    v = np.asarray(p) - o
    return float(np.linalg.norm(v - d * (v @ d)))


def in_box_from_image(env, cam_name: str, mask: np.ndarray, margin: float = 0.01) -> bool:
    p = floor_point(env, cam_name, mask)
    if p is None:
        return False
    ix, iy = env.box.inner_size / 2.0
    c = env.box_floor_top
    return bool(abs(p[0] - c[0]) <= ix + margin and abs(p[1] - c[1]) <= iy + margin)


def fill_outer(mask: np.ndarray) -> np.ndarray:
    """Everything inside the mask's outer contours (ring holes filled, as in the YOLO labels)."""
    import cv2
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool) | mask


class OracleSegmenter:
    """Part instances from the simulator's geom segmentation (rendered with mujoco.Renderer; the
    robosuite segmentation reader overflows on numpy 2).  Only the geom groups robosuite shows in the
    camera images are rendered (the collision geoms in group 0 are hidden there), so a mask covers the
    part pixels the policy actually sees; each mask is then filled inside its outer contour."""

    name = "oracle"

    def __init__(self, env):
        self.e = env
        self._renderer = None
        self._model = None
        self._opt = None
        self._gid2part: Dict[int, object] = {}

    def _sync(self, H: int, W: int):
        import mujoco
        model = self.e.sim.model._model
        if self._renderer is None or model is not self._model or self._renderer.height != H \
                or self._renderer.width != W:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(model, H, W)
            self._renderer.enable_segmentation_rendering()
            self._model = model
            ctx = getattr(self.e.sim, "_render_context_offscreen", None)
            self._opt = mujoco.MjvOption()
            self._opt.geomgroup[:] = np.asarray(ctx.vopt.geomgroup) if ctx is not None else [0, 1, 1, 0, 0, 0]
        self._gid2part = {}
        for p in self.e.parts:
            for g in list(p.contact_geoms) + list(p.visual_geoms):
                self._gid2part[self.e.sim.model.geom_name2id(g)] = p

    def instances(self, cam_name: str, image: np.ndarray) -> List[Instance]:
        import mujoco
        H, W = image.shape[:2]
        self._sync(H, W)
        self._renderer.update_scene(self.e.sim.data._data, camera=cam_name, scene_option=self._opt)
        seg = self._renderer.render()
        geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        ids = np.where(geom, seg[..., 0], -1)
        out = []
        for p in self.e.parts:
            gids = [g for g, q in self._gid2part.items() if q is p]
            m = np.isin(ids, gids)
            if m.any():
                out.append(Instance(p.part_type, fill_outer(m), name=p.name))
        return out

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class YoloSegmenter:
    name = "yolo"

    def __init__(self, weights: str, imgsz: int = 512, conf: float = 0.4, device: Optional[str] = None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = int(imgsz), float(conf), device

    def instances(self, cam_name: str, image: np.ndarray) -> List[Instance]:
        r = self.model.predict(image[..., ::-1], imgsz=self.imgsz, conf=self.conf, retina_masks=True,
                               verbose=False, device=self.device)[0]           # ultralytics expects BGR
        if r.masks is None:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        return [Instance(r.names[int(c)], m, float(s)) for m, c, s in zip(masks, cls, conf)]

    def close(self):
        pass


def make_segmenter(env, hcfg: dict):
    kind = hcfg.get("segmenter", "oracle")
    if kind == "oracle":
        return OracleSegmenter(env)
    if kind == "yolo":
        y = hcfg.get("yolo") or {}
        return YoloSegmenter(y["weights"], imgsz=y.get("imgsz", 512), conf=y.get("conf", 0.4), device=y.get("device"))
    raise ValueError(f"unknown segmenter {kind!r}")


class Highlighter:
    """Paints the sub-task's target (from ``env.subtask``) on the policy camera images."""

    def __init__(self, env, hcfg: dict):
        self.e = env
        self.alpha = float(hcfg.get("alpha", 0.55))
        self.colors = {k: tuple(v) for k, v in (hcfg.get("colors") or COLORS).items()}
        self.segmenter = make_segmenter(env, hcfg)
        self.target = str(hcfg.get("target", "all"))
        self.background = str(hcfg.get("background", "color"))
        if self.target not in ("all", "one") or self.background not in ("color", "gray"):
            raise ValueError(f"highlight.target all|one, highlight.background color|gray: {self.target!r}, "
                             f"{self.background!r}")
        self.track_radius = float(hcfg.get("track_radius", 0.03))
        self.track: Optional[np.ndarray] = None  # target=one, yolo: tracked target point (world) ...
        self._st = None                          # ... of this sub-task
        self.last: Dict[str, int] = {}          # painted instances per camera (last frame)

    def target_instances(self, cam_name: str, image: np.ndarray, part_type: str) -> List[Instance]:
        return [i for i in self.segmenter.instances(cam_name, image)
                if i.part_type == part_type and in_box_from_image(self.e, cam_name, i.mask)]

    # ---------------------------------------------------------------- target=one
    def _held_of_type(self, part_type: str) -> List[str]:
        return [n for n in self.e.held_parts() if self.e.part_by_name[n].part_type == part_type]

    def _focus_oracle(self, insts: List[Instance], st: dict) -> List[Instance]:
        name = st.get("target_part")
        if st.get("phase") in ("lift", "place"):
            held = self._held_of_type(st["part_type"])
            if held and name not in held:
                name = held[0]
        if name is None or self.e.in_tray(name):
            return []
        return [i for i in insts if i.name == name]

    def _select(self, cam_name: str, insts: List[Instance], part_type: str) -> Optional[np.ndarray]:
        """The target-type detection in the box with the most room to every other detection (floor points)."""
        pts = [(i, floor_point(self.e, cam_name, i.mask)) for i in insts]
        pts = [(i, p) for i, p in pts if p is not None and in_box_from_image(self.e, cam_name, i.mask)]
        cands = [(i, p) for i, p in pts if i.part_type == part_type]
        if not cands:
            return None
        others = [p[:2] for i, p in pts if all(i is not c for c, _ in cands)]
        if not others:
            return cands[0][1]
        return max(cands, key=lambda c: min(np.linalg.norm(c[1][:2] - o) for o in others))[1]

    def _focus_image(self, cam_name: str, insts: List[Instance], st: dict) -> List[Instance]:
        if self.track is None:
            if cam_name != self.e.agentview_cam:
                return []
            self.track = self._select(cam_name, insts, st["part_type"])
            if self.track is None:
                return []
        held = st.get("phase") in ("lift", "place")
        if held:
            self.track = self.e.eef_pos()           # the part moves with the hand
        best, dist = None, np.inf
        for i in insts:
            if i.part_type != st["part_type"]:
                continue
            ray = mask_ray(self.e, cam_name, i.mask)
            d = ray_distance(ray, self.track) if ray is not None else np.inf
            if d < dist:
                best, dist = i, d
        if best is None or dist > self.track_radius:
            return []
        if not held:
            p = floor_point(self.e, cam_name, best.mask)
            if p is not None:
                self.track = p
        return [best]

    def highlighted_part(self) -> Optional[str]:
        """target=one: the simulator part being painted (privileged; for evaluation records only)."""
        st = self.e.subtask
        if not st or self.target != "one":
            return None
        if self.segmenter.name == "oracle":
            return st.get("target_part")
        if self.track is None:
            return None
        return min((p.name for p in self.e.parts),
                   key=lambda n: np.linalg.norm(self.e.part_pos(n)[:2] - self.track[:2]))

    # ----------------------------------------------------------------
    def apply(self, images: Dict[str, np.ndarray], cam_names: Dict[str, str]) -> Dict[str, np.ndarray]:
        """``images``: obs key -> upright image; ``cam_names``: obs key -> MuJoCo camera name."""
        st = self.e.subtask
        if not st or not st.get("highlight_color"):
            self.last, self.track, self._st = {}, None, None
            return images
        if st is not self._st:                  # a new sub-task (or a fresh attempt): choose again
            self.track, self._st = None, st
        rgb = self.colors[st["highlight_color"]]
        out = {}
        # the front camera first: target=one with yolo chooses the target there
        for key in sorted(images, key=lambda k: cam_names[k] != self.e.agentview_cam):
            img, cam = images[key], cam_names[key]
            if self.target == "one":
                insts = self.segmenter.instances(cam, img)
                inst = self._focus_oracle(insts, st) if self.segmenter.name == "oracle" else \
                    self._focus_image(cam, insts, st)
            else:
                inst = self.target_instances(cam, img, st["part_type"])
            base = to_gray(img) if self.background == "gray" else img
            mask = np.zeros(img.shape[:2], bool)
            for i in inst:
                mask |= i.mask
            out[key] = overlay(base, mask, rgb, self.alpha) if inst else base
            self.last[key] = len(inst)
        return {k: out[k] for k in images}

    def close(self):
        self.segmenter.close()


__all__ = ["COLORS", "Instance", "overlay", "to_gray", "fill_outer", "camera_ray", "mask_ray", "floor_point",
           "ray_distance", "in_box_from_image", "OracleSegmenter", "YoloSegmenter", "make_segmenter", "Highlighter"]
