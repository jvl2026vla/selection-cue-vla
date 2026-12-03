"""Phase judges: one pick-and-place is handed to the VLA as three commands (grasp -> lift -> place) and
each phase is judged on its own, so a verdict only has to answer one narrow question about the scene.

    grasp  done   = the gripper holds a part of the instructed type and has stopped closing (a finger touching
                    the part while the gripper is still closing is not a grasp yet: the part can still be
                    pushed away)
           failed = the gripper closed on nothing, holds another type once it stopped closing, or a part fell
                    out of the containers
    lift   done   = the held part is lifted clearly above the box
           failed = the gripper no longer holds the part (closed empty or opened), or a part fell out
    place  done   = exactly one more part of the type lies in the tray and the gripper let go (``check_item``)
           failed = a part fell outside box and tray, a wrong / extra part landed in the tray, or the part
                    the phase started with came to rest outside the tray (e.g. fell back into the box)

* ``OraclePhaseJudge`` – privileged simulator state (upper bound, pipeline tests, and the ground-truth
  label logged next to every VLM verdict).
* ``VLMPhaseJudge`` – the shared HF VLM on a 2560x1440 judge camera chosen per phase (default: grasp = the
  wrist camera, lift = ``boxview`` from the side, place = ``trayview``).  grasp and lift look at the current
  image only; place compares the trayview image with the one taken when the phase started.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from taska.assets.parts import PART_CATALOG, display_name
from taska.orchestrator.monitor_reader import match_part_name
from taska.orchestrator.progress_judge import Judgement, _as_bool, _as_int, parse_judge_json
from taska.tasks.command_sampler import PHASES

LIFT_HEIGHT = 0.06        # part centre above the box floor top [m] that counts as "lifted out" (box wall 0.03)

VIEW_DESC = {
    "tray": ("The image shows a robot work cell seen from above and to the side: a brown box holding metal parts, "
             "a blue tray, a white table and the robot's two-finger gripper. "),
    "box": ("The image shows a brown box holding metal parts, seen from the side at table height, and the robot's "
            "two-finger gripper above it or down in it. "),
    "wrist": ("The image is taken by a camera mounted on the robot's two-finger gripper, looking down past the "
              "fingers; the two finger tips are at the bottom edge of the image. "),
}
PHASE_QUESTIONS = {
    "grasp": ("The robot was told to grasp one {name} in the box. Look closely at the finger tips and answer ONLY "
              'with JSON in exactly this format: {{"part_between_fingers": <true if a metal part is clamped '
              'between the two finger tips>, "fingers_closed_empty": <true if the two fingers are closed together '
              'with nothing between them>}}.'),
    "lift": ("The robot was told to lift the {name} it grasped up out of the box. Look closely at the finger tips "
             'and answer ONLY with JSON in exactly this format: {{"part_between_fingers": <true if a metal part is '
             'clamped between the two finger tips>, "lifted_above_box": <true if the gripper and the part are '
             'clearly above the rim of the box, not down inside it>}}.'),
}
PLACE_PAIR_PROMPT = (
    "Both images show the same robot work cell seen from above and to the side: a brown box holding metal parts, "
    "a blue tray, a white table and the robot's two-finger gripper. Image 1 was taken when the robot, holding a "
    "{name}, was told to put it in the tray and release it. Image 2 is the current view. Compare the two images "
    'and answer ONLY with JSON in exactly this format: {{"new_tray_parts": <how many more metal parts lie inside '
    'the blue tray in image 2 than in image 1>, "gripper_holding_part": <true if in image 2 a metal part is '
    'clamped between the gripper fingers>, "part_dropped_on_table": <true if image 2 shows a metal part on the '
    'white table, outside the box and the tray, that is not there in image 1>}}.'
)
DEFAULT_VIEWS = {"grasp": "wrist", "lift": "box", "place": "tray"}
# plan-step checks written by the VLM planner (taska.orchestrator.planner.VLMPhasePlanner)
CHECK_QUESTIONS = (
    'Answer ONLY with JSON in exactly this format: {{"success": <true or false: {success}>, '
    '"failure": <true or false: {failure}>}}.'
)


def phase_prompt(phase: str, view: str) -> str:
    if phase == "place":
        return PLACE_PAIR_PROMPT
    return VIEW_DESC[view] + PHASE_QUESTIONS[phase]


def status_from_phase(phase: str, parsed: Optional[dict]) -> Optional[str]:
    """Status from the answer's fields (never from a free-text status the model might add)."""
    if parsed is None:
        return None
    if phase == "grasp":
        between, empty = _as_bool(parsed.get("part_between_fingers")), _as_bool(parsed.get("fingers_closed_empty"))
        if between:
            return "done"
        return "failed" if empty else "in_progress"
    if phase == "lift":
        between, above = _as_bool(parsed.get("part_between_fingers")), _as_bool(parsed.get("lifted_above_box"))
        if not between:
            return "failed"
        return "done" if above else "in_progress"
    if "success" in parsed or "failure" in parsed:          # plan-step check questions
        if _as_bool(parsed.get("success")):
            return "done"
        return "failed" if _as_bool(parsed.get("failure")) else "in_progress"
    if phase == "place":
        n = _as_int(parsed.get("new_tray_parts"))
        holding = _as_bool(parsed.get("gripper_holding_part"))
        if _as_bool(parsed.get("part_dropped_on_table")) or (n is not None and n >= 2):
            return "failed"
        if n == 1 and not holding:
            return "done"
        return "in_progress"
    raise KeyError(phase)


class OraclePhaseJudge:
    """Privileged phase status (see module docstring)."""

    name = "oracle"

    def __init__(self, env):
        self.e = getattr(env, "env", env)          # TaskAGymEnv or TaskAEnv
        self.part_type: Optional[str] = None
        self.phase: Optional[str] = None
        self._placed0: Dict[str, int] = {}
        self._outside0: set = set()
        self._held0: List[str] = []

    def _placed(self) -> Dict[str, int]:
        out = {pt: 0 for pt in PART_CATALOG}
        for p in self.e.parts:
            if self.e.check_placement(p.name):
                out[p.part_type] += 1
        return out

    def start(self, part_type: str, phase: str, step=None) -> None:
        if phase not in PHASES:
            raise KeyError(phase)
        self.part_type, self.phase = part_type, phase
        self._placed0 = self._placed()
        self._outside0 = set(self.e.parts_outside_containers())
        self._held0 = self.e.held_parts()

    def state(self) -> dict:
        e = self.e
        held = e.held_parts()
        placed = self._placed()
        return dict(
            held=held,
            held_types=[e.part_by_name[n].part_type for n in held],
            width=round(e.gripper_width(), 4),
            grip_speed=round(e.gripper_speed(), 4),
            lift=({n: round(float(e.part_pos(n)[2] - e.box_floor_top[2]), 3) for n in held}),
            added={pt: placed[pt] - self._placed0[pt] for pt in placed if placed[pt] != self._placed0[pt]},
            new_outside=sorted(set(e.parts_outside_containers()) - self._outside0),
        )

    def judge(self) -> Judgement:
        t0 = time.time()
        e, pt, s = self.e, self.part_type, self.state()
        target_held = [n for n, t in zip(s["held"], s["held_types"]) if t == pt]
        grip_still = s["grip_speed"] < e.GRIP_STILL_SPEED
        wrong_held = bool(s["held"]) and not target_held and grip_still   # not a neighbour brushed while closing
        closed_empty = not s["held"] and s["width"] < e.GRIP_EMPTY_WIDTH
        opened_empty = not s["held"] and s["width"] > e.GRIP_OPEN_WIDTH - 0.01
        added_other = any(v > 0 for t, v in s["added"].items() if t != pt)
        if self.phase == "grasp":
            if target_held and grip_still:
                status = "done"
            elif wrong_held or closed_empty or s["new_outside"] or added_other:
                status = "failed"
            else:
                status = "in_progress"
        elif self.phase == "lift":
            if target_held and max(s["lift"][n] for n in target_held) > LIFT_HEIGHT:
                status = "done"
            elif wrong_held or closed_empty or opened_empty or s["new_outside"] or added_other:
                status = "failed"
            else:
                status = "in_progress"
        else:  # place
            lost = [n for n in self._held0 if not e.is_held(n) and e.is_settled(n) and not e.in_tray(n)]
            if e.check_item(pt):
                status = "done"
            elif s["new_outside"] or added_other or sum(max(v, 0) for v in s["added"].values()) >= 2 or lost:
                status = "failed"
            else:
                status = "in_progress"
        return Judgement(status=status, latency_s=time.time() - t0, parsed=s)


class VLMPhaseJudge:
    """VLM phase judge.  ``views`` picks the judge camera per phase (tray = trayview, box = boxview from the
    side, wrist = the wrist camera rendered at judge resolution; all 2560x1440 by default).  place always
    compares the trayview image with the one taken when the phase started.

    ``image_size`` (w, h) downsizes the rendered images before the VLM sees them (None = full resolution)."""

    name = "vlm"

    def __init__(self, env, backend, max_new_tokens: int = 80, views: Optional[dict] = None,
                 image_size: Optional[tuple] = None, use_plan_checks: bool = True):
        self.env = env
        self.backend = backend
        self.max_new_tokens = int(max_new_tokens)
        self.views = dict(DEFAULT_VIEWS, **(views or {}))
        self.views["place"] = "tray"
        self.image_size = tuple(image_size) if image_size else None
        self.use_plan_checks = bool(use_plan_checks)
        self.part_type: Optional[str] = None
        self.phase: Optional[str] = None
        self.step = None
        self.ref_image: Optional[np.ndarray] = None

    def render(self, view: str) -> np.ndarray:
        img = {"tray": self.env.render_trayview, "box": self.env.render_boxview,
               "wrist": self.env.render_wrist_hires}[view]()
        if self.image_size and tuple(img.shape[1::-1]) != self.image_size:
            from PIL import Image
            img = np.asarray(Image.fromarray(img).resize(self.image_size, Image.BILINEAR))
        return img

    def start(self, part_type: str, phase: str, step=None) -> None:
        """``step``: the plan step (``PlanStep``); with VLM-written success / failure questions and
        ``use_plan_checks`` the judge asks those instead of its own phase questions."""
        if phase not in PHASES:
            raise KeyError(phase)
        self.part_type, self.phase, self.step = part_type, phase, step
        self.ref_image = self.render("tray") if phase == "place" else None

    def prompt(self, view: str) -> str:
        s = self.step
        if self.use_plan_checks and s is not None and getattr(s, "success_check", ""):
            if self.phase == "place":
                head = ("Both images show the same robot work cell seen from above and to the side. Image 1 was "
                        "taken when the command started, image 2 is the current view. ")
            else:
                head = VIEW_DESC[view]
            return head + CHECK_QUESTIONS.format(success=s.success_check.replace("{", "(").replace("}", ")"),
                                                 failure=(s.failure_check or "is it clearly failed?")
                                                 .replace("{", "(").replace("}", ")"))
        return phase_prompt(self.phase, view).format(name=display_name(self.part_type))

    def judge_image(self, image: np.ndarray, ref_image: Optional[np.ndarray] = None,
                    view: Optional[str] = None) -> Judgement:
        t0 = time.time()
        prompt = self.prompt(view or self.views[self.phase])
        images = [ref_image if ref_image is not None else self.ref_image, image] if self.phase == "place" else [image]
        try:
            raw = self.backend.generate(images, prompt, self.max_new_tokens)
        except Exception as e:  # noqa: BLE001 - a failed call keeps the phase running
            return Judgement(status="in_progress", latency_s=time.time() - t0, error=f"VLM generation failed: {e!r}")
        parsed = parse_judge_json(raw)
        status = status_from_phase(self.phase, parsed)
        return Judgement(status=status or "in_progress", latency_s=time.time() - t0, raw_text=raw,
                         parsed=parsed or {}, error=None if status else "unparseable VLM answer")

    def judge(self) -> Judgement:
        t0 = time.time()
        j = self.judge_image(self.render(self.views[self.phase]))
        j.latency_s = time.time() - t0              # render + inference
        return j


# Crops of the 2560x1440 judge images as fractions (x0, y0, x1, y1): the wrist camera moves with the hand, so
# the finger tips are always in the same place; the tray is fixed in the trayview camera.
WRIST_CROP = (480 / 2560, 700 / 1440, 2080 / 2560, 1230 / 1440)
TRAY_CROP = (860 / 2560, 480 / 1440, 1940 / 2560, 1330 / 1440)
TRAYTOP_CROP = (0.18, 0.02, 0.82, 0.98)       # the tray in the camera straight above it (camera.traytop)
HELD_ZONE = (80 / 256, 150 / 256, 176 / 256, 1.0)   # gap between the finger tips in the policy wrist image
FINGERS_PROMPT = (
    "The image is a close-up from a camera mounted on a robot gripper, looking down between its two black finger "
    "tips at the bottom of the image. Look at the two black finger tips and answer ONLY with JSON in exactly this "
    'format: {"fingers": "<open, holding or closed_empty>"} where open = the finger tips are far apart (near the '
    "left and right edges of the image) and do not press anything, holding = the finger tips press a metal part "
    "between them from both sides, closed_empty = the finger tips touch each other with nothing between them.")
ID_PROMPT = (
    "The image is a close-up from a camera mounted on a robot gripper, looking down between its two black finger "
    "tips at the bottom of the image. A metal part is held between the finger tips. Which kind of part is it? The "
    "kinds are: hex nut (a plain six-sided nut), flange nut (a six-sided nut with a wide round collar at its base), "
    "dome nut (a six-sided nut with a rounded dome cap on top), spacer ring (a plain smooth round ring), gear ring "
    "(a ring with teeth around its outside). Answer ONLY with JSON in exactly this format: "
    '{"part": "<hex nut, flange nut, dome nut, spacer ring or gear ring>"}.')
TRAY_COUNT_PROMPT = (                 # "(nuts, rings)" alone made the model skip gear rings
    "The image shows a blue tray on a white table, seen from above and to the side; part of the robot and a brown "
    "box may be visible at the edges. Count the objects (metal nuts, rings, washers, gears or any other part) lying "
    "INSIDE the blue tray, ignoring anything outside it, and answer ONLY with JSON in exactly this format: "
    '{"parts_in_tray": <number>}.')


TRAY_LIST_PROMPT = (                  # on the tray crop with everything outside the tray painted white
    "The image shows a blue tray on a white background, seen from above and to the side. List every object (metal "
    "nuts, rings, washers, gears or any other part) lying inside the blue tray, then count them. Answer ONLY with "
    'JSON in exactly this format: {"objects": ["<short name>", ...], "parts_in_tray": <number>}.')
TRAYTOP_COUNT_PROMPT = (
    "The image shows a blue tray seen from straight above. Count the objects (metal nuts, rings, washers, gears or "
    "any other part) lying INSIDE the blue tray and answer ONLY with JSON in exactly this format: "
    '{"parts_in_tray": <number>}.')


def crop_frac(img: np.ndarray, frac) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(round(f * s)) for f, s in zip(frac, (w, h, w, h)))
    return img[y0:y1, x0:x1]


def project_to_image(e, cam_name: str, points, width: int, height: int) -> np.ndarray:
    """(N, 2) pixel (x, y) of world points in the upright image of a MuJoCo camera (pinhole, vertical fovy)."""
    cid = e.sim.model.camera_name2id(cam_name)
    pos, rot = e.sim.data.cam_xpos[cid], e.sim.data.cam_xmat[cid].reshape(3, 3)
    f = (height / 2) / np.tan(np.deg2rad(e.sim.model.cam_fovy[cid]) / 2)
    pc = (np.asarray(points, dtype=float) - pos) @ rot                 # camera frame; the camera looks along -z
    return np.stack([width / 2 + f * pc[:, 0] / -pc[:, 2], height / 2 - f * pc[:, 1] / -pc[:, 2]], axis=1)


def paint_outside_tray(e, img: np.ndarray, frac, grow: float = 15 / 2560) -> np.ndarray:
    """``img`` is ``crop_frac(trayview, frac)``; everything outside the tray rim (grown by ``grow`` x image width)
    becomes white, so parts in the box or on the table cannot be counted as tray parts."""
    from PIL import Image, ImageDraw
    H, W = int(round(img.shape[0] / (frac[3] - frac[1]))), int(round(img.shape[1] / (frac[2] - frac[0])))
    c, t = e.tray_floor_top, e.tray
    hx, hy = np.asarray(t.inner_size, dtype=float) / 2 + t.wall_thickness
    z = c[2] + t.wall_height
    rim = project_to_image(e, e.tray_cam, [[c[0] + sx * hx, c[1] + sy * hy, z]
                                           for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], W, H)
    rim -= np.array([frac[0] * W, frac[1] * H])
    ctr = rim.mean(0)
    rim = ctr + (rim - ctr) * (1 + grow * W / np.linalg.norm(rim - ctr, axis=1, keepdims=True))
    mask = Image.new("L", (img.shape[1], img.shape[0]), 0)
    ImageDraw.Draw(mask).polygon([tuple(q) for q in rim], fill=255)
    out = img.copy()
    out[np.asarray(mask) == 0] = 255
    return out


class GatedPhaseJudge:
    """Phase judge whose judging moments come from the robot's own state (the gripper opening and the hand pose,
    both part of the policy's ``observation.state``, and the finger joint speed).  What the robot state settles is
    answered from it; the VLM is asked a narrow question about a crop of a 2560x1440 image only for what needs eyes:

        grasp  gate: the gripper has closed (opening < open - ``closed_margin``) and stopped moving
               fingers stopped at >= GRIP_EMPTY_WIDTH: something blocks them; ``identity`` names the held part:
                   yolo (default) = the YOLO detection filling the gap between the finger tips in the policy's
                   256x256 wrist image (61/61 held parts right), vlm = the VLM on the wrist crop (~41%), none = no
                   check; the instructed kind -> done, another kind -> failed, nothing found -> done
               fingers (nearly) shut: ``empty_check`` sensor (default) -> failed; vlm -> the VLM on the wrist crop
                   (holding a thin part -> done, closed_empty -> failed).  In the closed loop the VLM called 43
                   empty grippers "holding" and found 1 of 7 real thin grasps, so the sensor is the default
        lift   the gripper opens -> failed (no model call)
               gate: the hand is ``lift_height`` above the box floor and has stopped moving
               fingers still blocked -> done (no model call); nearly shut: ``empty_check`` as in grasp
        place  gate: the gripper was closed at the start, has opened again and stopped moving, and the hand has
               left the tray (``tray_clear_m`` beyond its rim, so the arm does not hide the part), or has stood
               still with the gripper open for ``place_wait_steps`` gate checks
               VLM (``count_view``: tray = a crop of trayview with everything outside the tray painted white and
               the model listing the objects before counting (all 4 single parts the plain count called "0"
               found, 56/60 random trays); traytop = the camera straight above the tray (55/60, white parts
               lose their shape)): parts in the tray now vs at the phase start (counted when the phase started;
               never fewer than the count this judge last confirmed in the episode, see ``reset_episode``)
               +1 or more -> done (the gripper carries one part; extra counts are mostly over-counting),
               +0 -> failed once ``place_zero_calls`` answers in a row said so (a part may still be falling)

    Between gates the judge answers ``in_progress`` from the robot state alone (``Judgement.called`` False)."""

    name = "vlm_gated"

    def __init__(self, env, backend, max_new_tokens: int = 100, closed_margin: float = 0.01,
                 lift_height: float = 0.08, still_steps: int = 5, still_pos_m: float = 0.004,
                 still_width_m: float = 0.001, place_zero_calls: int = 2, identity: str = "yolo", segmenter=None,
                 empty_check: str = "sensor",
                 count_view: str = "tray", tray_clear_m: float = 0.03, place_wait_steps: int = 30):
        self.env = env
        self.e = getattr(env, "env", env)
        self.backend = backend
        self.max_new_tokens = int(max_new_tokens)
        self.closed_margin = float(closed_margin)
        self.lift_height = float(lift_height)
        self.still_steps = int(still_steps)
        self.still_pos_m = float(still_pos_m)
        self.still_width_m = float(still_width_m)
        self.place_zero_calls = int(place_zero_calls)
        if identity not in ("yolo", "vlm", "none"):
            raise ValueError(f"identity must be yolo | vlm | none, not {identity!r}")
        self.identity = identity
        if empty_check not in ("sensor", "vlm"):
            raise ValueError(f"empty_check must be sensor | vlm, not {empty_check!r}")
        self.empty_check = empty_check
        self.segmenter = segmenter
        if identity == "yolo" and segmenter is None:
            hl = getattr(env, "highlighter", None)
            if hl is not None and getattr(hl.segmenter, "name", "") == "yolo":
                self.segmenter = hl.segmenter             # the model that paints the targets
            else:
                from taska.perception.highlight import YoloSegmenter
                y = self.e.cfg["highlight"]["yolo"]
                self.segmenter = YoloSegmenter(y["weights"], imgsz=y.get("imgsz", 512), conf=y.get("conf", 0.4),
                                               device=y.get("device"))
        self.count_view = count_view if count_view == "tray" or getattr(self.e, "traytop_cam", None) else "tray"
        self._confirmed = 0                      # tray count at the last place this judge called done
        self.tray_clear_m = float(tray_clear_m)
        self.place_wait_steps = int(place_wait_steps)
        self._open_still = 0
        self.part_type: Optional[str] = None
        self.phase: Optional[str] = None
        self.step = None
        self._hist: List[tuple] = []
        self._tray0: Optional[int] = None
        self._was_closed = False
        self._zero_calls = 0

    # ---------------------------------------------------------------- robot state
    def _closed(self, width: float) -> bool:
        return width < self.e.GRIP_OPEN_WIDTH - self.closed_margin

    def _still(self) -> bool:
        h = self._hist[-self.still_steps:]
        if len(h) < self.still_steps:
            return False
        pos = np.array([p for p, _ in h])
        wid = np.array([w for _, w in h])
        return bool(np.ptp(pos, axis=0).max() < self.still_pos_m and np.ptp(wid) < self.still_width_m)

    # ---------------------------------------------------------------- model questions
    def _ask(self, image: np.ndarray, prompt: str):
        raw = self.backend.generate([image], prompt, self.max_new_tokens)
        return raw, parse_judge_json(raw) or {}

    def fingers(self):
        raw, p = self._ask(crop_frac(self.env.render_wrist_hires(), WRIST_CROP), FINGERS_PROMPT)
        return raw, p, str(p.get("fingers", "")).strip().lower()

    def identify(self):
        raw, p = self._ask(crop_frac(self.env.render_wrist_hires(), WRIST_CROP), ID_PROMPT)
        return raw, p, match_part_name(str(p.get("part", "")))[0]

    def identify_yolo(self):
        """Kind of the YOLO instance that covers most of the gap between the finger tips (policy wrist image)."""
        from taska.envs.gym_wrapper import IMAGE_KEYS
        img = self.env.raw_images[IMAGE_KEYS["wrist"]]
        best, best_px = None, 0
        for inst in self.segmenter.instances(self.e.wrist_cam, img):
            px = int(crop_frac(inst.mask, HELD_ZONE).sum())
            if px > best_px:
                best, best_px = inst.part_type, px
        return best, best_px

    def tray_count(self):
        if self.count_view == "traytop":
            raw, p = self._ask(crop_frac(self.env.render_traytop(), TRAYTOP_CROP), TRAYTOP_COUNT_PROMPT)
        else:
            img = paint_outside_tray(self.e, crop_frac(self.env.render_trayview(), TRAY_CROP), TRAY_CROP)
            raw, p = self._ask(img, TRAY_LIST_PROMPT)
        return raw, p, _as_int(p.get("parts_in_tray"))

    def _hand_clear_of_tray(self) -> bool:
        d = np.abs(np.asarray(self.e.eef_pos()[:2]) - self.e.tray_floor_top[:2])
        half = np.asarray(self.e.tray.inner_size, dtype=float) / 2 + self.tray_clear_m
        return bool(np.any(d > half))

    def reset_episode(self) -> None:
        """New command episode: forget the confirmed tray count."""
        self._confirmed = 0

    # ---------------------------------------------------------------- judge API
    def start(self, part_type: str, phase: str, step=None) -> None:
        if phase not in PHASES:
            raise KeyError(phase)
        self.part_type, self.phase, self.step = part_type, phase, step
        self._hist = []
        self._was_closed = self._closed(self.e.gripper_width())
        self._zero_calls = 0
        self._open_still = 0
        self._tray0 = None
        if phase == "place":
            n0 = self.tray_count()[2]
            self._tray0 = None if n0 is None else max(n0, self._confirmed)

    def judge(self) -> Judgement:
        t0 = time.time()
        e = self.e
        width = e.gripper_width()
        self._hist.append((np.asarray(e.eef_pos(), dtype=float).copy(), width))
        closed = self._closed(width)
        still = self._still() and e.gripper_speed() < e.GRIP_STILL_SPEED     # same "stopped" as the oracle
        state = dict(width=round(width, 4), still=still)

        def wait(**kw):
            return Judgement(status="in_progress", latency_s=time.time() - t0, parsed=dict(state, gate="wait", **kw),
                             called=False)

        def answer(status, raw, parsed, **kw):
            return Judgement(status=status, latency_s=time.time() - t0, raw_text=raw,
                             parsed=dict(state, gate="open", answer=parsed, **kw),
                             error=None if parsed else "unparseable VLM answer")

        def from_state(status, gate, **kw):
            return Judgement(status=status, latency_s=time.time() - t0, parsed=dict(state, gate=gate, **kw),
                             called=False)

        blocked = width >= e.GRIP_EMPTY_WIDTH             # the closed fingers stopped on something
        if self.phase == "grasp":
            if not (closed and still):
                return wait()
            if blocked and self.identity == "none":
                return from_state("done", "fingers_blocked")
            if blocked and self.identity == "yolo":
                pt, px = self.identify_yolo()
                return from_state("failed" if pt is not None and pt != self.part_type else "done", "yolo_identity",
                                  held=pt, held_px=px)
            if blocked:
                raw, p, pt = self.identify()
                return answer("in_progress" if pt is None else ("done" if pt == self.part_type else "failed"),
                              raw, p, held=pt)
            if self.empty_check == "sensor":
                return from_state("failed", "fingers_shut")
            raw, p, f = self.fingers()
            return answer({"holding": "done", "closed_empty": "failed"}.get(f, "in_progress"), raw, p)
        if self.phase == "lift":
            if not closed:
                return from_state("failed", "gripper_opened")
            height = float(e.eef_pos()[2] - e.box_floor_top[2])
            if not (height > self.lift_height and still):
                return wait(height=round(height, 3))
            if blocked:
                return from_state("done", "fingers_blocked", height=round(height, 3))
            if self.empty_check == "sensor":
                return from_state("failed", "fingers_shut", height=round(height, 3))
            raw, p, f = self.fingers()
            return answer("done" if f == "holding" else "failed", raw, p, height=round(height, 3))
        # place
        self._was_closed = self._was_closed or closed
        released = self._was_closed and not closed and still
        self._open_still = self._open_still + 1 if released else 0
        clear = self._hand_clear_of_tray()
        if not (released and (clear or self._open_still >= self.place_wait_steps)):
            return wait(hand_clear=clear)
        raw, p, n = self.tray_count()
        if n is None or self._tray0 is None:
            return answer("in_progress", raw, p, tray0=self._tray0)
        diff = n - self._tray0
        self._zero_calls = self._zero_calls + 1 if diff <= 0 else 0
        if diff >= 1:
            status = "done"
            self._confirmed = n
        elif self._zero_calls >= self.place_zero_calls:
            status = "failed"
        else:
            status = "in_progress"
        return answer(status, raw, p, tray0=self._tray0, tray_now=n)


def make_phase_judge(kind: str, env, backend=None, judge_cfg: Optional[dict] = None):
    kind = (kind or "oracle").lower()
    if kind == "oracle":
        return OraclePhaseJudge(env)
    if kind in {"vlm", "hf", "qwen", "gated"}:
        if backend is None:
            raise ValueError("the VLM judge needs a loaded backend (taska.orchestrator.vlm_backend)")
        cfg = dict(judge_cfg or {})
        if kind == "gated":
            return GatedPhaseJudge(env, backend, **(cfg.get("gated") or {}))
        return VLMPhaseJudge(env, backend, max_new_tokens=cfg.get("phase_max_new_tokens", 80),
                             views=cfg.get("phase_views"), image_size=cfg.get("image_size"))
    raise ValueError(f"unknown phase judge '{kind}' (oracle | vlm | gated)")


__all__ = ["LIFT_HEIGHT", "VIEW_DESC", "PHASE_QUESTIONS", "PLACE_PAIR_PROMPT", "DEFAULT_VIEWS", "phase_prompt",
           "status_from_phase", "OraclePhaseJudge", "VLMPhaseJudge", "GatedPhaseJudge", "WRIST_CROP", "TRAY_CROP",
           "TRAYTOP_CROP", "HELD_ZONE", "TRAY_LIST_PROMPT", "project_to_image", "paint_outside_tray",
           "crop_frac", "make_phase_judge"]
