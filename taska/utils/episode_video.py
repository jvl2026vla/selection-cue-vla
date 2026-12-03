"""Annotated episode videos and a per-run index.

The video file name carries the outcome (``ep0003_seed10003_FAIL_placed1of3_dome_nut2-gear_ring1.mp4``)
so a folder listing shows which episodes succeeded.  Every frame gets a caption band with the
command, the attempt number, the sub-instruction, the step and the parts done so far; the video
ends with a result card.  ``write_run_index`` writes ``index.md`` (one table row per episode).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
OUTCOME_KO = {"done": "완료", "failed": "실패", "timeout": "시간 초과", "budget": "한도 초과"}
OUTCOME_RGB = {"done": (60, 190, 90), "failed": (225, 70, 60), "timeout": (235, 150, 40), "budget": (160, 160, 160)}
END_CARD_FRAMES = 20
PHASE_KO = {"grasp": "집기", "lift": "들어올리기", "place": "옮겨 놓기", "home": "홈 복귀"}
VERDICT_KO = {"in_progress": "진행 중", "done": "완료", "failed": "실패"}


def outcome_ko(oc: str) -> str:
    """'done' / 'timeout' / phased 'lift_failed' -> Korean."""
    if oc in OUTCOME_KO:
        return OUTCOME_KO[oc]
    ph, _, rest = str(oc).partition("_")
    return f"{PHASE_KO.get(ph, ph)} {OUTCOME_KO.get(rest, rest)}" if rest else str(oc)


def outcome_rgb(oc: str):
    return OUTCOME_RGB.get(oc, OUTCOME_RGB.get(str(oc).partition("_")[2], (235, 235, 235)))


def command_slug(command: dict) -> str:
    return "-".join(f"{it['part_type']}{it['quantity']}" for it in command.get("items", []))


def placed_of_required(status: dict) -> tuple:
    items = status.get("per_item") or []
    return (sum(min(it["placed"], it["required"]) for it in items), sum(it["required"] for it in items))


def video_title(episode_label: str, meta: dict) -> str:
    status = meta.get("status") or {}
    p, n = placed_of_required(status)
    tag = "SUCCESS" if status.get("success") else "FAIL"
    return f"{episode_label}_{tag}_placed{p}of{n}_{command_slug(meta.get('command') or {})}"


def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    name = "NanumGothic-Bold.ttf" if bold else "NanumGothic-Regular.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def _attempt_of_step(attempts: Sequence[dict], n_steps: int) -> List[int]:
    """Attempt index for every logged step (the loop logs one step per env step of an attempt)."""
    out: List[int] = []
    for k, a in enumerate(attempts):
        out += [k] * int(a["steps"])
    last = len(attempts) - 1 if attempts else -1
    return (out + [last] * n_steps)[:n_steps]


def _phased_captions(meta: dict, instructions: Sequence[Optional[str]], frame_info: Sequence[dict]):
    command = (meta.get("command") or {}).get("instruction_text", "")
    attempts = meta.get("attempts") or []
    n_parts = len({a.get("part_index") for a in attempts}) if attempts else 0
    n_parts = max(n_parts, len([s for s in (meta.get("plan") or {}).get("steps", []) if s["phase"] == "grasp"]))
    caps = []
    for t, instr in enumerate(instructions):
        fi = frame_info[t] if t < len(frame_info) else {}
        k = int(fi.get("attempt", -1))
        a = attempts[k] if 0 <= k < len(attempts) else {}
        ph = fi.get("phase", "")
        lines = [(f"명령: {command}", (235, 235, 235))]
        head = f"부품 {int(fi.get('part_index', 0)) + 1}/{n_parts} ({a.get('part_type', '')})   시도 {k + 1}   " \
               f"단계: {PHASE_KO.get(ph, ph)}"
        if ph != "home":
            head += f"   스텝 {int(fi.get('phase_step', 0)) + 1}/{fi.get('horizon', '')}"
        lines.append((head, (235, 235, 235)))
        lines.append((f"지시: {instr or ''}" if ph != "home" else "지시: (없음, 관절 이동으로 홈 복귀)", (170, 200, 255)))
        v = fi.get("verdict")
        oc = a.get("outcome", "")
        lines.append((f"최근 판정: {VERDICT_KO.get(v, '없음')}   이 시도 결과: {outcome_ko(oc)}", outcome_rgb(oc)))
        caps.append(lines)
    return caps


def _captions(meta: dict, instructions: Sequence[Optional[str]], horizon: int,
              frame_info: Optional[Sequence[dict]] = None):
    """Per-frame caption lines [(text, rgb), ...]."""
    if frame_info and any("phase" in fi for fi in frame_info):
        return _phased_captions(meta, instructions, frame_info)
    command = (meta.get("command") or {}).get("instruction_text", "")
    attempts = meta.get("attempts") or []
    n_req = sum(it["quantity"] for it in (meta.get("command") or {}).get("items", []))
    att_of = _attempt_of_step(attempts, len(instructions))
    start_of = {}
    caps = []
    for t, instr in enumerate(instructions):
        k = att_of[t]
        start_of.setdefault(k, t)
        lines = [(f"명령: {command}", (235, 235, 235))]
        if k >= 0:
            done = sum(a["outcome"] == "done" for a in attempts[:k])
            lines.append((f"시도 {k + 1}/{len(attempts)} ({attempts[k].get('part_type', '')})   "
                          f"스텝 {t - start_of[k] + 1}/{horizon}   완료 부품 {done}/{n_req}", (235, 235, 235)))
        lines.append((f"지시: {instr or ''}", (170, 200, 255)))
        if k >= 0:
            oc = attempts[k]["outcome"]
            lines.append((f"이 시도 결과: {OUTCOME_KO.get(oc, oc)}", OUTCOME_RGB.get(oc, (235, 235, 235))))
        caps.append(lines)
    return caps


def _end_card_lines(meta: dict):
    status = meta.get("status") or {}
    ok = bool(status.get("success"))
    items = " · ".join(f"{it['part_type']} {it['placed']}/{it['required']}" for it in status.get("per_item") or [])
    extra = {k: v for k, v in (status.get("placed") or {}).items()
             if v and k not in {it["part_type"] for it in status.get("per_item") or []}}
    lines = [("성공" if ok else "실패", (60, 190, 90) if ok else (225, 70, 60)), (items, (235, 235, 235))]
    if extra:
        lines.append(("요청하지 않은 부품: " + ", ".join(f"{k} {v}" for k, v in extra.items()), (235, 150, 40)))
    return lines


def render_annotated_video(panels: Sequence[Sequence[np.ndarray]], instructions: Sequence[Optional[str]],
                           meta: dict, out_path: Path, fps: int = 10, horizon: int = 300, scale: int = 2,
                           frame_info: Optional[Sequence[dict]] = None) -> Path:
    """``panels``: one frame list per camera (same length), shown side by side, each upscaled ``scale``x."""
    import imageio
    from PIL import Image, ImageDraw

    n = min(len(p) for p in panels)
    h0, w0 = panels[0][0].shape[:2]
    W, H = w0 * scale * len(panels), h0 * scale
    size = max(14, min(22, W // 32))
    font, big = _font(size), _font(size * 3, bold=True)
    line_h = size + 8
    band = (4 * line_h + 12 + 1) // 2 * 2
    caps = _captions(meta, list(instructions)[:n], horizon, frame_info)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def compose(t: int) -> Image.Image:
        canvas = Image.new("RGB", (W, H + band), (24, 24, 28))
        for j, p in enumerate(panels):
            img = Image.fromarray(np.ascontiguousarray(p[t])).resize((w0 * scale, h0 * scale), Image.BILINEAR)
            canvas.paste(img, (j * w0 * scale, 0))
        return canvas

    with imageio.get_writer(out_path, fps=fps, macro_block_size=None) as w:
        for t in range(n):
            im = compose(t)
            d = ImageDraw.Draw(im)
            for i, (text, rgb) in enumerate(caps[t]):
                d.text((10, H + 6 + i * line_h), text, font=font, fill=rgb)
            w.append_data(np.asarray(im))
        last = compose(n - 1).point(lambda v: v // 3)
        d = ImageDraw.Draw(last)
        y = (H + band) // 2 - int(size * 2.5)
        for i, (text, rgb) in enumerate(_end_card_lines(meta)):
            f = big if i == 0 else font
            tw = d.textlength(text, font=f)
            d.text(((W - tw) / 2, y), text, font=f, fill=rgb)
            y += int(size * 3.6) if i == 0 else line_h
        frame = np.asarray(last)
        for _ in range(END_CARD_FRAMES):
            w.append_data(frame)
    return out_path


def write_run_index(run_dir: Path) -> Path:
    """``index.md``: one row per episode (outcome, parts placed, command, attempt outcomes, video link)."""
    run_dir = Path(run_dir)
    rows, n_ok = [], 0
    for meta_path in sorted((run_dir / "episodes").glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        status = meta.get("status") or {}
        ok = bool(status.get("success"))
        n_ok += ok
        p, n = placed_of_required(status)
        attempts = meta.get("attempts") or []
        counts = {}
        for a in attempts:
            counts[a["outcome"]] = counts.get(a["outcome"], 0) + 1
        att = ", ".join(f"{outcome_ko(k)} {v}" for k, v in counts.items()) or "-"
        video = meta.get("annotated_video")
        link = "-"
        if video and Path(video).resolve().is_relative_to(run_dir.resolve()):
            link = f"[영상]({Path(video).resolve().relative_to(run_dir.resolve())})"
        cmd = (meta.get("command") or {}).get("instruction_text", "")
        rows.append(f"| {meta_path.parent.name} | {'성공' if ok else '실패'} | {p}/{n} | {cmd} | {att} | "
                    f"{status.get('reason', '')} | {link} |")
    text = [f"# {run_dir.name}", "", f"명령 성공 {n_ok}/{len(rows)}", "",
            "| 에피소드 | 결과 | 옮긴 부품 | 명령 | 시도 결과 | 판정 이유 | 영상 |",
            "|---|---|---|---|---|---|---|", *rows, ""]
    out = run_dir / "index.md"
    out.write_text("\n".join(text))
    return out


__all__ = ["command_slug", "placed_of_required", "video_title", "render_annotated_video", "write_run_index"]
