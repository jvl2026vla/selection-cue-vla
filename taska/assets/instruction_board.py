"""Instruction board (지령 화면) image: the "부품 선별 지령 (PARTS SORTING INSTRUCTION)" table.

The image is written to a PNG that the ``InstructionMonitor`` uses as its screen texture;
robosuite's hard reset recompiles the model each episode so the file is re-read per reset.

Layout (default 1024 x 640, scaled proportionally for other sizes):
    header bar (dark, green accent)  "부품 선별 지령 (PARTS SORTING INSTRUCTION)"
    sub line                         "작업자: <ko> (WORKER: <en>)"
    table: 번호 (NO.) | 부품 이미지 (PART IMAGE) | 부품명 (PART NAME) | 선별 수량 (QUANTITY)
    footer status bar                "수행 중... (IN PROGRESS...)"
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from taska.assets.parts import board_label
from taska.tasks.command_sampler import Command

FONT_DIR_DEFAULT = Path(__file__).resolve().parent / "fonts"
DEJAVU_DIR = Path("/usr/share/fonts/truetype/dejavu")

STATUS_TEXT = {
    "in_progress": ("수행 중... (IN PROGRESS...)", "IN PROGRESS..."),
    "standby": ("대기 중 (STANDBY)", "STANDBY"),
    "done": ("완료 (DONE)", "DONE"),
}

# colours
C_HEADER = (38, 38, 40)
C_ACCENT = (0, 150, 136)
C_SUB = (232, 245, 233)
C_TABLE_HEAD = (226, 226, 226)
C_GRID = (158, 158, 158)
C_ROW_A = (255, 255, 255)
C_ROW_B = (247, 247, 247)
C_FOOTER = (38, 38, 40)
C_TEXT = (20, 20, 20)
C_TEXT_MUTED = (90, 90, 90)

_WARNED = {"font": False}


@dataclass
class BoardFonts:
    title: ImageFont.FreeTypeFont
    sub: ImageFont.FreeTypeFont
    header: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont
    qty: ImageFont.FreeTypeFont
    num: ImageFont.FreeTypeFont
    footer: ImageFont.FreeTypeFont
    korean: bool
    regular_path: Optional[str]
    bold_path: Optional[str]


def _font(path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    if path is not None:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def load_fonts(font_dir: Optional[str | Path] = None, scale: float = 1.0) -> BoardFonts:
    d = Path(font_dir) if font_dir else FONT_DIR_DEFAULT
    reg, bold = d / "NanumGothic-Regular.ttf", d / "NanumGothic-Bold.ttf"
    korean = reg.exists() and bold.exists()
    if korean:
        reg_p, bold_p = str(reg), str(bold)
    else:
        if not _WARNED["font"]:
            warnings.warn(
                f"NanumGothic fonts not found in {d}; instruction board will use DejaVu with "
                "English-only labels. Run scripts/fetch_fonts.py to enable Korean text.")
            _WARNED["font"] = True
        dj_r, dj_b = DEJAVU_DIR / "DejaVuSans.ttf", DEJAVU_DIR / "DejaVuSans-Bold.ttf"
        reg_p = str(dj_r) if dj_r.exists() else None
        bold_p = str(dj_b) if dj_b.exists() else None
    s = scale
    return BoardFonts(
        title=_font(bold_p, int(40 * s)), sub=_font(reg_p, int(26 * s)), header=_font(bold_p, int(22 * s)),
        body=_font(reg_p, int(30 * s)), qty=_font(bold_p, int(40 * s)), num=_font(reg_p, int(30 * s)),
        footer=_font(bold_p, int(28 * s)), korean=korean, regular_path=reg_p, bold_path=bold_p,
    )


def board_rows(command: Optional[Command]) -> List[Tuple[int, str, int]]:
    """[(no, part_type, quantity)] in command order."""
    if command is None:
        return []
    return [(i + 1, it.part_type, int(it.quantity)) for i, it in enumerate(command.items)]


def _ko(fonts: BoardFonts, ko_en: str, en: str) -> str:
    return ko_en if fonts.korean else en


def _fit_font(draw: ImageDraw.ImageDraw, text: str, path: Optional[str], size: int, max_w: int):
    f = _font(path, size)
    while size > 10 and draw.textlength(text, font=f) > max_w:
        size -= 1
        f = _font(path, size)
    return f


def _center_text(draw, box, text, font, fill):
    x0, y0, x1, y1 = box
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    w, h = r - l, b - t
    draw.text((x0 + (x1 - x0 - w) / 2 - l, y0 + (y1 - y0 - h) / 2 - t), text, font=font, fill=fill)


def _center_multiline(draw, box, lines: Sequence[str], font, fill, gap=4):
    x0, y0, x1, y1 = box
    sizes = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
    hs = [b - t for (_, t, _, b) in sizes]
    total = sum(hs) + gap * (len(lines) - 1)
    y = y0 + (y1 - y0 - total) / 2
    for ln, (l, t, r, b) in zip(lines, sizes):
        w = r - l
        draw.text((x0 + (x1 - x0 - w) / 2 - l, y - t), ln, font=font, fill=fill)
        y += (b - t) + gap


def render_instruction_board(
    command: Optional[Command],
    icons: Dict[str, Image.Image],
    fonts: BoardFonts,
    worker_ko: str = "팀명_로봇명",
    worker_en: str = "TEAM_ROBOT_NAME",
    size: Tuple[int, int] = (1024, 640),
    status: str = "in_progress",
) -> Image.Image:
    W, H = size
    s = W / 1024.0
    img = Image.new("RGB", (W, H), C_ROW_A)
    d = ImageDraw.Draw(img)

    # header ------------------------------------------------------------------
    d.rectangle([0, 0, W, int(92 * s)], fill=C_HEADER)
    d.rectangle([0, 0, W, int(8 * s)], fill=C_ACCENT)
    title = _ko(fonts, "부품 선별 지령 (PARTS SORTING INSTRUCTION)", "PARTS SORTING INSTRUCTION")
    d.text((int(32 * s), int(30 * s)), title, font=fonts.title, fill=(255, 255, 255))
    d.rectangle([0, int(92 * s), W, int(140 * s)], fill=C_SUB)
    sub = _ko(fonts, f"작업자: {worker_ko} (WORKER: {worker_en})", f"WORKER: {worker_en}")
    d.text((int(32 * s), int(101 * s)), sub, font=fonts.sub, fill=C_TEXT_MUTED)

    # table -------------------------------------------------------------------
    x_cols = [int(v * s) for v in (24, 120, 380, 820, 1000)]
    y_head0, y_head1 = int(150 * s), int(214 * s)
    y_body1 = int(572 * s)
    d.rectangle([x_cols[0], y_head0, x_cols[-1], y_head1], fill=C_TABLE_HEAD)
    heads = [
        (["번호", "(NO.)"], ["NO."]),
        (["부품 이미지", "(PART IMAGE)"], ["PART IMAGE"]),
        (["부품명", "(PART NAME)"], ["PART NAME"]),
        (["선별 수량", "(QUANTITY)"], ["QUANTITY"]),
    ]
    for c, (ko, en) in enumerate(heads):
        _center_multiline(d, (x_cols[c], y_head0, x_cols[c + 1], y_head1), ko if fonts.korean else en,
                          fonts.header, C_TEXT)

    rows = board_rows(command)
    n = len(rows)
    row_h = min(int(88 * s), (y_body1 - y_head1) // max(n, 1))
    y = y_head1
    for k, (no, pt, qty) in enumerate(rows):
        y0, y1 = y, y + row_h
        d.rectangle([x_cols[0], y0, x_cols[-1], y1], fill=C_ROW_A if k % 2 == 0 else C_ROW_B)
        _center_text(d, (x_cols[0], y0, x_cols[1], y1), str(no), fonts.num, C_TEXT)
        icon = icons.get(pt)
        if icon is not None:
            ih = max(row_h - int(8 * s), 8)
            ic = icon.resize((ih, ih), Image.LANCZOS)
            cx = (x_cols[1] + x_cols[2]) // 2
            img.paste(ic, (cx - ih // 2, y0 + (row_h - ih) // 2), ic)
        label = board_label(pt, korean=fonts.korean)
        max_w = x_cols[3] - x_cols[2] - int(24 * s)
        f_lbl = _fit_font(d, label, fonts.regular_path, fonts.body.size, max_w)
        l, t, r, b = d.textbbox((0, 0), label, font=f_lbl)
        d.text((x_cols[2] + int(14 * s) - l, y0 + (row_h - (b - t)) / 2 - t), label, font=f_lbl, fill=C_TEXT)
        _center_text(d, (x_cols[3], y0, x_cols[4], y1), str(qty), fonts.qty, C_TEXT)
        y = y1
    y_table_end = y if n > 0 else y_head1 + row_h
    if n == 0:
        d.rectangle([x_cols[0], y_head1, x_cols[-1], y_table_end], fill=C_ROW_A)
    # grid
    lw = max(int(2 * s), 1)
    for xc in x_cols:
        d.line([(xc, y_head0), (xc, y_table_end)], fill=C_GRID, width=lw)
    yy = y_head0
    d.line([(x_cols[0], yy), (x_cols[-1], yy)], fill=C_GRID, width=lw)
    d.line([(x_cols[0], y_head1), (x_cols[-1], y_head1)], fill=C_GRID, width=lw)
    for k in range(1, n + 1):
        yk = y_head1 + k * row_h
        d.line([(x_cols[0], yk), (x_cols[-1], yk)], fill=C_GRID, width=lw)

    # footer ------------------------------------------------------------------
    y_f0 = int(580 * s)
    d.rectangle([0, y_f0, W, H], fill=C_FOOTER)
    # signal / battery glyphs (left)
    bx = int(24 * s)
    for i in range(4):
        hbar = int((8 + 6 * i) * s)
        d.rectangle([bx + i * int(10 * s), H - int(18 * s) - hbar, bx + i * int(10 * s) + int(6 * s), H - int(18 * s)],
                    fill=(120, 220, 120))
    bx2 = bx + int(60 * s)
    d.rectangle([bx2, y_f0 + int(20 * s), bx2 + int(44 * s), y_f0 + int(40 * s)], outline=(200, 200, 200), width=lw)
    d.rectangle([bx2 + int(3 * s), y_f0 + int(23 * s), bx2 + int(41 * s), y_f0 + int(37 * s)], fill=(120, 220, 120))
    d.text((bx2 + int(54 * s), y_f0 + int(17 * s)), "100%", font=fonts.sub, fill=(220, 220, 220))
    ko_txt, en_txt = STATUS_TEXT.get(status, STATUS_TEXT["in_progress"])
    txt = _ko(fonts, ko_txt, en_txt)
    l, t, r, b = d.textbbox((0, 0), txt, font=fonts.footer)
    d.text((W - int(32 * s) - (r - l) - l, y_f0 + (H - y_f0 - (b - t)) / 2 - t), txt, font=fonts.footer,
           fill=(255, 255, 255))
    return img


class InstructionBoardRenderer:
    """Caches fonts and icons once; renders the board for a Command and writes the PNG texture."""

    def __init__(self, monitor_cfg: Optional[dict] = None, icons: Optional[Dict[str, Image.Image]] = None):
        cfg = monitor_cfg or {}
        self.size = tuple(int(v) for v in cfg.get("board_size", (1024, 640)))
        self.worker_ko = str(cfg.get("worker_ko", "팀명_로봇명"))
        self.worker_en = str(cfg.get("worker_en", "TEAM_ROBOT_NAME"))
        self.fonts = load_fonts(cfg.get("font_dir"), scale=self.size[0] / 1024.0)
        if icons is None:
            from taska.assets.part_icons import load_icons  # renders with mujoco.Renderer if missing
            icons = load_icons()
        self.icons = icons

    def render(self, command: Optional[Command], status: Optional[str] = None) -> Image.Image:
        if status is None:
            status = "standby" if command is None else "in_progress"
        return render_instruction_board(command, self.icons, self.fonts, self.worker_ko, self.worker_en,
                                        size=self.size, status=status)

    def write_png(self, command: Optional[Command], path: str | Path, flip_v: bool = False,
                  status: Optional[str] = None) -> Path:
        img = self.render(command, status)
        if flip_v:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, format="PNG")
        return path


if __name__ == "__main__":
    import argparse

    from taska.tasks.command_sampler import CommandItem, command_instruction

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="docs/board_demo.png")
    args = ap.parse_args()
    items = [CommandItem("flange_nut", 2), CommandItem("gear_ring", 1), CommandItem("spacer_ring", 1),
             CommandItem("hex_nut", 3), CommandItem("dome_nut", 1)]
    cmd = Command(items=items, instruction_text=command_instruction(items))
    r = InstructionBoardRenderer()
    p = r.write_png(cmd, args.out)
    print("saved", p, "korean font:", r.fonts.korean)
