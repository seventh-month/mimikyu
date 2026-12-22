"""Top-down base map: one square per tile, buildings colour-coded with name + level."""

from __future__ import annotations

import io
import textwrap

from PIL import Image, ImageDraw, ImageFont

from .catalogue import GRID_SIZE, get_type
from .layout import Layout

# Mimikyu's palette (costume yellow, scribble brown-black, cream, cheek pink), the same per
# category as the browser editor (web/editor_template.html, CAT_COLOR), so the two match.
COLOURS = {
    "defense": "#e8877d",
    "resource": "#9cc97a",
    "army": "#86a1cf",
    "townhall": "#f2d35b",
    "builder": "#c99b6b",
    "wall": "#eadcbf",
    "trap": "#b48ac9",
    "other": "#8a7f70",
}
BG = "#17120f"
GRID_LINE = "#2a221b"
BORDER = "#8a6f3a"
TEXT_LIGHT = "#fff6de"
TEXT_DARK = "#2a1f14"
UNSURE_LINE = "#ffe066"  # dashed outline round pieces the scan wasn't sure of
# Below this detection confidence a piece is "unsure": worth a look before building.
UNSURE = 0.5


def unsure(b) -> bool:
    return b.confidence is not None and b.confidence < UNSURE


def _dashed_rect(d: ImageDraw.ImageDraw, box, colour: str, width: int = 3, dash: int = 7) -> None:
    x0, y0, x1, y1 = box
    for a, b, horizontal, fixed in ((x0, x1, True, y0), (x0, x1, True, y1), (y0, y1, False, x0), (y0, y1, False, x1)):
        p = a
        while p < b:
            q = min(p + dash, b)
            d.line([(p, fixed), (q, fixed)] if horizontal else [(fixed, p), (fixed, q)], fill=colour, width=width)
            p += 2 * dash


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_layout(layout: Layout, cell: int = 36, margin: int = 80) -> Image.Image:
    size = GRID_SIZE * cell + 2 * margin
    img = Image.new("RGB", (size, size + 40), BG)
    d = ImageDraw.Draw(img)
    ox, oy = margin, margin + 40

    for i in range(GRID_SIZE + 1):
        d.line([(ox + i * cell, oy), (ox + i * cell, oy + GRID_SIZE * cell)], fill=GRID_LINE)
        d.line([(ox, oy + i * cell), (ox + GRID_SIZE * cell, oy + i * cell)], fill=GRID_LINE)
    d.rectangle([ox, oy, ox + GRID_SIZE * cell, oy + GRID_SIZE * cell], outline=BORDER, width=2)

    if layout.title:
        d.text((margin - 20, 24), layout.title, font=_font(22), fill="#f5ecd6")

    label_font = _font(max(9, cell // 3))
    # Walls first so buildings draw over any overlapping detections.
    for b in sorted(layout.buildings, key=lambda b: b.type != "wall"):
        t = get_type(b.type)
        x0 = ox + b.x * cell
        y0 = oy + b.y * cell
        x1 = x0 + t.size * cell
        y1 = y0 + t.size * cell
        fill = COLOURS.get(t.category, COLOURS["other"])
        d.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=fill, outline="#f5ecd6" if t.category != "wall" else None)
        if t.category == "wall":
            continue
        name = t.name.upper() if t.key != "unknown" else b.type
        level = f"L{b.level}" if b.level is not None else "L?"
        width_chars = max(4, int(t.size * cell / (label_font.size * 0.62)))
        lines = textwrap.wrap(name, width=width_chars) + [level]
        line_h = label_font.size + 1
        ty = (y0 + y1) / 2 - len(lines) * line_h / 2
        colour = TEXT_DARK  # the warm fills are all light enough for dark brown text
        for line in lines:
            tw = d.textlength(line, font=label_font)
            d.text(((x0 + x1) / 2 - tw / 2, ty), line, font=label_font, fill=colour)
            ty += line_h
    # Unsure pieces last, so their outline is on top of everything.
    for b in layout.buildings:
        if unsure(b):
            s = get_type(b.type).size
            x0, y0 = ox + b.x * cell, oy + b.y * cell
            _dashed_rect(d, (x0 - 2, y0 - 2, x0 + s * cell + 2, y0 + s * cell + 2), UNSURE_LINE)
    return img


def render_png_bytes(layout: Layout, **kwargs) -> bytes:
    buf = io.BytesIO()
    render_layout(layout, **kwargs).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _hex(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i: i + 2], 16) for i in (1, 3, 5))


def read_blueprint(img: Image.Image, cell: int = 36, margin: int = 80) -> dict[tuple[int, int], str]:
    """Read a blueprint made by ``render_layout`` (same cell/margin) back into tiles.

    Returns {(x, y): category} for every tile that isn't empty lawn, where category is
    "wall" or the building category its colour stands for. Building names are drawn as
    text, so their types can't be read back; walls can, exactly.
    """
    import numpy as np

    a = np.asarray(img.convert("RGB")).astype(int)
    ox, oy = margin, margin + 40
    if a.shape[1] < ox + GRID_SIZE * cell or a.shape[0] < oy + GRID_SIZE * cell:
        raise ValueError("image is smaller than a blueprint; was it resized?")
    cats = {k: np.array(_hex(v)) for k, v in COLOURS.items()}
    out: dict[tuple[int, int], str] = {}
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            # median over the tile's inside: label text is thin, so the fill colour wins
            px = np.median(a[oy + y * cell + 3: oy + (y + 1) * cell - 3, ox + x * cell + 3: ox + (x + 1) * cell - 3].reshape(-1, 3), axis=0)
            best = min(cats, key=lambda k: np.abs(cats[k] - px).sum())
            if np.abs(cats[best] - px).sum() < 40:
                out[(x, y)] = best
    return out


def contact_sheet(pictures: list[bytes], cols: int = 3, tile: int = 400) -> bytes:
    """``pictures`` (PNG/JPEG bytes) side by side, ``cols`` a row, each in a ``tile``-wide box
    numbered 1, 2, ... in its corner: several saved bases at a glance."""
    rows = max(1, -(-len(pictures) // cols))
    gap = 8
    cell_h = tile * 3 // 4  # most pictures are landscape game screenshots (4:3)
    sheet = Image.new("RGB", (cols * tile + (cols + 1) * gap, rows * cell_h + (rows + 1) * gap), _hex(BG))
    draw = ImageDraw.Draw(sheet)
    font = _font(max(18, tile // 9))
    for n, data in enumerate(pictures):
        x = gap + (n % cols) * (tile + gap)
        y = gap + (n // cols) * (cell_h + gap)
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((tile, cell_h))
            sheet.paste(img, (x + (tile - img.width) // 2, y + (cell_h - img.height) // 2))
        except Exception:  # noqa: BLE001 - a broken picture just leaves its box empty
            pass
        r = tile // 7
        draw.ellipse((x + 6, y + 6, x + 6 + r, y + 6 + r), fill=_hex(COLOURS["townhall"]), outline=_hex(BG), width=2)
        draw.text((x + 6 + r / 2, y + 6 + r / 2), str(n + 1), fill=_hex(TEXT_DARK), font=font, anchor="mm")
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
