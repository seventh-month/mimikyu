"""Top-down base map: one square per tile, buildings colour-coded with their picture and name."""

from __future__ import annotations

import base64
import functools
import io
import logging

from PIL import Image, ImageDraw, ImageFont

from .catalogue import GRID_SIZE, get_type
from .layout import Layout

log = logging.getLogger(__name__)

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
EDGE = "#f5ecd6"  # the line round each building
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


MARK_LINE = "#ff7aa8"  # cheek pink: what a tweak moved
CELL, MARGIN = 40, 28  # pixels: a tile, and the space round the map
HEADER = 40  # the title and the colour key, above the map
KEY = (("defense", "Defences"), ("resource", "Resources"), ("army", "Army"), ("builder", "Builders"), ("wall", "Walls"))


def _bold(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return _font(size)


@functools.lru_cache(maxsize=1)
def _pictures() -> dict[str, Image.Image]:
    """{type: its picture}, the same ones as in the browser editor. Empty when they aren't there
    (the blueprint then has names only)."""
    from .editor import pictures

    out = {}
    try:
        for key, url in pictures().items():
            out[key] = Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))).convert("RGBA")
    except Exception:  # noqa: BLE001 - a scan is worth having without them
        log.exception("couldn't load the building pictures for blueprints")
    return out


@functools.lru_cache(maxsize=256)
def _picture(key: str, width: int, height: int) -> Image.Image | None:
    img = _pictures().get(key)
    if img is None:
        return None
    f = min(width / img.width, height / img.height)
    return img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))), Image.LANCZOS)


@functools.lru_cache(maxsize=256)
def _name_lines(name: str, room: int, sizes: tuple[int, ...]) -> tuple[int, tuple[str, ...]]:
    """(font size, lines): the biggest of ``sizes`` that fits ``name`` in ``room`` pixels on one or
    two lines; the smallest, however many lines it takes, if none does."""
    lines: list[str] = []
    for size in sizes:
        font, lines = _bold(size), []
        for word in name.split():
            if lines and font.getlength(f"{lines[-1]} {word}") <= room:
                lines[-1] += f" {word}"
            else:
                lines.append(word)
        if len(lines) <= 2 and all(font.getlength(line) <= room for line in lines):
            break
    return size, tuple(lines)


def _draw_building(img: Image.Image, d: ImageDraw.ImageDraw, box, b, cell: int) -> None:
    """One building: its colour, its picture, and its name under it."""
    x0, y0, x1, y1 = box
    t = get_type(b.type)
    d.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=COLOURS.get(t.category, COLOURS["other"]), outline=EDGE)
    name = t.name.partition(" (")[0] if t.key != "unknown" else b.type
    if b.level is not None:
        name += f" {b.level}"
    big = max(8, round(cell * (0.4 if t.size > 2 else 0.33)))  # small ones: more room for the picture
    size, lines = _name_lines(name, x1 - x0 - 6, tuple(range(big, max(7, big - 6), -1)))
    line_h = size + 1
    ty = y1 - 4 - line_h * len(lines)
    pic = _picture(t.key, x1 - x0 - 8, ty - y0 - 5) if ty - y0 > cell // 2 else None
    if pic is not None:
        img.paste(pic, (round((x0 + x1 - pic.width) / 2), round((y0 + 4 + ty - pic.height) / 2)), pic)
    else:  # just the name, in the middle
        ty = (y0 + y1 - line_h * len(lines)) / 2
    for line in lines:
        d.text(((x0 + x1) / 2, ty), line, font=_bold(size), fill=TEXT_DARK, anchor="ma")
        ty += line_h


def render_layout(layout: Layout, cell: int = CELL, margin: int = MARGIN, marked=()) -> Image.Image:
    """The blueprint. ``marked``: buildings to outline (what a tweak moved)."""
    size = GRID_SIZE * cell + 2 * margin
    img = Image.new("RGB", (size, size + HEADER), BG)
    d = ImageDraw.Draw(img)
    ox, oy = margin, margin + HEADER

    for i in range(GRID_SIZE + 1):
        d.line([(ox + i * cell, oy), (ox + i * cell, oy + GRID_SIZE * cell)], fill=GRID_LINE)
        d.line([(ox, oy + i * cell), (ox + GRID_SIZE * cell, oy + i * cell)], fill=GRID_LINE)
    d.rectangle([ox, oy, ox + GRID_SIZE * cell, oy + GRID_SIZE * cell], outline=BORDER, width=2)

    # What the colours mean, top right; the title gets the room that leaves.
    mid, x = (margin + HEADER) / 2, float(size - margin)
    if size >= 1200:  # a small one has no room for it
        font = _bold(20)
        for cat, label in reversed(KEY):
            x -= font.getlength(label)
            d.text((x, mid), label, font=font, fill="#f5ecd6", anchor="lm")
            x -= 28
            d.rectangle([x, mid - 10, x + 20, mid + 10], fill=COLOURS[cat])
            x -= 26
    if layout.title:
        title, font = layout.title, _bold(26)
        while len(title) > 1 and font.getlength(title) > x - margin:
            title = title[:-2].rstrip() + "…"
        d.text((margin, mid), title, font=font, fill="#f5ecd6", anchor="lm")

    # Walls first so buildings draw over any overlapping detections.
    for b in sorted(layout.buildings, key=lambda b: b.type != "wall"):
        t = get_type(b.type)
        x0, y0 = ox + b.x * cell, oy + b.y * cell
        x1, y1 = x0 + t.size * cell, y0 + t.size * cell
        if t.category == "wall":
            d.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=COLOURS["wall"])
        else:
            _draw_building(img, d, (x0, y0, x1, y1), b, cell)
    for b in marked:
        s = get_type(b.type).size
        x0, y0 = ox + b.x * cell, oy + b.y * cell
        d.rectangle((x0 - 2, y0 - 2, x0 + s * cell + 2, y0 + s * cell + 2), outline=BG, width=7)
        d.rectangle((x0, y0, x0 + s * cell, y0 + s * cell), outline=MARK_LINE, width=4)
    # Unsure pieces last, so their outline is on top of everything.
    for b in layout.buildings:
        if unsure(b):
            s = get_type(b.type).size
            x0, y0 = ox + b.x * cell, oy + b.y * cell
            box = (x0 - 2, y0 - 2, x0 + s * cell + 2, y0 + s * cell + 2)
            d.rectangle(box, outline=BG, width=6)  # dark between the dashes: yellow alone is lost on a wall
            _dashed_rect(d, box, UNSURE_LINE, width=5)
    return img


def render_png_bytes(layout: Layout, **kwargs) -> bytes:
    buf = io.BytesIO()
    render_layout(layout, **kwargs).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _hex(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i: i + 2], 16) for i in (1, 3, 5))


def read_blueprint(img: Image.Image, cell: int | None = None, margin: int | None = None) -> dict[tuple[int, int], str]:
    """Read a blueprint made by ``render_layout`` back into tiles. ``cell`` and ``margin`` are worked
    out from its size: as it's made now, or as it was before 2026-12-25 (36 and 80).

    Returns {(x, y): category} for every tile that isn't empty lawn, where category is
    "wall" or the building category its colour stands for. Building types can't be read back
    from their names and pictures; walls can, exactly.
    """
    import numpy as np

    a = np.asarray(img.convert("RGB")).astype(int)
    if cell is None or margin is None:
        cell, margin = (36, 80) if a.shape[1] == GRID_SIZE * 36 + 2 * 80 else (CELL, MARGIN)
    ox, oy = margin, margin + HEADER
    if a.shape[1] < ox + GRID_SIZE * cell or a.shape[0] < oy + GRID_SIZE * cell:
        raise ValueError("image is smaller than a blueprint; was it resized?")
    cats = {k: np.array(_hex(v)) for k, v in COLOURS.items()}
    lawn, edge = np.array(_hex(BG)), np.array(_hex(EDGE))

    def near(px, colour) -> float:
        return float((np.abs(px.reshape(-1, 3) - colour).sum(axis=1) < 40).mean())

    out: dict[tuple[int, int], str] = {}
    rest = set()  # building tiles
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            px = a[oy + y * cell + 3: oy + (y + 1) * cell - 3, ox + x * cell + 3: ox + (x + 1) * cell - 3]
            if near(px, cats["wall"]) > 0.6:
                out[(x, y)] = "wall"
            elif near(px, lawn) < 0.6:
                rest.add((x, y))
    # A building's picture hides its colour on some tiles, so each building is read as a whole: its
    # tiles are those with no edge line between them.
    while rest:
        group, todo = set(), [rest.pop()]
        while todo:
            x, y = todo.pop()
            group.add((x, y))
            px, py = ox + x * cell, oy + y * cell
            for n, line in (((x - 1, y), a[py + 3: py + cell - 3, px + 1]), ((x, y - 1), a[py + 1, px + 3: px + cell - 3]),
                            ((x + 1, y), a[py + 3: py + cell - 3, px + cell - 1]),
                            ((x, y + 1), a[py + cell - 1, px + 3: px + cell - 3])):
                if n in rest and near(line, edge) < 0.6:
                    rest.remove(n)
                    todo.append(n)
        share = {k: sum(near(a[oy + y * cell + 3: oy + (y + 1) * cell - 3, ox + x * cell + 3: ox + (x + 1) * cell - 3], c)
                        for x, y in group) for k, c in cats.items() if k != "wall"}
        out.update(dict.fromkeys(group, max(share, key=share.get)))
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
