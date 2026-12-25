"""Pictures made from screenshots of a village: just the village, cut out of the scenery, and the same
with outlines on it, round what a scan read or where a build's pieces belong. For people to look at;
nothing is measured from them."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .catalogue import get_type
from .grid import VillageGrid
from .layout import Layout
from .render import BG, COLOURS, UNSURE_LINE, _bold, _hex, unsure

QUALITY = 90  # JPEG
LINES_WIDTH = 1600  # an outlined picture is at least this wide (small ones are enlarged first: crisp lines)
MAX_WIDTH = 2000
OFF_TARGET = "#ff3b30"
OUTLINE = {**COLOURS, "townhall": "#ffffff"}  # not its yellow: that's what unsure pieces have
GOOD = ("placed", "corrected")


def _bgr(colour: str) -> tuple[int, int, int]:
    return _hex(colour)[::-1]


def village(frame: np.ndarray, grid: VillageGrid, min_width: int = 0) -> tuple[np.ndarray, VillageGrid]:
    """``frame`` cut down to the village with a little scenery round it, and its grid there. Made at
    least ``min_width`` and at most MAX_WIDTH wide."""
    corners = np.array([grid.top, grid.right, grid.bottom, grid.left], dtype=float)
    tile, (h, w) = grid.tile_width_px, frame.shape[:2]
    # Buildings stand up from their tiles: more room above than below.
    x0, y0 = np.floor(corners.min(axis=0) - (2 * tile, 3 * tile)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0) + (2 * tile, 1.5 * tile)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError("the village isn't in the picture")
    cut = frame[y0:y1, x0:x1]
    f = min(max(1.0, min_width / cut.shape[1]), MAX_WIDTH / cut.shape[1])
    if f != 1:
        cut = cv2.resize(cut, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    moved = [tuple((c - (x0, y0)) * f) for c in corners]
    return cut.copy(), VillageGrid(*moved)


def _foot(grid: VillageGrid, x: int, y: int, size: int, inset: float = 0.0) -> np.ndarray:
    a, b = inset, size - inset
    return grid.to_px([(x + a, y + a), (x + b, y + a), (x + b, y + b), (x + a, y + b)])


def _line(img: np.ndarray, pts: np.ndarray, colour: str, width: int) -> None:
    """A closed line with a dark edge, so it shows on any scenery."""
    p = [np.round(pts * 16).astype(np.int32)]
    cv2.polylines(img, p, True, _bgr(BG), width + 2, cv2.LINE_AA, 4)
    cv2.polylines(img, p, True, _bgr(colour), width, cv2.LINE_AA, 4)


def _dashes(img: np.ndarray, pts: np.ndarray, colour: str, width: int, dash: float = 9.0) -> None:
    _line(img, pts, BG, width)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, round(float(np.hypot(*(b - a))) / dash / 2))
        for i in range(n):
            p, q = a + (b - a) * (i / n), a + (b - a) * ((i + 0.55) / n)
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), _bgr(colour), width, cv2.LINE_AA)


def _walls(img: np.ndarray, grid: VillageGrid, tiles: list[tuple[int, int]], colour: str = COLOURS["wall"]) -> None:
    """One line round each run of walls, not round each of 350 tiles."""
    if not tiles:
        return
    mask = np.zeros(img.shape[:2], np.uint8)
    for x, y in tiles:
        cv2.fillConvexPoly(mask, np.round(_foot(grid, x, y, 1)).astype(np.int32), 255)
    lines, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, lines, -1, _bgr(BG), 4, cv2.LINE_AA)
    cv2.drawContours(img, lines, -1, _bgr(colour), 2, cv2.LINE_AA)


def _label(img: np.ndarray, spots: list[tuple[float, float, str, str]]) -> np.ndarray:
    """Names on the picture: (middle x, top y, text, colour) each, kept inside it and moved down
    where two would overlap."""
    if not spots:
        return img
    pic = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d, font, taken = ImageDraw.Draw(pic), _bold(max(14, round(img.shape[1] / 90))), []
    for x, y, text, colour in sorted(spots, key=lambda s: s[1]):
        w, h = font.getlength(text) + 12, font.size + 8
        x = min(max(2, x - w / 2), pic.width - w - 2)
        y = min(max(2, y), pic.height - h - 2)
        for _ in range(12):
            if not any(x < a + c and a < x + w and y < b + e and b < y + h for a, b, c, e in taken):
                break
            y += h + 2
        if y > pic.height - h:
            continue
        taken.append((x, y, w, h))
        d.rounded_rectangle((x, y, x + w, y + h), radius=6, fill=BG, outline=colour, width=2)
        d.text((x + w / 2, y + h / 2), text, font=font, fill=colour, anchor="mm")
    return cv2.cvtColor(np.asarray(pic), cv2.COLOR_RGB2BGR)


def _outline(img: np.ndarray, grid: VillageGrid, layout: Layout, special) -> None:
    """Every piece but the ``special`` ones: a thin line round walls, one in its colour round a building."""
    _walls(img, grid, [(b.x, b.y) for b in layout.buildings if b.type == "wall" and not special(b)])
    for b in layout.buildings:
        t = get_type(b.type)
        if t.category != "wall" and not special(b):
            _line(img, _foot(grid, b.x, b.y, t.size, 0.08), OUTLINE.get(t.category, COLOURS["other"]), 2)


def scan_picture(frame: np.ndarray, grid: VillageGrid, layout: Layout) -> bytes:
    """What a scan read, drawn on the screenshot it read it from (JPEG): unsure buildings in yellow
    dashes, named, and unsure walls in a yellow line."""
    img, g = village(frame, grid, LINES_WIDTH)
    _outline(img, g, layout, unsure)
    _walls(img, g, [(b.x, b.y) for b in layout.buildings if b.type == "wall" and unsure(b)], UNSURE_LINE)
    names = []
    for b in layout.buildings:
        if unsure(b) and b.type != "wall":
            t = get_type(b.type)
            pts = _foot(g, b.x, b.y, t.size)
            _dashes(img, pts, UNSURE_LINE, 3)
            names.append((pts[:, 0].mean(), pts[:, 1].max() + 2, f"{t.name}?", UNSURE_LINE))
    return _jpeg(_label(img, names))


def result_picture(frame: np.ndarray, grid: VillageGrid) -> bytes:
    """A finished base, without the scenery round it (JPEG)."""
    return _jpeg(village(frame, grid)[0])


def targets_picture(frame: np.ndarray, grid: VillageGrid, layout: Layout, steps) -> bytes:
    """A finished base with where each piece belongs (JPEG): those that missed their spot in red,
    named. ``steps``: BuildReport.steps."""
    img, g = village(frame, grid, LINES_WIDTH)
    bad = {(s.x, s.y) for s in steps if s.status not in GOOD}
    _outline(img, g, layout, lambda b: (b.x, b.y) in bad)
    names = []
    for b in layout.buildings:
        if (b.x, b.y) in bad:
            t = get_type(b.type)
            pts = _foot(g, b.x, b.y, t.size)
            _line(img, pts, OFF_TARGET, 3)
            if t.category != "wall":
                names.append((pts[:, 0].mean(), pts[:, 1].max() + 2, t.name, OFF_TARGET))
    return _jpeg(_label(img, names))


def read(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("that isn't a picture")
    return img


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        raise ValueError("couldn't save the picture")
    return buf.tobytes()
