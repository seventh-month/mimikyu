"""Rebuild a scanned layout in the game's layout editor by driving the screen over ADB.

Before starting, in the game: open Village Edit Mode on a spare layout, use
"Remove All" so every building is in the inventory tray, zoom all the way out so the
whole village is visible, then leave the screen alone until the builder finishes.

For each building in the layout the builder:

1. finds its card in the tray (scrolling the tray if needed; cards are recognised from
   the icons labelled with ``autobuild calibrate`` / ``autobuild label``),
2. drags the card to the building's tile, holding still before letting go (the game
   lifts a dragged building above the finger, by DROP_OFFSET tiles; a release while still
   moving leaves it trailing behind),
3. taps the scenery outside the village to deselect, screenshots, and finds which tiles changed: every
   building, walls included, stands on a grass patch one tile wider than its footprint
   all round, and the patch's lowest tile pins the footprint,
4. flags it if it landed on the wrong tile, and nudges the drop offset so later drops
   land right. (Moving a placed building is unreliable: short drags are ignored and a
   drag that misses the building pans the camera, so misplaced ones are left for you.)

It never presses Save: check the result and save it yourself.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from .pace import PACE, trial_lines, quick_slides
from .catalogue import CATALOGUE, GRID_SIZE, get_type
from .grid import VillageGrid
from .layout import Building, Layout
from .tray import IGNORE, Card, IconLibrary, Tray, TrayNotFound, find_tray, tray_changed, tray_dimmed
from .wallruns import ARROW_CHECKS, ARROW_GRAB, AXES, MIN_START, ArrowAim, Leg, Tile, is_short, on_grid, plan_legs


class Screen(Protocol):
    def screenshot(self) -> np.ndarray: ...
    def tap(self, x: float, y: float) -> None: ...
    def drag(self, x1: float, y1: float, x2: float, y2: float, ms: int = 700) -> None: ...
    def drag_path(self, points, step: float = 0.15) -> None: ...


@dataclass
class StepResult:
    type: str
    x: int
    y: int
    status: str  # placed | corrected | misplaced | not_found | failed
    landed: tuple[int, int] | None = None
    note: str = ""
    sure: bool = False  # a scan of the finished base says so too (recheck.py)


@dataclass
class BuildReport:
    steps: list[StepResult] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.steps:
            out[s.status] = out.get(s.status, 0) + 1
        return out

    def to_json(self) -> str:
        return json.dumps({"counts": self.counts(), "steps": [s.__dict__ for s in self.steps]}, indent=2)


def shifted(grid: VillageGrid, dx: float, dy: float) -> VillageGrid:
    move = lambda p: (p[0] + dx, p[1] + dy)  # noqa: E731
    return VillageGrid(move(grid.top), move(grid.right), move(grid.bottom), move(grid.left))


# In edit mode every building, walls included, stands on a grass patch one tile bigger than
# its footprint on every side.
PATCH_RING = 1
# Types with no tray card of their own, and the card the game lists them under. A Multi
# Mortar goes down as a Mortar; its mode is set once it's on the layout.
TRAY_CARD = {"multi_mortar": "mortar"}
REFUSED = "refused: the spot is taken"
UNCHECKED = "(not checked)"
TRAY_UNCHANGED = "the tray didn't change"  # a trap the game refused
WALL_ALERT = 8  # walls checked one by one after a checked wall went wrong
START_TRIES = 3  # drops of a wall run's first wall, when one lands off target and is taken back
# Where to tap a piece to select it for Remove, as a fraction of its footprint from its back
# corner (0.5 is the middle): towards the back, away from taller sprites in front of it.
REMOVE_TAP = 0.35
# Pause between the finger's moves when dragging a card onto the village (it makes four).
# All the pauses live in basebot/pace.py (read at each drop: the fill slows them down).
DROP_STEP = PACE["drop_step"]
# Where a dropped building's footprint centre lands relative to the finger, in tiles
# (measured on MuMu, 1600x1200, fully zoomed out), for odd-sized footprints (1: walls and
# other odd sizes without their own entry) and even ones (0: 2x2, 4x4), which the game snaps
# half a tile differently. Learnt further while building, but only from drops that miss: one
# that lands on target snaps to whole tiles, so it only says this is within half a tile of the
# truth. So it has to start near the middle of what works.
# 3x3s used the walls' x of -1.5 until 2026-12-25, close to the limit for them: the grid reads
# up to 0.15 of a tile out at the village's edges, which took those planned at x = 0 over it,
# one tile in (27 of 149, against under 2% from x = 6 on). The two builds that happened to run
# at -1.2 to -1.4: 0 of 90. Walls are centred at -1.5 (0.8% miss, both ways alike).
DROP_OFFSET = {1: (-1.5, -1.0), 3: (-1.3, -1.0), 0: (-1.5, -1.5)}
# A landing further than this from where a piece should have gone, in tiles, teaches the aim nothing:
# the offset can't be that far out. Learning from such misreadings took the 3x3s' aim two tiles off
# (2026-12-25), and every building after with it.
DROP_LEARN_MOST = 1.6
# Score bonus for the intended tile when reading where a building landed.
TARGET_PRIOR = 4
# A tile holds a new wall when the back half of its footprint changed by more than this (mean
# of the brightest channel's difference at WALL_SAMPLES). The back half, because a wall's
# sprite rises over the tile behind it, but its own body always covers it. Measured on MuMu
# (2026-12-21, classic and colosseum lawns, level 1 and 18 walls): new walls 79-119; grass
# rings, the tile past a run's end and tiles behind a wall at most 48. (The whole middle of
# the tile: walls down to 53 on the colosseum lawn, others up to 61.)
# 55 since 2026-12-25: a line of level 1 walls measured 62-92, and 64 cut it short at the ninth.
WALL_SEEN = 55
# A fainter tile still counts when the row is seen to go on past it: the game lays unbroken lines.
WALL_FAINT, WALL_GAP = 40, 3
WALL_SAMPLES = (0.15, 0.3, 0.45)
# A wall's big arrow shows when the spots ARROW_CHECKS tiles out changed by more than this on
# average. The big arrows pulse in and out (~1.2 s): measured 46-116 there over a pulse; the
# small arrows that move a wall reach 33 at most. A miss gets a second look half a pulse later.
ARROW_SEEN = 45
ARROW_PULSE = 0.6
# Longest finger move between two points of an arrow drag, in tiles.
ARROW_STEP = 3.0


def footprint_centre(b: Building) -> tuple[float, float]:
    s = get_type(b.type).size
    return b.x + s / 2, b.y + s / 2


def build_order(layout: Layout) -> list[Building]:
    """Big buildings first (they're easiest to locate and teach the drop offset), walls last.
    (With ``wall_runs`` the builder lays the walls first anyway, as straight runs.)"""
    rest = [b for b in layout.buildings if b.type != "wall"]
    walls = [b for b in layout.buildings if b.type == "wall"]
    rest.sort(key=lambda b: (-get_type(b.type).size, b.type, b.y, b.x))
    walls.sort(key=lambda b: (b.y, b.x))
    return rest + walls


def _hipass(img: np.ndarray) -> np.ndarray:
    """Grey, minus its blur: the scenery's detail, without the lighting."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 6)


INPUTS = ("tap", "drag", "drag_path", "drag_tap", "slide")


# The least time the game gets between one input settling and the next press: before a card is
# picked up, and before a tap that follows a drop. The picture work used to take this long; now it
# takes a few ms, so the rest is asked for. A build at 0.2 s put down 444 of 444 pieces
# (2026-12-25); traps at about 0.17 s went missing (2026-12-22).
REST, REST_TAP = 0.2, 0.1


class ViewLost(Exception):  # not a RuntimeError: the bot reads those as "the build didn't start"
    """The village isn't where it was on screen, and where it is can't be told."""


VIEW_LOOKS = 4  # screenshots looked at, half a second apart, before the view counts as lost


class TimedScreen:
    """Wraps a Screen: times every screenshot and input (for the timing line in the build log)
    and keeps the latest screenshot while no input has happened since (``last``), so the next
    stillness check can start from it instead of taking a fresh one."""

    def __init__(self, screen):
        self._screen = screen
        self.calls: dict[str, int] = {}
        self.secs: dict[str, float] = {}
        self.last: np.ndarray | None = None
        self.input_done = 0.0  # when the latest input had settled

    def rest_left(self, seconds: float) -> float:
        """How much longer until the latest input is ``seconds`` old (0 for a pretend device,
        which has no pauses of its own)."""
        if not getattr(self._screen, "settle", 0):
            return 0.0
        return max(0.0, self.input_done + seconds - time.perf_counter())

    def __getattr__(self, name):
        f = getattr(self._screen, name)
        if name != "screenshot" and name not in INPUTS:
            return f

        def timed(*args, **kwargs):
            if name in INPUTS:
                self.last = None
            t = time.perf_counter()
            try:
                out = f(*args, **kwargs)
            finally:
                self.calls[name] = self.calls.get(name, 0) + 1
                self.secs[name] = self.secs.get(name, 0.0) + time.perf_counter() - t
                if name in INPUTS:
                    self.input_done = time.perf_counter()
            if name == "screenshot":
                self.last = out
            return out
        return timed


def still_frame(screen: Screen, tries: int = 0, prev: np.ndarray | None = None) -> tuple[np.ndarray, Tray]:
    """Screenshot once the tray has stopped sliding, with its cards found. ``prev``: a
    screenshot taken since the last input, which counts as the first of the two that must
    agree. The second is never taken before the game has had its ``REST``."""
    tries = tries or max(10, round(2.5 / max(PACE["still"], 0.01)))  # about 2.5 s in all
    first = prev is None
    if first:
        prev = screen.screenshot()
    err: Exception | None = None
    rest = screen.rest_left(REST) if isinstance(screen, TimedScreen) else 0.0
    for i in range(tries):
        pause = PACE["still"] if first or i > 0 else 0.0
        if i == 0:
            pause = max(pause, rest)
        if pause:
            time.sleep(pause)
        cur = screen.screenshot()
        try:
            tray = find_tray(cur)
        except TrayNotFound as e:
            err, prev = e, cur
            continue
        if not tray_changed(prev, cur, tray):
            return cur, tray
        prev = cur
    if err:
        raise err
    return cur, find_tray(cur)


def scroll_tray(screen: Screen, frame: np.ndarray, tray: Tray, direction: int) -> None:
    """Slide the tray; direction +1 reveals cards further right."""
    w = frame.shape[1]
    y = (tray.y0 + tray.y1) / 2
    a, b = (0.75 * w, 0.25 * w) if direction > 0 else (0.25 * w, 0.75 * w)
    screen.drag(a, y, b, y, ms=1200)
    time.sleep(PACE["tray"])  # let the tray stop


# The tray always lists pieces in one order: walls first, the traps at the end with Tornado Trap
# the last of them, then Giga Bomb, then the decorations, which are never placed. (No saved tray
# of 830 had a piece to the right of a Tornado Trap or a decoration.)
LAST_PIECE, LAST_TRAP = "giga_bomb", "tornado_trap"


def shows_last_piece(tray: Tray) -> bool:
    """Is there nothing to place to the right of the cards on screen? Known from the tray's own
    order, so the decorations needn't be slid through to find out."""
    names = [c.label for c in tray.cards]
    for i, name in enumerate(names):
        rest = names[i + 1:]
        if any(k not in (None, IGNORE) for k in rest):
            continue  # a piece further on: this card isn't past the last one
        if name == LAST_PIECE:
            return True
        if name == LAST_TRAP:
            return bool(rest)  # the next card is on screen too: Giga Bomb would be there
        if name == IGNORE:
            return IGNORE in rest  # two of them: one could be a piece misread
    return False


CARRIED = 0.93  # a card still on screen after a slide matches 0.97 or more; another card, 0.82 at most


def carried(before: np.ndarray, tray: Tray, after: np.ndarray, direction: int) -> bool:
    """Is the furthest whole card on ``before`` (the way the tray went) still whole on ``after``?
    Then no card went by without being on one of the two pictures."""
    c = tray.cards[-1 if direction > 0 else 0]
    strip = after[max(0, tray.y0 - 3): tray.y1 + 4]
    # (its picture only: the tray's scroll arrows sit over the edge of the first and last cards)
    return float(cv2.matchTemplate(strip, c.icon(before), cv2.TM_CCOEFF_NORMED).max()) >= CARRIED


def card_picture(card: Card, frame: np.ndarray) -> np.ndarray:
    """A tray card's building picture, small: enough to tell one wall level's card from another's."""
    return cv2.resize(card.icon(frame), (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def same_picture(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.abs(a - b).mean()) < 10


def camera_shift(ref: np.ndarray, frame: np.ndarray, grid: VillageGrid, tray_top: int) -> tuple[float, float] | None:
    """How far the camera moved between two screenshots, from the scenery outside the village
    (which buildings never cover). None if the two can't be lined up confidently."""
    h, w = frame.shape[:2]
    mask = np.ones((h, w), np.float32)
    cv2.fillConvexPoly(mask, np.int32([grid.top, grid.right, grid.bottom, grid.left]), 0)
    # the village moves with the camera: blank out where it is in either picture
    mask = cv2.erode(mask, np.ones((61, 61), np.uint8))
    mask[tray_top:] = 0
    mask[: int(0.08 * h)] = 0  # title bar

    def prep(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return (g - cv2.GaussianBlur(g, (0, 0), 6)) * mask

    a, b = prep(ref), prep(frame)
    (dx, dy), response = cv2.phaseCorrelate(a, b)
    if response < 0.1 or np.hypot(dx, dy) > 0.25 * w:
        return None
    # Check the scenery really matches once shifted (a zoom change can't be lined up this way).
    back = cv2.warpAffine(b, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h))
    keep = (mask > 0) & (cv2.warpAffine(mask, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h)) > 0)
    va, vb = a[keep], back[keep]
    if va.size < 1000:
        return None
    ncc = float(((va - va.mean()) * (vb - vb.mean())).mean() / (va.std() * vb.std() + 1e-6))
    if ncc < 0.6:
        return None
    return float(dx), float(dy)


# Fixed HUD areas (fractions of the screen: x0, y0, x1, y1): the clan/chat button on the left,
# the wrench on the right and the "Drag buildings from the inventory" hint above the tray.
HUD_BOXES = [(0.0, 0.42, 0.12, 0.58), (0.90, 0.42, 1.0, 0.58), (0.27, 0.74, 0.73, 0.83)]


def camera_transform(ref: np.ndarray, frame: np.ndarray, ref_grid: VillageGrid, tray_top: int,
                     min_inliers: int = 40) -> np.ndarray | None:
    """How the camera moved and zoomed between two screenshots, as a 2x3 similarity transform
    (ref pixels -> frame pixels), from features of the scenery around the village (stands,
    statues: things that never change, unlike the lawn). None if it can't be matched."""
    h, w = frame.shape[:2]
    if ref.shape != frame.shape:
        return None
    keep = np.full((h, w), 255, np.uint8)
    keep[tray_top:] = 0
    keep[: int(0.08 * h)] = 0  # title
    # On-screen buttons and hints stay put when the camera moves: matching them says "no
    # movement" whatever the camera did (a zoomed-in walls run once used the old grid this way).
    for x0, y0, x1, y1 in HUD_BOXES:
        keep[int(y0 * h): int(y1 * h), int(x0 * w): int(x1 * w)] = 0
    ref_keep = keep.copy()
    cv2.fillConvexPoly(ref_keep, np.int32([ref_grid.top, ref_grid.right, ref_grid.bottom, ref_grid.left]), 0)
    ref_keep = cv2.erode(ref_keep, np.ones((41, 41), np.uint8))
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), ref_keep)
    k2, d2 = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), keep)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, *b in pairs if b and a.distance < 0.75 * b[0].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None or int(inliers.sum()) < min_inliers:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.75 < scale < 1.33 or abs(M[1, 0]) > 0.02 * scale:  # zoom only, never rotation
        return None
    return M


def transformed(grid: VillageGrid, M: np.ndarray) -> VillageGrid:
    pts = cv2.transform(np.float32([grid.top, grid.right, grid.bottom, grid.left]).reshape(-1, 1, 2), M)
    return VillageGrid(*(tuple(map(float, p)) for p in pts.reshape(-1, 2)))


def tiles_changed(grid: VillageGrid, before: np.ndarray, after: np.ndarray, tray_top: int) -> np.ndarray:
    """44x44 bool map of tiles whose centre area changed between two screenshots."""
    corners = tuple(tuple(map(float, p)) for p in (grid.top, grid.right, grid.bottom, grid.left))
    ys, xs, visible = _tile_samples(corners, after.shape[:2], int(tray_top))
    # Only the pixels looked at are compared, not the whole picture.
    diff = np.abs(before[ys, xs].astype(np.int16) - after[ys, xs]).max(axis=-1).astype(np.float32)
    return (diff.mean(axis=2) > 18) & visible


@lru_cache(maxsize=16)
def _tile_samples(corners, shape: tuple[int, int], tray_top: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nine pixels in the middle of every tile (rows, columns), and which tiles are all on screen."""
    u = np.array([0.3, 0.5, 0.7])
    tx, ty, du, dv = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), u, u, indexing="ij")
    pts = VillageGrid(*corners).to_px(np.stack([tx + du, ty + dv], axis=-1).reshape(-1, 2))
    pts = pts.reshape(GRID_SIZE, GRID_SIZE, 9, 2)
    h, w = shape
    xs = pts[..., 0].astype(int)
    ys = pts[..., 1].astype(int)
    visible = ((xs >= 0) & (xs < w) & (ys >= 0) & (ys < tray_top)).all(axis=2)
    return ys.clip(0, h - 1), xs.clip(0, w - 1), visible


class Scenery:
    """Has the view moved since ``frame``? A look at a few thousand sharp points of the scenery
    outside the village: a move of even part of a pixel changes most of them, and nothing else
    does (someone walking past changes a few; a popup dims them all, which counts as moved, so
    it's worked out properly). Working out how far the view moved takes 80-100 ms, which every
    piece paid though it hardly ever moves; this takes about 1 ms."""

    POINTS = 3000
    SHARP = 24  # least change from one pixel to the next at a point, in grey levels
    SAME = 3.0  # most the middle point may differ by with nothing moved, in grey levels

    def __init__(self, frame: np.ndarray, grid: VillageGrid, tray_top: int):
        h, w = frame.shape[:2]
        mask = np.ones((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.int32([grid.top, grid.right, grid.bottom, grid.left]), 0)
        mask = cv2.erode(mask, np.ones((61, 61), np.uint8))
        mask[max(0, tray_top - 5):] = 0
        mask[: int(0.08 * h)] = 0  # title bar
        for x0, y0, x1, y1 in HUD_BOXES:  # buttons stay put when the view moves
            mask[int(y0 * h): int(y1 * h), int(x0 * w): int(x1 * w)] = 0
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Sharp both ways, so a move either way shows. (Sobel adds up 8 pixels' worth.)
        sharp = np.minimum(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1))) / 8
        ys, xs = np.nonzero((mask > 0) & (sharp > self.SHARP / 2))
        keep = np.linspace(0, len(ys) - 1, min(self.POINTS, len(ys))).astype(int)
        self.ys, self.xs, self.shape = ys[keep], xs[keep], frame.shape
        self.was = frame[self.ys, self.xs].astype(np.int16)

    def same(self, frame: np.ndarray) -> bool:
        """Is the view on ``frame`` just where it was? False when there's too little to tell by."""
        if frame.shape != self.shape or len(self.ys) < 300:
            return False
        return float(np.median(np.abs(frame[self.ys, self.xs] - self.was).max(axis=1))) <= self.SAME


def frame_view(screen, ref: np.ndarray, ref_grid: VillageGrid, tray_top: int,
               log: Callable[[str], None] = print) -> VillageGrid | None:
    """Get the camera back to where it was on ``ref`` (fully zoomed out, the village in the
    same place), and return the village grid on screen. After a reload the game opens zoomed
    in and off centre. None if the view can't be matched to ``ref``."""
    from .device import pinch_out

    try:
        pinch_out(screen, rounds=2)
    except Exception:  # noqa: BLE001 - no touchscreen (tests, images): carry on as is
        pass
    for _ in range(3):
        frame = screen.screenshot()
        M = camera_transform(ref, frame, ref_grid, tray_top)
        if M is None:
            return None
        grid = transformed(ref_grid, M)
        dx, dy = np.array(ref_grid.top) - np.array(grid.top)
        if np.hypot(dx, dy) < 4:
            return grid
        log(f"  moving the view by ({dx:.0f}, {dy:.0f}) px")
        # Pan by dragging on scenery left of the village, which doesn't react to touches.
        p = np.array([0.08 * frame.shape[1], 0.65 * frame.shape[0]])
        q = p + (dx, dy)
        screen.drag_path([p, p + (q - p) * 0.3, p + (q - p) * 0.7, q, q], step=0.2)
        time.sleep(PACE["pan"])
    frame = screen.screenshot()
    M = camera_transform(ref, frame, ref_grid, tray_top)
    return None if M is None else transformed(ref_grid, M)


class BuildCancelled(Exception):
    """Someone pressed Cancel: the builder stopped before its next piece."""


class AutoBuilder:
    def __init__(
        self,
        screen: Screen,
        library: IconLibrary,
        grid: VillageGrid,
        verify_walls: bool = True,
        log: Callable[[str], None] = print,
        max_corrections: int = 1,
        drop_offset: dict[int, tuple[float, float]] | None = None,
        debug_dir: str | Path | None = None,
        cancelled: Callable[[], bool] | None = None,
        wall_check_every: int = 1,
        wall_runs: bool = True,
    ):
        self.cancelled = cancelled  # checked before each piece; True stops with BuildCancelled
        # Lay the walls first, as straight runs with the editor's wall arrows (see wallruns.py),
        # before any building: an empty lawn never blocks a run.
        self.wall_runs = wall_runs
        self.arrow = ArrowAim()
        self.select_pause = PACE["select"]  # after tapping a wall, for its arrows to show
        self.force_check = False  # check the next wall drop whatever wall_check_every says
        self.tray_top: int | None = None
        self.arrow_drags = 0
        # Wall cards (their pictures) that seemed to have too few walls left for the arrows to
        # show, with how many times; and the card the chain being laid came from. New chains
        # start from a card with no strikes if there is one, then one with a single strike.
        self.low_walls: list[list] = []  # [picture, strikes]
        self.run_card: np.ndarray | None = None
        self.run_blocked = False  # the last extend_run stopped at a wall it couldn't go on from
        # With verify_walls, check one wall in this many (1: every wall). A wall that's off target
        # or refused switches checking back on for the next WALL_ALERT walls. In between, a
        # refused wall still shows: its tray count hasn't dropped on the next piece's screenshot.
        self.wall_check_every = max(1, wall_check_every)
        self.walls_unchecked = 0  # walls dropped since the last checked one
        self.wall_alert = 0  # walls still to check after a bad one
        self.pending_wall: tuple[Building, Card, np.ndarray, StepResult] | None = None
        self.filling = False
        self.debug_dir = Path(debug_dir) if debug_dir else None
        self._debug_jobs: list = []  # debug pictures being written in the background
        self.screen = screen if isinstance(screen, TimedScreen) else TimedScreen(screen)
        self.started = time.perf_counter()
        self.library = library
        self.bad_tiles = np.zeros((GRID_SIZE, GRID_SIZE), bool)  # under fill drops the game refused
        self.tray_labels: set[str] = set()  # every card label seen in the tray (see survey_tray)
        self.known_cards: set[str] = set()  # the same over the whole build: the fill starts tray_labels afresh
        # While not None, pictures of tray cards no labelled icon matches (see fill)
        self.unknown_icons: list[np.ndarray] | None = None
        self.unrecognised: list[Path] = []  # where the fill saved the cards it couldn't name
        self.unrecognised_count = 0  # how many different such cards the fill saw
        self.grid0 = grid
        self.grid = grid
        self.verify_walls = verify_walls
        self.log = log
        self.max_corrections = max_corrections
        self.ref: np.ndarray | None = None  # first screenshot, for spotting camera drift
        self.scenery: Scenery | None = None  # as it was when the view was last worked out
        # Footprint centre minus finger, in tiles, per size parity (1 = odd, 0 = even), or for
        # one size where it has its own.
        prior = drop_offset or DROP_OFFSET
        self.prior = {k: np.array(v, float) for k, v in prior.items()}
        # Where checked drops really landed relative to the finger, per parity, less their size's
        # starting value (walls go down first: theirs mustn't replace the 3x3s'). Landings snap
        # to whole tiles, so each is the true offset plus up to half a tile either way; their
        # average finds the true offset even when it sits right on a snapping boundary.
        self.seen: dict[int, list[np.ndarray]] = {0: [], 1: []}
        # The same per size: sizes of one parity don't always land alike (a 2x2 Hero Banner
        # went a tile off where 4x4s were right, 2026-12-21), so once a size has a few checked
        # drops of its own they win.
        self.seen_size: dict[int, list[np.ndarray]] = {}
        # Look for cards that left the tray once more at the end of the fill. Off when the
        # layout is shared straight after: pieces left over then get put down anyway.
        self.final_sweep = True
        self.unknown_pictures: list[np.ndarray] = []  # one per tray card no icon matched
        self.checked = 0  # drops verified so far
        self.patched = np.zeros((GRID_SIZE, GRID_SIZE), bool)  # tiles under placed buildings' grass
        self.occupied = np.zeros((GRID_SIZE, GRID_SIZE), bool)  # placed buildings' footprints
        # Tiles behind placed buildings (lower x and y), which their sprites may hide.
        self.hidden = np.zeros((GRID_SIZE, GRID_SIZE), bool)
        self.walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)  # placed walls, to tell inside from outside
        self.pieces: list[tuple[str, int, int]] = []  # what's been put down where (as read)
        self.targets: dict[tuple[str, int, int], Building] = {}  # piece as read -> where it was meant to go
        self.requeue: list[Building] = []  # pieces sent back to the tray, to place again
        self.removals: dict[tuple[str, int, int], int] = {}  # times each target's piece was taken back off
        self.base_occupied = np.zeros((GRID_SIZE, GRID_SIZE), bool)  # taken before this builder started
        # The layout being built: where things are meant to be. Readings can be a tile out, so
        # the fill pass trusts both (taken if either says so; enclosed by either set of walls).
        self.planned = np.zeros((GRID_SIZE, GRID_SIZE), bool)
        self.planned_walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
        self.tray_dir = 1  # +1 reveals cards further right
        # Quick slides of the tray (see slide_tray): on until one passes a card or is ignored.
        self.quick_slides = quick_slides()
        self.quick_slid = self.quick_tried = False  # one has worked; the last slide was one
        self.exhausted: set[str] = set()
        self.failures: dict[str, int] = {}  # failed drops in a row, per type
        self.last_still: np.ndarray | None = None  # the latest still picture of the map (kept if the build stops)
        self.succeeded: set[str] = set()  # types that have gone down (so their icon label is right)
        self.retried: set[tuple[str, int, int]] = set()

    # ---- geometry -------------------------------------------------------
    SIZE_SAMPLES = 3  # checked drops of one size before they're trusted over its parity's

    def prior_for(self, size: int) -> np.ndarray:
        return self.prior[size if size in self.prior else size % 2]

    def drop(self, size: int) -> np.ndarray:
        own = self.seen_size.get(size, [])
        if len(own) >= self.SIZE_SAMPLES:
            return np.mean(own[-15:], axis=0)
        seen = self.seen[size % 2]
        if len(seen) < 2:
            return self.prior_for(size)
        return self.prior_for(size) + np.mean(seen[-15:], axis=0)

    def learn_drop(self, size: int, seen: np.ndarray) -> None:
        if np.abs(seen - self.prior_for(size)).max() > DROP_LEARN_MOST:
            return  # a misreading (or the view moved), not how the game lifts a piece
        self.seen[size % 2].append(seen - self.prior_for(size))
        self.seen_size.setdefault(size, []).append(seen)

    def tile_px(self, tx: float, ty: float) -> np.ndarray:
        return self.grid.to_px([(tx, ty)])[0]

    def track_camera(self, frame: np.ndarray, tray_top: int) -> None:
        """Follow small camera moves by aligning the scenery outside the village with the first frame."""
        if self.ref is None or frame.shape != self.ref.shape:
            self.ref = frame
            return
        if self.scenery is not None and self.scenery.same(frame):
            return  # just where it was when that was last worked out
        for look in range(VIEW_LOOKS):
            if look:  # something in the way, maybe: look again
                time.sleep(0.5)
                frame = self.screen.screenshot()
            grid = self.find_view(frame, tray_top)
            if grid is not None:
                break
        else:
            raise ViewLost("The village moved on screen and I couldn't tell where to, so I stopped "
                           "rather than put pieces in the wrong place.")
        dx, dy = np.subtract(grid.top, self.grid0.top)
        if np.abs(np.subtract(grid.top, self.grid.top)).max() > 1.5:
            self.log(f"  camera moved by ({dx:.0f}, {dy:.0f}) px, following it")
        self.grid = grid
        self.scenery = Scenery(frame, self.grid, tray_top)

    def find_view(self, frame: np.ndarray, tray_top: int) -> VillageGrid | None:
        """The village's grid on ``frame``, from the scenery round it. None if it can't be told:
        never a guess. (Moves of over three tiles used to be left out without a word: one of four
        tiles put 100 pieces of the 2026-12-25 build in the wrong place.)"""
        shift = camera_shift(self.ref, frame, self.grid0, tray_top)
        if shift is not None:
            return shifted(self.grid0, *shift)
        M = camera_transform(self.ref, frame, self.grid0, tray_top)  # further, or zoomed
        return None if M is None else transformed(self.grid0, M)

    def changed_tiles(self, before: np.ndarray, after: np.ndarray, tray_top: int) -> np.ndarray:
        return tiles_changed(self.grid, before, after, tray_top)

    def locate(self, before: np.ndarray, after: np.ndarray, b: Building, tray_top: int) -> tuple[int, int] | None:
        """Top-left tile of the building that appeared near b's target (see ``locate_scored``)."""
        found = self.locate_scored(before, after, b, tray_top)
        return None if found is None else found[0]

    def locate_scored(self, before, after, b: Building, tray_top: int):
        """(top-left tile, confident) of the building that appeared near b's target.

        Candidates overlapping a building already down are impossible (the game never lets
        footprints overlap). The rest are scored on:
        * its footprint, which its sprite always redraws: these tiles should have changed;
        * the 1-tile grass ring around it, where not already under earlier grass: changed too;
        * the strips just past its far (high x, high y) edges, outside any grass: unchanged
          (the sprite only rises the other way).
        ``confident`` is False when another position scores nearly as well, so the reading
        shouldn't be trusted for learning the drop offset."""
        size = get_type(b.type).size
        changed = self.changed_tiles(before, after, tray_top)
        known = ~self.hidden  # tiles a neighbour's sprite might hide say nothing either way
        free = ~self.patched & known
        scores: list[tuple[int, tuple[int, int]]] = []
        for x in range(max(0, b.x - 4), min(GRID_SIZE - size, b.x + 4) + 1):
            for y in range(max(0, b.y - 4), min(GRID_SIZE - size, b.y + 4) + 1):
                if self.occupied[x: x + size, y: y + size].any():
                    continue
                foot = changed[x: x + size, y: y + size]
                seen_f = known[x: x + size, y: y + size]
                hit_f = int(foot.sum())
                if hit_f == 0:
                    continue
                miss_f = int((~foot & seen_f).sum())
                x0, y0 = max(0, x - PATCH_RING), max(0, y - PATCH_RING)
                x1, y1 = min(GRID_SIZE, x + size + PATCH_RING), min(GRID_SIZE, y + size + PATCH_RING)
                ring = free[x0:x1, y0:y1].copy()
                ring[x - x0: x - x0 + size, y - y0: y - y0 + size] = False
                pc = changed[x0:x1, y0:y1]
                hit_r = int((pc & ring).sum())
                miss = miss_f + int((~pc & ring).sum())
                edge = 0
                if x1 < GRID_SIZE:
                    ys = slice(y0, min(GRID_SIZE, y1 + 1))
                    edge += int((changed[x1, ys] & free[x1, ys]).sum())
                if y1 < GRID_SIZE:
                    edge += int((changed[x0:x1, y1] & free[x0:x1, y1]).sum())
                score = 2 * hit_f + hit_r - miss - 2 * edge
                # Drops nearly always land on target, so it wins near-ties (on the village's
                # edge half the grass ring is off the grid and a tile inwards scores about the same).
                if (x, y) == (b.x, b.y):
                    score += TARGET_PRIOR
                scores.append((score, (x, y)))
        if not scores:
            return None
        scores.sort(reverse=True)
        best_score, best = scores[0]
        runner_up = scores[1][0] if len(scores) > 1 else -10**6
        return best, best_score - runner_up >= 3

    def mark_patch(self, key: str, x: int, y: int, record: bool = True) -> None:
        if record:
            self.pieces.append((key, x, y))
        s = get_type(key).size
        self.occupied[x: x + s, y: y + s] = True
        if key == "wall":
            self.walls[x, y] = True
        self.hidden[max(0, x - s): x + s, max(0, y - s): y + s] = True
        self.patched[max(0, x - PATCH_RING): x + s + PATCH_RING, max(0, y - PATCH_RING): y + s + PATCH_RING] = True

    def unmark(self, key: str, x: int, y: int) -> None:
        """Forget a piece at (x, y) (it's been moved): rebuild the tile maps without it."""
        try:
            self.pieces.remove((key, x, y))
        except ValueError:
            return
        for m in (self.occupied, self.hidden, self.patched, self.walls):
            m[:] = False
        self.occupied |= self.base_occupied
        for k, px, py in self.pieces:
            self.mark_patch(k, px, py, record=False)

    # ---- popups ---------------------------------------------------------
    def scenery_point(self, frame: np.ndarray, avoid_x: float) -> tuple[float, float]:
        """A spot on the scenery outside the village (nothing there reacts to a tap), on the
        side of the screen away from ``avoid_x`` so it misses a popup drawn over there."""
        h, w = frame.shape[:2]
        diamond = np.float32([self.grid.top, self.grid.right, self.grid.bottom, self.grid.left])
        sides = sorted((0.08 * w, 0.92 * w), key=lambda x: -abs(x - avoid_x))
        for x in sides:
            p = (float(x), 0.25 * h)
            if cv2.pointPolygonTest(diamond, p, False) < 0:
                return p
        return float(sides[0]), 0.25 * h

    def save_debug(self, b: Building, before: np.ndarray, after: np.ndarray, tag: str = "") -> None:
        if not self.debug_dir:
            return
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        stem = self.debug_dir / f"{b.type}_{b.x}_{b.y}{'_' + tag if tag else ''}"
        # Written in the background (~0.2 s for the pair): the build doesn't wait for the disk.
        job = threading.Thread(target=lambda: (cv2.imwrite(f"{stem}_before.png", before),
                                               cv2.imwrite(f"{stem}_after.png", after)), daemon=True)
        job.start()
        self._debug_jobs = [j for j in self._debug_jobs if j.is_alive()] + [job]

    def wait_for_debug(self) -> None:
        """Let the debug pictures still being written finish."""
        for j in self._debug_jobs:
            j.join()
        self._debug_jobs = []

    def close_popup(self, frame: np.ndarray, avoid_x: float | None = None) -> np.ndarray:
        """If a popup is dimming the screen, tap outside it until it's gone. Returns the
        latest screenshot."""
        for _ in range(3):
            if not tray_dimmed(frame):
                return frame
            x = frame.shape[1] / 2 if avoid_x is None else avoid_x
            self.log("  a popup opened; closing it")
            self.screen.tap(*self.scenery_point(frame, x))
            time.sleep(PACE["popup"])
            frame = self.screen.screenshot()
        return frame

    def still(self) -> tuple[np.ndarray, Tray]:
        """``still_frame``, closing a popup first if one is hiding the tray."""
        try:
            return still_frame(self.screen, prev=self.screen.last)
        except TrayNotFound:
            frame = self.screen.screenshot()
            if not tray_dimmed(frame):
                raise
            self.close_popup(frame)
            return still_frame(self.screen)

    # ---- tray -----------------------------------------------------------
    def read_tray(self) -> tuple[np.ndarray, Tray]:
        return self.label(*self.still())

    def label(self, frame: np.ndarray, tray: Tray) -> tuple[np.ndarray, Tray]:
        """Name the cards on a still frame, and follow the camera."""
        self.last_still = frame
        tray = self.library.label_tray(frame, tray)
        self.track_camera(frame, tray.top)
        self.tray_labels |= {c.label for c in tray.cards if c.label}
        self.known_cards |= self.tray_labels
        if self.unknown_icons is not None:
            self.unknown_icons += [c.icon(frame) for c in tray.cards if c.label is None]
        return frame, tray

    def find_card(self, wanted: set[str], start: tuple[np.ndarray, Tray] | None = None
                  ) -> tuple[Card, np.ndarray, Tray] | None:
        """A card of a ``wanted`` type, scrolling the tray both ways if needed. ``start``: a
        labelled still frame of the tray just read, so it needn't be read again."""
        if self.cancelled is not None and self.cancelled():  # before every piece, building or filling
            raise BuildCancelled()
        ends: set[int] = set()  # the ways there's nothing more to see
        frame, tray = start or self.read_tray()
        for _ in range(60):
            for c in tray.cards:
                if c.label in wanted:
                    return c, frame, tray
            if shows_last_piece(tray):
                ends.add(1)
            if wanted == {"wall"} and len({c.label for c in tray.cards} - {None, IGNORE}) >= 2:
                ends.add(1)  # walls come before every other piece
            if len(ends) >= 2:
                return None
            if self.tray_dir in ends:
                self.tray_dir = -self.tray_dir
            after, after_tray, moved = self.slide_tray(frame, tray, self.tray_dir)
            if not moved:
                ends.add(self.tray_dir)
                self.tray_dir = -self.tray_dir
            frame, tray = self.label(after, after_tray)  # already still: no need to wait again
        return None

    def slide_tray(self, frame: np.ndarray, tray: Tray, direction: int) -> tuple[np.ndarray, Tray, bool]:
        """Slide the tray on: the still frame after, its tray, and whether it moved at all (if
        not, that's its end). Quick, long slides while they can be shown to skip no card; the
        slow, shorter ones they replaced otherwise."""
        for _ in range(2):  # not moving is the end, or a slide the game ignored: ask twice
            if not self.quick_slide(tray, direction, frame.shape[1]):
                break
            after, after_tray = self.stopped()
            if not tray_changed(frame, after, tray):
                if self.quick_slid:
                    continue
                break  # not seen one work yet: ask with a slow one
            if carried(frame, tray, after, direction):
                self.quick_slid = True
                return after, after_tray, True
            self.log("  a quick slide of the tray may have passed a card; going back, and slowly from now on")
            self.save_debug(Building("tray_slide", 0, 0), frame, after)
            self.quick_slides = False
            for _ in range(4):
                scroll_tray(self.screen, after, after_tray, -direction)
                back, back_tray = self.still()
                moved = tray_changed(after, back, after_tray)
                after, after_tray = back, back_tray
                if not moved or carried(frame, tray, after, direction):
                    break
            return after, after_tray, True
        else:
            return after, after_tray, False
        scroll_tray(self.screen, frame, tray, direction)
        after, after_tray = self.still()
        moved = tray_changed(frame, after, tray)
        if moved and self.quick_slides and self.quick_tried:
            self.quick_slides = False
            self.log("  the game ignored a quick slide of the tray; slowly from now on")
        return after, after_tray, moved

    def quick_slide(self, tray: Tray, direction: int, width: int) -> bool:
        """A quick slide of the tray, if the device has them and they've done no harm. It goes
        about five and a half of the eight cards on screen (the slow one: four)."""
        self.quick_tried = False
        slide = getattr(self.screen, "slide", None) if self.quick_slides else None
        a, b = (0.83 * width, 0.17 * width) if direction > 0 else (0.17 * width, 0.83 * width)
        y = (tray.y0 + tray.y1) / 2
        if slide is None or not slide(a, y, b, y):
            self.quick_slides = False
            return False
        self.quick_tried = True
        return True

    def stopped(self) -> tuple[np.ndarray, Tray]:
        """The tray at a dead stop after a quick slide. ``still`` lets it creep a little, and a
        card that creeps between two pictures looks like one whose count went down."""
        frame, tray = self.still()
        for _ in range(8):
            time.sleep(0.05)
            now = self.screen.screenshot()
            crept = float(cv2.absdiff(frame[tray.y0: tray.y1], now[tray.y0: tray.y1]).mean())
            frame = now
            if crept < 1.0:
                break
        return frame, find_tray(frame)

    # ---- main loop ------------------------------------------------------
    def resume(self, done: list[tuple[str, int, int, tuple[int, int]]]) -> None:
        """Buildings an earlier run already put down: (type, target x, target y, landed)."""
        self.done = {(t, x, y) for t, x, y, _ in done}
        self.succeeded |= {t for t, _, _, _ in done}
        for t, x, y, (lx, ly) in done:
            self.mark_patch(t, lx, ly)
            self.targets[(t, lx, ly)] = Building(t, x, y)

    def build(self, layout: Layout) -> BuildReport:
        report = BuildReport()
        self.started = time.perf_counter()
        for line in trial_lines():
            self.log(line)
        # Some buildings have no tray card of their own: the game lists them under another
        # type (a Multi Mortar is a Mortar card), so place them from that type's cards.
        layout = Layout([replace(b, type=TRAY_CARD.get(b.type, b.type)) for b in layout.buildings], layout.title)
        for b in layout.buildings:
            sz = get_type(b.type).size
            self.planned[b.x: b.x + sz, b.y: b.y + sz] = True
            if b.type == "wall":
                self.planned_walls[b.x, b.y] = True
        todo = build_order(layout)
        done = set(getattr(self, "done", set()))
        if done:
            left = []
            for b in todo:
                if (b.type, b.x, b.y) in done:
                    done.discard((b.type, b.x, b.y))
                else:
                    left.append(b)
            self.log(f"resuming: {len(todo) - len(left)} already placed")
            todo = left
        unknown = {b.type for b in todo} - self.library.labels
        if unknown:
            self.log(f"no labelled tray icons for: {', '.join(sorted(unknown))} (run `autobuild calibrate`); skipping them")
        for b in [b for b in todo if b.type in unknown]:
            report.steps.append(StepResult(b.type, b.x, b.y, "not_found", note="no labelled icon"))
        todo = [b for b in todo if b.type not in unknown]
        if self.wall_runs:
            self.build_wall_runs(todo, report)

        total = len(todo)
        while todo or self.pending_wall is not None:
            if not todo:  # the last wall went unchecked: look before finishing (it may need a retry)
                self.settle_wall(self.still()[0], report, todo)
                continue
            if self.wall_runs:  # walls first: the ones the runs left, before any building
                phase = [b for b in todo if b.type == "wall"] or todo
            else:
                phase = [b for b in todo if b.type != "wall"] or todo
            wanted = {b.type for b in phase} - self.exhausted
            if not wanted:
                for b in phase:
                    report.steps.append(StepResult(b.type, b.x, b.y, "not_found", note="none left in the tray"))
                    todo.remove(b)
                continue
            t0 = time.perf_counter()
            found = self.find_card(wanted)
            if found is None:
                self.log(f"  none of {', '.join(sorted(wanted))} left in the tray")
                self.exhausted |= wanted
                continue
            card, frame, tray = found
            self.settle_wall(frame, report, todo)  # only ever adds to todo
            # Of the buildings of that type still to place, take the next in build order.
            b = next(x for x in phase if x.type == card.label)
            todo.remove(b)
            done = total - len(todo)
            res = self.place(b, card, frame, tray)
            report.steps.append(res)
            if self.requeue:  # pieces taken back off the layout: place them again
                todo += [p for p in self.requeue if p not in todo]
                total += len(self.requeue)
                self.requeue.clear()
            where = f" (landed {res.landed})" if res.status in ("misplaced", "corrected", "removed") else ""
            self.log(f"[{done}/{total}] {b.type} -> ({b.x}, {b.y}): {res.status}{where} {res.note}".rstrip()
                     + f" [{time.perf_counter() - t0:.1f}s]")
            if res.status == "removed":
                key = (b.type, b.x, b.y)
                report.steps.pop()
                self.removals[key] = self.removals.get(key, 0) + 1
                if self.removals[key] <= 2:  # another drop later, once the aim has learnt from more drops
                    todo.append(b)
                else:  # still off target: leave it in the tray for the fill, at its own spot
                    report.steps.append(StepResult(b.type, b.x, b.y, "failed", res.landed,
                                                   note="kept landing off target; left in the tray"))
                continue
            if res.status == "failed":
                key = (b.type, b.x, b.y)
                if key not in self.retried:  # one more go later on: the next drop often just works
                    self.retried.add(key)
                    todo.append(b)
                    report.steps.pop()  # only the retry's result goes in the report
                # Card was there but nothing appeared. Three in a row for a type that has never
                # gone down usually means a wrong icon label. A type that has gone down has the
                # right label, so its failures are about the spot and it keeps going.
                self.failures[b.type] = self.failures.get(b.type, 0) + 1
                # Drops the game refused mean the spot is taken (a scan can see walls that
                # aren't there, or something sits a tile off), so allow a good run of those;
                # a piece going down but not showing up points at a wrong label sooner.
                limit = 8 if res.note == REFUSED else 3
                if self.failures[b.type] >= limit and b.type not in self.succeeded:
                    self.log(f"  giving up on {b.type}: check its tray icon label")
                    self.exhausted.add(b.type)
            else:
                self.failures[b.type] = 0
                if res.status != "not_found":
                    self.succeeded.add(b.type)
        self.release_missed(layout, report)
        self.wait_for_debug()
        self.log_timing("build", len(report.steps))
        return report

    def log_timing(self, what: str, pieces: int) -> None:
        """One log line on where the time went since the start of ``what``: the device's
        screenshots and inputs, and the rest (image work and the pauses that let the game settle)."""
        start, self.started = self.started, time.perf_counter()
        total = self.started - start
        calls, secs = dict(self.screen.calls), dict(self.screen.secs)
        self.screen.calls.clear()
        self.screen.secs.clear()
        parts = [f"{n} {name} {secs[name]:.0f}s ({secs[name] / n:.2f}s each)" for name, n in sorted(calls.items())]
        rest = total - sum(secs.values())
        each = f", {total / pieces:.1f}s a piece" if pieces else ""
        self.log(f"--- timing ({what}): {total / 60:.1f} min for {pieces} pieces{each}; "
                 + "; ".join(parts + [f"other {rest:.0f}s"]))

    def release_missed(self, layout: Layout, report: BuildReport) -> None:
        """Pieces that never went down free up the tiles kept for them: otherwise the fill sees
        their spots as taken (a 4th mortar once found "no room" with gaps on the lawn). The
        fill tries each one's own spot first, unless the game refused it (something's there)."""
        missed = {(s.type, s.x, s.y): s for s in report.steps
                  if s.status in ("failed", "not_found") and s.note != "no labelled icon"}
        self.missed = [Building(t, x, y) for (t, x, y), s in missed.items() if s.note != REFUSED]
        self.refused_spots = {(x, y) for (t, x, y), s in missed.items() if s.note == REFUSED}
        self.planned[:] = False
        self.planned_walls[:] = False
        for b in layout.buildings:
            if (b.type, b.x, b.y) in missed:
                continue
            sz = get_type(b.type).size
            self.planned[b.x: b.x + sz, b.y: b.y + sz] = True
            if b.type == "wall":
                self.planned_walls[b.x, b.y] = True

    def check_this_wall(self, b: Building | None = None) -> bool:
        """Should the wall about to be dropped be checked (see ``wall_check_every``)? Walls on
        the village's edge always are: a drop there that's a tile off snaps inwards onto the
        next tile (the corner wall at (0, 43) landed on (1, 43), 2026-12-21)."""
        if self.checked < 5 or self.filling or self.wall_alert > 0 or self.force_check:
            return True
        if b is not None and on_edge(b):
            return True
        if not self.verify_walls:
            return False
        self.walls_unchecked += 1
        if self.walls_unchecked >= self.wall_check_every:
            self.walls_unchecked = 0
            return True
        return False

    def settle_wall(self, frame: np.ndarray, report: BuildReport, todo: list[Building]) -> None:
        """Did the last unchecked wall really go down? If its tray card is unchanged on ``frame``
        (the next screenshot), the game refused it: undo its "placed" and give it another go."""
        if self.pending_wall is None:
            return
        b, card, before, step = self.pending_wall
        self.pending_wall = None
        if card_changed(before, frame, card):
            return
        self.unmark(b.type, b.x, b.y)
        self.targets.pop((b.type, b.x, b.y), None)
        step.status, step.note = "failed", REFUSED
        self.wall_alert = WALL_ALERT
        self.failures[b.type] = self.failures.get(b.type, 0) + 1
        self.log(f"[recheck] {b.type} -> ({b.x}, {b.y}): failed {REFUSED}")
        key = (b.type, b.x, b.y)
        if key not in self.retried:  # one more go later, as for a checked refusal
            self.retried.add(key)
            todo.append(b)
            report.steps.remove(step)

    def place(self, b: Building, card: Card, before: np.ndarray, tray: Tray) -> StepResult:
        if b.type == "wall" and self.occupied[b.x, b.y] and (b.type, b.x, b.y) not in self.retried:
            # Something this run put down already sits there (usually a piece that landed off
            # target): the game would refuse the drop, so don't spend one on the first go. Take
            # the piece back off if it's in the wrong place. The retry later drops for real, in
            # case the reading was wrong.
            x = self.tile_px(b.x + 0.5, b.y + 0.5)[0]
            self.clear_blockers(b, before, tray, self.scenery_point(before, x))
            return StepResult(b.type, b.x, b.y, "failed", note=REFUSED)
        res = self._place(b, card, before, tray)
        if b.type == "wall" and res.note != UNCHECKED:  # a checked wall: did it go right?
            if res.status == "placed":
                self.wall_alert = max(0, self.wall_alert - 1)
            else:
                self.wall_alert = WALL_ALERT
        return res

    def drop_and_deselect(self, path, desel) -> None:
        """Drag a card along ``path`` and let go, then tap ``desel``: as one device command
        (one settle pause) where the device can, else one after the other."""
        try:
            drag_tap = self.screen.drag_tap
        except AttributeError:
            self.screen.drag_path(path, step=PACE["drop_step"])
            self.screen.tap(*desel)
            return
        drag_tap(path, PACE["drop_step"], desel)

    def _place(self, b: Building, card: Card, before: np.ndarray, tray: Tray) -> StepResult:
        is_wall = b.type == "wall"
        size = get_type(b.type).size
        centre = np.array(footprint_centre(b))
        target = self.tile_px(*centre)
        finger_tile = centre - self.drop(size)
        finger = self.tile_px(*finger_tile)
        h, w = before.shape[:2]
        if not (0 <= target[0] < w and 0 <= target[1] < tray.top - 5 and 0 <= finger[1] < tray.top - 5):
            return StepResult(b.type, b.x, b.y, "not_found", note="tile is off screen or behind the tray; zoom out further")
        verify = not is_wall or self.check_this_wall(b)
        c = np.array(card.centre)
        # Hold still on the target before letting go, or the building trails behind the finger.
        path = [c, c + (finger - c) * 0.3, c + (finger - c) * 0.7, finger, finger]
        # Deselect by tapping the scenery outside the village: a tile inside it can sit under
        # a neighbour's tall sprite, and the tap then selects that building instead.
        desel = self.scenery_point(before, target[0])
        if not verify:
            self.screen.drag_path(path, step=PACE["drop_step"])
            self.mark_patch(b.type, b.x, b.y)
            self.targets[(b.type, b.x, b.y)] = b
            res = StepResult(b.type, b.x, b.y, "placed", note=UNCHECKED)
            self.pending_wall = (b, card, before, res)
            return res

        self.drop_and_deselect(path, desel)
        after = self.close_popup(self.screen.screenshot(), avoid_x=target[0])
        # The tray says whether anything went down at all: if the card's count didn't drop, the
        # game refused the drop (the spot is taken), whatever else changed on screen. Never read
        # (or "correct") a position then: that would move some other piece.
        if not card_changed(before, after, card):
            self.save_debug(b, before, after, "failed")
            self.clear_blockers(b, after, tray, desel)
            return StepResult(b.type, b.x, b.y, "failed", note=REFUSED)
        if is_wall and self.wall_seen(before, after, (b.x, b.y), tray.top):
            # Seen on its own tile: it's there. Reading it from the grass round it called good
            # walls misplaced where that hardly shows (seven in a row on 2026-12-25).
            found = (b.x, b.y), True
        else:
            found = self.locate_scored(before, after, b, tray.top)
        if found is None:
            self.save_debug(b, before, after, "failed")
            return StepResult(b.type, b.x, b.y, "failed", note="nothing appeared")
        landed, confident = found
        if landed != (b.x, b.y) or not confident:
            self.save_debug(b, before, after)
        self.checked += 1
        self.mark_patch(b.type, *landed)
        self.targets[(b.type, *landed)] = b
        err = np.array(landed, float) - (b.x, b.y)
        on_edge = min(b.x, b.y) == 0 or max(b.x, b.y) == GRID_SIZE - size  # the game may nudge these
        if not on_edge and confident:
            self.learn_drop(size, np.array(landed, float) + size / 2 - finger_tile)
        if not err.any():
            return StepResult(b.type, b.x, b.y, "placed", landed)

        # Off target and sure of it: select it, press Remove (back into the tray) and drop it
        # again. More reliable than dragging it (short drags are ignored, a missed grab pans).
        if confident and self.max_corrections:
            removed = self.remove_piece(b.type, landed, after, tray, desel)
            if removed == (b.type, *landed):
                return StepResult(b.type, b.x, b.y, "removed", landed, note="was off target; trying again")
            if removed is not None:  # tapped a neighbour instead: it's queued again; leave this one
                return StepResult(b.type, b.x, b.y, "misplaced", landed, note="move it by hand")

        # It can't be taken back: leave it. It used to be dragged to its tile, but where Remove
        # finds nothing there's nothing to drag, and the drag pans the village instead (six times
        # in the 2026-12-25 build, by up to four tiles; it had put one piece right in 13 builds).
        note = "move it by hand" if confident else "probably; hard to tell in a crowded spot, check it"
        return StepResult(b.type, b.x, b.y, "misplaced", landed, note=note)

    # ---- walls in straight runs (the editor's wall arrows) ---------------
    def build_wall_runs(self, todo: list[Building], report: BuildReport) -> None:
        """Lay the walls in ``todo`` as straight runs (see wallruns.py), taking them out of
        ``todo``. Walls the runs don't put down go back at its front, to drop one by one."""
        walls = [b for b in todo if b.type == "wall"]
        if not walls:
            return
        legs, singles = plan_legs({(b.x, b.y) for b in walls})
        self.log(f"walls: {sum(len(g.tiles) for g in legs)} in {len(legs)} straight runs "
                 f"({sum(g.anchor is None for g in legs)} start with a drop), {len(singles)} to drop one by one")
        todo[:] = [b for b in todo if b.type != "wall"]
        # The lawn as it is now: runs are read against it, so walls a run laid that weren't
        # counted at the time (it went further than it seemed) still count next time.
        self.runs_ref, tray = self.read_tray()
        self.tray_top = tray.top
        # The wall cards lead the tray, and Remove All leaves the tray scrolled where it was:
        # look for them leftwards first (rightwards, a full build once scrolled to the far end
        # and all the way back, 48 slides, two minutes).
        self.tray_dir = -1
        self.runs_stopped = False
        self.runs_wanted = {(b.x, b.y) for b in walls}
        self.runs_lost: list[Tile] = []  # laid, then gone again (a take-back removed the wrong wall)
        left: list[Tile] = list(singles)
        self.arrow_drags = 0
        for i, leg in enumerate(legs, 1):
            if self.cancelled is not None and self.cancelled():
                raise BuildCancelled()
            if self.runs_stopped:
                left += leg.tiles
                continue
            left += self.lay_leg(leg, report, f"run {i}/{len(legs)}")
            if self.requeue:  # pieces a removal took back off: place them again
                todo += [p for p in self.requeue if p not in todo]
                self.requeue.clear()
        # A run that went further than its own walls may have laid some of these already.
        left = [t for t in dict.fromkeys(left + self.runs_lost) if not self.walls[t]]
        laid = sum(1 for s in report.steps if s.type == "wall" and s.status == "placed")
        self.log(f"walls: {laid} down after {self.arrow_drags} arrow drags; {len(left)} left to drop one by one")
        todo[:0] = [Building("wall", x, y) for x, y in left]

    def lay_leg(self, leg: Leg, report: BuildReport, tag: str, blocked: bool = False) -> list[Tile]:
        """Lay one run of walls: drop its first wall if it has no wall to start from, then drag
        on with the arrow. Returns the walls it didn't put down. ``blocked``: this line already
        stopped once at a wall whose arrow didn't show (it isn't restarted, or struck, again)."""
        tiles = list(leg.tiles)
        anchor = leg.anchor
        while tiles and self.walls[tiles[0]]:  # laid already, by a run that went further: go on from it
            anchor = tiles.pop(0)
        if not tiles:
            return []
        if anchor is not None and not self.walls[anchor]:  # the wall to start from isn't down
            if len(tiles) < MIN_START:
                return tiles
            anchor = None
        if anchor is None:
            # The run starts from this drop. One that lands a tile off is taken back (Remove) and
            # dropped again: giving up there sent whole lines to the one by one drops (61 of 282
            # walls on 2026-12-23, six runs whose first wall landed a tile off).
            for _ in range(START_TRIES):
                found = self.find_card({"wall"})
                if found is None:
                    return tiles
                card, frame, tray = found
                if self.low_walls:
                    # The wall cards sit side by side in the tray: take the one on screen with the
                    # fewest strikes (searching the whole tray for one took minutes on a full build).
                    card = min((c for c in tray.cards if c.label == "wall"),
                               key=lambda c: self.wall_strikes(card_picture(c, frame)))
                    if self.wall_strikes(card_picture(card, frame)) >= 2:
                        self.log(f"  [{tag}] no wall card has enough walls left for a run; "
                                 "the rest go down one by one")
                        self.runs_stopped = True
                        return tiles
                self.run_card = card_picture(card, frame)
                self.tray_top = tray.top
                b = Building("wall", *tiles[0])
                self.force_check = True  # the run starts from it: it must be where it's meant to be
                try:
                    res = self.place(b, card, frame, tray)
                finally:
                    self.force_check = False
                where = f" (landed {res.landed})" if res.status in ("misplaced", "corrected", "removed") else ""
                self.log(f"[{tag}] wall -> ({b.x}, {b.y}): {res.status}{where} {res.note}".rstrip())
                if res.status != "removed":
                    break
            if res.status not in ("placed", "corrected", "misplaced"):  # failed, off screen, still off:
                return tiles  # it's dropped again later, one by one
            report.steps.append(res)
            if res.status == "misplaced":
                # It isn't where the run starts. Unless it went down on the run's own line (a run
                # from a wall that may not be there would strike its card as nearly out), start
                # the rest of the run afresh with a drop one tile on.
                rest = tiles[1:]
                if res.landed in rest or len(rest) < MIN_START or self.runs_stopped:
                    return rest
                return self.lay_leg(Leg(None, leg.direction, rest), report, tag, blocked)
            anchor = tiles.pop(0)
        left = self.extend_run(anchor, leg.direction, tiles, report, tag, strike=not blocked)
        if self.run_blocked and len(left) >= MIN_START and not self.runs_stopped and not blocked:
            # It couldn't go on from a wall (no big arrows: the tray is nearly out of its level).
            # Start the rest afresh with a drop, from another card: once. Stopped again, it's the
            # line, not the card: the rest go one by one (the 2026-12-23 build restarted one edge
            # line four times, striking a card each time, until no card was left for any run).
            return self.lay_leg(Leg(None, leg.direction, left), report, tag, blocked=True)
        return left

    def extend_run(self, anchor: Tile, direction: str, tiles: list[Tile], report: BuildReport,
                   tag: str, strike: bool = True) -> list[Tile]:
        """Drag ``anchor``'s arrow to lay ``tiles`` (the next walls along ``direction``), then
        read how far the run went: short, drag again from its end; too far, take the extra
        walls back off. Returns the walls still not down. ``strike``: a wall whose arrow won't
        show marks its card as nearly out (see ``strike_wall``)."""
        dx, dy = AXES[direction]
        tray_top = self.tray_top
        clean = self.screen.last if self.screen.last is not None else self.screen.screenshot()
        misses = unseen = 0
        push = 0.0  # tiles further than the aim, after drags that laid nothing
        self.run_blocked = False
        while tiles and misses < 3:
            while tiles and self.walls[tiles[0]]:  # laid already, by a run that went further
                anchor = tiles.pop(0)
            if not tiles:
                break
            if self.free_run(anchor, direction) < 2:
                # The editor shows no arrow towards a gap of one tile (a full trial build,
                # 2026-12-21): that wall goes down by itself, one by one.
                self.log(f"  [{tag}] only one tile free {direction} of {anchor}; it goes down one by one")
                break
            n = len(tiles)
            aim = self.arrow.finger(direction, n) + push
            status, desel = self.arrow_drag(anchor, direction, aim, clean, tray_top)
            if status == "off":
                self.log(f"  [{tag}] the run from {anchor} goes off screen; its walls go down one by one")
                break
            if status == "unselected":
                self.log(f"  [{tag}] tapping the wall at {anchor} didn't show its {direction} arrow")
                clean, misses, unseen = self.screen.screenshot(), misses + 1, unseen + 1
                if unseen >= 2:  # looked four times over two taps: its level is nearly out in the tray
                    self.run_blocked = True
                    if on_edge(Building("wall", *anchor)):
                        # Not the stock: walls on the edge in the 2026-12-23 build missed their
                        # arrow while the tray held over 100 walls of two levels. Strikes from them
                        # stopped every run for the rest of the build.
                        self.log(f"  [{tag}] it's on the village's edge, so its wall card isn't marked "
                                 "as nearly out")
                    elif not strike:
                        self.log(f"  [{tag}] this line stopped once already; its wall card isn't marked again")
                    elif self.run_card is not None:
                        self.strike_wall(self.run_card)
                        self.log(f"  [{tag}] that wall's level must be nearly out in the tray; "
                                 "new runs start from another wall card")
                    break
                continue
            self.arrow_drags += 1
            after = self.close_popup(self.screen.screenshot(), avoid_x=desel[0])
            shift = camera_shift(clean, after, self.grid, tray_top)
            if shift is None or np.hypot(*shift) > 3:
                # Everything read since is in doubt: leave the rest of the walls to the one by
                # one drops, which follow the camera.
                self.log(f"  [{tag}] the view moved during an arrow drag; no more runs")
                self.track_camera(after, tray_top)
                self.runs_stopped = True
                break
            got = self.count_run(self.runs_ref, after, anchor, direction, tray_top)
            if got == 0:
                # Seen on -y turns of one wall: the out-and-back drag came back too far and took
                # the wall it laid back up. Aim a tile further next time.
                self.log(f"  [{tag}] dragging the arrow from {anchor} laid nothing")
                clean, misses, push = after, misses + 1, push + 1.0
                continue
            push = 0.0
            self.arrow.learn(direction, aim, got)
            extra = [(anchor[0] + k * dx, anchor[1] + k * dy) for k in range(n + 1, got + 1)]
            # Past the run's own walls onto walls the layout wants anyway: keep them (taking one
            # back off can take its neighbour instead: a trial build lost a wall that way).
            keep = 0
            while keep < len(extra) and (extra[keep] in self.runs_wanted or self.walls[extra[keep]]):
                keep += 1
            laid = [t for t in tiles[:got] + extra[:keep] if not self.walls[t]]  # not the ones already down
            for t in laid:
                self.mark_patch("wall", *t)
                self.targets[("wall", *t)] = Building("wall", *t)
                report.steps.append(StepResult("wall", t[0], t[1], "placed", t, note="(arrow drag)"))
                self.log(f"[{tag}] wall -> ({t[0]}, {t[1]}): placed (arrow drag)")
            anchor = tiles[min(got, n) - 1]
            if back := [t for t in extra[keep:] if not self.walls[t]]:
                after = self.take_back_extra(back, laid, report, desel)
            tiles = tiles[got:]
            clean = after
        return tiles

    def arrow_drag(self, anchor: Tile, direction: str, aim: float, frame: np.ndarray,
                   tray_top: int) -> tuple[str, tuple[float, float] | None]:
        """Tap ``anchor``, check its big ``direction`` arrow showed, drag the arrow until the
        finger is ``aim`` tiles from the wall's centre, let go and deselect. ``frame``: the lawn
        just before, nothing selected. ("dragged" | "unselected" | "off", the deselect point);
        off: the drag would leave the lawn on screen. Hence the check: a drag that misses the
        arrow pans the camera, and one on a small arrow moves the wall."""
        v = np.array(AXES[direction], float)
        c0 = np.array(anchor, float) + 0.5
        centre = self.tile_px(*c0)
        s = self.tile_px(*(c0 + ARROW_GRAB * v))
        e = self.tile_px(*(c0 + aim * v))
        h, w = frame.shape[:2]

        def inside(p) -> bool:
            return 0 <= p[0] < w and 0 <= p[1] < tray_top - 5

        if not (inside(centre) and inside(s) and inside(e)):
            return "off", None
        if is_short(aim):  # a short drag doesn't count: go further out, then come back
            for further in (4.0, 3.0, 2.0):
                far = self.tile_px(*(c0 + (max(aim, ARROW_GRAB) + further) * v))
                if inside(far):
                    break
            else:
                return "off", None
            path = [s, (s + far) / 2, far, (far + e) / 2, e, e]
        else:  # in steps of up to ARROW_STEP tiles, then hold still
            m = max(2, int(np.ceil((aim - ARROW_GRAB) / ARROW_STEP)))
            path = [s] + [s + (e - s) * k / m for k in range(1, m + 1)] + [e]
        desel = self.scenery_point(frame, centre[0])
        time.sleep(self.screen.rest_left(REST_TAP))
        self.screen.tap(*centre)
        if self.select_pause:
            time.sleep(self.select_pause)
        def spots(d: str) -> list[np.ndarray]:
            u = np.array(AXES[d], float)
            return [self.tile_px(*(c0 + k * u)) for k in ARROW_CHECKS]

        looks = [self.screen.screenshot()]
        if not self.arrow_shown(frame, looks[0], spots(direction)):
            time.sleep(ARROW_PULSE)  # caught it pulled in, maybe: look again half a pulse later
            looks.append(self.screen.screenshot())
            if not self.arrow_shown(frame, looks[1], spots(direction)):
                # The big arrows come all together (they hang on the tray's stock), but walls in
                # front can hide one pointing down the screen (+x, +y) from this check: a full
                # trial build blamed the tray three times over for it. Another free way's arrow
                # showing says this one is there too.
                others = [d for d in AXES if d != direction and self.free_run(anchor, d) >= 2]
                if not any(self.arrow_shown(frame, f, spots(d)) for d in others for f in looks):
                    self.screen.tap(*desel)
                    return "unselected", desel
        self.drop_and_deselect(path, desel)
        return "dragged", desel

    def arrow_shown(self, before: np.ndarray, after: np.ndarray, spots: list[np.ndarray]) -> bool:
        """Is a big arrow drawn over ``spots`` on ``after`` (they changed since ``before``)?"""
        r = 0.25 * self.grid.tile_width_px
        h, w = after.shape[:2]
        pts = np.array([(p[0] + a * r, p[1] + b * r) for p in spots for a in (-1, 0, 1) for b in (-1, 0, 1)]).astype(int)
        pts[:, 0] = pts[:, 0].clip(0, w - 1)
        pts[:, 1] = pts[:, 1].clip(0, h - 1)
        a = before[pts[:, 1], pts[:, 0]].astype(np.int16)
        b = after[pts[:, 1], pts[:, 0]].astype(np.int16)
        return float(np.abs(a - b).max(axis=1).mean()) > ARROW_SEEN

    def wall_strikes(self, pic: np.ndarray) -> int:
        return next((k for p, k in self.low_walls if same_picture(pic, p)), 0)

    def strike_wall(self, pic: np.ndarray) -> None:
        for entry in self.low_walls:
            if same_picture(pic, entry[0]):
                entry[1] += 1
                return
        self.low_walls.append([pic, 1])

    def free_run(self, t: Tile, direction: str, most: int = 2) -> int:
        """Free tiles in a row from ``t`` along ``direction`` (counting up to ``most``)."""
        dx, dy = AXES[direction]
        k = 0
        while k < most and on_grid(p := (t[0] + (k + 1) * dx, t[1] + (k + 1) * dy)) and not self.occupied[p]:
            k += 1
        return k

    def count_run(self, before: np.ndarray, after: np.ndarray, anchor: Tile, direction: str,
                  tray_top: int) -> int:
        """How far a run from ``anchor`` along ``direction`` reached on ``after``, in tiles: to
        the last new wall (one that wasn't on ``before`` and isn't a wall already counted) in an
        unbroken row. The row goes on through walls already down: the game lays a line past one
        (a trial build's run went on past a wall it met, 2026-12-21). 0: no new wall."""
        dx, dy = AXES[direction]
        k = reach = 0
        t = (anchor[0] + dx, anchor[1] + dy)
        while on_grid(t):
            if self.walls[t]:
                pass
            elif self.wall_seen(before, after, t, tray_top) or self.wall_goes_on(before, after, t, (dx, dy), tray_top):
                reach = k + 1
            else:
                break
            k += 1
            t = (t[0] + dx, t[1] + dy)
        return reach

    def wall_goes_on(self, before: np.ndarray, after: np.ndarray, t: Tile, step: Tile, tray_top: int) -> bool:
        """Is ``t`` a faint wall in a line that's clearly seen again within ``WALL_GAP`` tiles?"""
        for _ in range(WALL_GAP):
            if self.wall_change(before, after, t, tray_top) <= WALL_FAINT:
                return False
            t = (t[0] + step[0], t[1] + step[1])
            if not on_grid(t) or self.walls[t]:
                return False
            if self.wall_seen(before, after, t, tray_top):
                return True
        return False

    def wall_seen(self, before: np.ndarray, after: np.ndarray, t: Tile, tray_top: int) -> bool:
        """Has a wall gone down on tile ``t`` (the back half of its footprint changed as much as
        a wall changes it)?"""
        return self.wall_change(before, after, t, tray_top) > WALL_SEEN

    def wall_change(self, before: np.ndarray, after: np.ndarray, t: Tile, tray_top: int) -> float:
        """How much the back half of ``t`` changed (0 off screen)."""
        u = WALL_SAMPLES
        pts = self.grid.to_px([(t[0] + a, t[1] + b) for a in u for b in u]).astype(int)
        h, w = after.shape[:2]
        if not ((pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < tray_top)).all():
            return 0.0
        a = before[pts[:, 1], pts[:, 0]].astype(np.int16)
        b = after[pts[:, 1], pts[:, 0]].astype(np.int16)
        return float(np.abs(a - b).max(axis=1).mean())

    def take_back_extra(self, extra: list[Tile], laid: list[Tile], report: BuildReport,
                        desel: tuple[float, float]) -> np.ndarray:
        """A run went past its last wall: put the walls it laid beyond (``extra``) back in the
        tray. The walls it did lay (``laid``) are looked for again afterwards: Remove can take a
        neighbour instead, and any gone are forgotten, to drop later. The screen after."""
        for t in reversed(extra):  # from the far end: each is then the end of the run
            self.mark_patch("wall", *t)
            frame, tray = self.still()
            removed = self.remove_piece("wall", t, frame, tray, desel)
            if removed is None:
                self.log(f"  a run laid an extra wall at {t}: take it off by hand")
            else:
                self.log(f"  a run laid an extra wall at {t}; took it back off")
        after, _ = self.still()
        for t in laid:
            if self.walls[t] and not self.wall_seen(self.runs_ref, after, t, self.tray_top):
                # In the form read_build_log takes back, so a resume lays it again.
                self.log(f"[recheck] wall -> ({t[0]}, {t[1]}): failed (went with an extra wall taken off; it'll go down again)")
                self.unmark("wall", *t)
                self.targets.pop(("wall", *t), None)
                report.steps = [s for s in report.steps if not (s.type == "wall" and (s.x, s.y) == t)]
                self.runs_lost.append(t)
        for t in extra:
            if self.wall_seen(self.runs_ref, after, t, self.tray_top):
                self.log(f"  the extra wall at {t} is still there: take it off by hand")
        return after

    # ---- taking pieces back off the layout -----------------------------
    def remove_piece(self, key: str, landed: tuple[int, int], before: np.ndarray, tray: Tray,
                     desel: tuple[float, float]) -> tuple[str, int, int] | None:
        """Tap the piece read at ``landed``, press Remove (it goes back into the tray) and work
        out what actually went: a tap can select a taller neighbour instead. Whatever went is
        forgotten and (unless it's ``key`` at ``landed``, which the caller handles) queued to be
        placed again at its own target. The removed piece, or None if no Remove button showed."""
        from .share import _find

        size = get_type(key).size
        # Tap the back of the footprint (the top of its diamond on screen), not the middle: a
        # taller piece in front draws its sprite up over the middle, and the tap would select it.
        lc = self.tile_px(landed[0] + size * REMOVE_TAP, landed[1] + size * REMOVE_TAP)
        time.sleep(self.screen.rest_left(REST_TAP))
        self.screen.tap(*lc)
        button = None
        for _ in range(4):
            time.sleep(PACE["remove_look"])
            if (button := _find(self.screen.screenshot(), "remove_button.png", threshold=0.8)) is not None:
                break
        if button is None:
            self.screen.tap(*desel)
            return None
        self.screen.tap(*button)
        time.sleep(PACE["remove"])
        self.screen.tap(*desel)
        after = self.close_popup(self.screen.screenshot(), avoid_x=lc[0])
        try:  # a card coming back into the tray can make the others slide along: wait for them
            after, _ = still_frame(self.screen, prev=after)
        except TrayNotFound:
            pass
        gone = self.changed_tiles(before, after, tray.top)

        def emptied(p):
            s = get_type(p[0]).size
            return float(gone[p[1]: p[1] + s, p[2]: p[2] + s].mean())

        mine = (key, *landed)
        # The tray says which type went back (its card's count went up). The lawn can't always:
        # a wall behind a tall tower changes nothing on screen when it goes, while the tower's
        # tiles do change, and an Inferno Tower was once "removed" three times that way while
        # it stood where it belonged (2026-12-07).
        returned = self.returned_types(before, after)
        pool = self.pieces if returned is None else [p for p in self.pieces if p[0] in returned]
        candidates = [p for p in pool if emptied(p) > 0.5]
        if returned is not None and key in returned and mine in self.pieces:
            removed = mine
        elif candidates:
            removed = max(candidates, key=lambda p: (p == mine, emptied(p)))
        elif returned is not None and pool:  # hidden when it went: the one of that type nearest the tap
            def dist(p):
                s = get_type(p[0]).size
                return float(np.hypot(p[1] + s / 2 - (landed[0] + size / 2), p[2] + s / 2 - (landed[1] + size / 2)))
            near = min(pool, key=dist)
            if dist(near) > size / 2 + 2.5:
                self.log("  pressed Remove but can't tell what went back to the tray")
                return None
            removed = near
        else:
            self.log("  pressed Remove but can't tell what went back to the tray")
            return None
        self.unmark(*removed)
        target = self.targets.pop(removed, None)
        if removed != (key, *landed):
            self.log(f"  removed a {removed[0]} at ({removed[1]}, {removed[2]}) instead; it'll go back in place")
            if target is not None:
                self.requeue.append(target)
        return removed

    def returned_types(self, before: np.ndarray, after: np.ndarray) -> set[str] | None:
        """Types a piece went back into the tray as, between two still screenshots: the cards
        whose count changed, or a card that turned up. None when the tray can't say (not found,
        nothing visible changed, or it changed too much to read: it scrolled)."""
        from collections import Counter

        try:
            tb = self.library.label_tray(before, find_tray(before))
            ta = self.library.label_tray(after, find_tray(after))
        except TrayNotFound:
            return None
        lb = [c.label for c in tb.cards]
        la = [c.label for c in ta.cards]
        same_cards = lb == la and all(abs(a.x0 - b.x0) <= 4 for a, b in zip(ta.cards, tb.cards))
        if same_cards:
            changed = [c.label for c in ta.cards if card_changed(before, after, c)]
        else:  # a card came back (the others slid along)
            changed = list((Counter(la) - Counter(lb)).elements())
        changed = [t for t in changed if t and t != IGNORE]
        if not changed or len(changed) > 1:
            return None
        return set(changed)

    def clear_blockers(self, b: Building, frame: np.ndarray, tray: Tray, desel) -> None:
        """A drop at ``b`` was refused. If a piece this run put down in the wrong place is in the
        way, take it back off (both then go where they belong). Pieces sitting where the
        layout wants them are left alone: then the layout itself overlaps (a misread scan)."""
        if not self.max_corrections:
            return
        size = get_type(b.type).size
        for p in list(self.pieces):
            ps = get_type(p[0]).size
            overlaps = p[1] < b.x + size and b.x < p[1] + ps and p[2] < b.y + size and b.y < p[2] + ps
            target = self.targets.get(p)
            if not overlaps or target is None or (target.x, target.y) == (p[1], p[2]):
                continue
            self.log(f"  a {p[0]} that landed off target at ({p[1]}, {p[2]}) is in the way; removing it")
            removed = self.remove_piece(p[0], (p[1], p[2]), frame, tray, desel)
            if removed == p:
                self.requeue.append(target)
            return

    # ---- filling: everything left in the tray -----------------------------
    def inside_walls(self) -> np.ndarray:
        """44x44 bool: tiles the walls enclose (not reachable from the village's edge)."""
        open_ = ~(self.walls | self.planned_walls)
        reach = np.zeros_like(open_)
        stack = [(x, y) for x in range(GRID_SIZE) for y in (0, GRID_SIZE - 1)] + \
                [(x, y) for y in range(GRID_SIZE) for x in (0, GRID_SIZE - 1)]
        while stack:
            x, y = stack.pop()
            if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE) or reach[x, y] or not open_[x, y]:
                continue
            reach[x, y] = True
            stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return ~reach & open_

    def free_spot(self, size: int, placed: list[tuple[int, int]], bad: set[tuple[int, int]],
                  spread: bool = True) -> tuple[int, int] | None:
        """Top-left of a free size x size spot, away from the village's edge (readings there are
        unreliable), inside the walls if there's room. With ``spread`` (traps) as far as possible
        from earlier fills; otherwise packed against what's already down, so the free space
        left stays in big pieces for whatever comes next."""
        spot = self._free_spot(size, placed, bad, spread, avoid=self.bad_tiles)
        # Tiles under refused drops are only avoided while there's room elsewhere.
        return spot if spot is not None or not self.bad_tiles.any() else self._free_spot(size, placed, bad, spread)

    def _free_spot(self, size: int, placed: list[tuple[int, int]], bad: set[tuple[int, int]],
                   spread: bool, avoid: np.ndarray | None = None) -> tuple[int, int] | None:
        inside = self.inside_walls()
        taken_all = self.occupied | self.planned
        blocked = taken_all | avoid if avoid is not None else taken_all
        best, best_key = None, None
        for x in range(1, GRID_SIZE - size):
            for y in range(1, GRID_SIZE - size):
                taken = blocked[x: x + size, y: y + size]
                if (x, y) in bad or taken.any():
                    continue
                enclosed = bool(inside[x: x + size, y: y + size].all())
                if spread:
                    far = min((abs(x - px) + abs(y - py) for px, py in placed), default=0)
                    key = (enclosed, min(far, 12), -abs(x + size / 2 - 22) - abs(y + size / 2 - 22))
                else:
                    ring = taken_all[max(0, x - 1): x + size + 1, max(0, y - 1): y + size + 1]
                    key = (enclosed, int(ring.sum()), -abs(x + size / 2 - 22) - abs(y + size / 2 - 22))
                if best_key is None or key > best_key:
                    best, best_key = (x, y), key
        return best

    def _slow(self):
        """The old, slower pauses (basebot/pace.py) while filling free space."""
        from .pace import slow
        return slow(getattr(self.screen, "_screen", self.screen), self)

    def fill(self) -> list[StepResult]:
        with self._slow():
            return self._fill()

    def _fill(self) -> list[StepResult]:
        """Put everything still in the tray (traps, buildings the layout left out or missed)
        down in free space, so the editor will let the layout be saved. Decorations
        (labelled ``_ignore``) and cards with no label are left."""
        self.filling = True  # pieces in free space are always checked
        self.started = time.perf_counter()
        for line in trial_lines():
            self.log(line)
        out: list[StepResult] = []
        placed: list[tuple[int, int]] = []
        bad: set[tuple[int, int]] = set(getattr(self, "refused_spots", set()))
        missed = list(getattr(self, "missed", []))  # layout pieces that didn't go down: their own spot first
        gave_up: set[str] = set()
        fillable = {k for k in self.library.labels if k != IGNORE}
        # One sweep of the whole tray says what's left, so sizes with nothing left don't cost a
        # sweep each to find out.
        self.tray_labels = set()
        self.unknown_icons = []
        try:
            self.find_card(set())
        finally:
            unknown, self.unknown_icons = self.unknown_icons, None
        gave_up |= fillable - self.tray_labels
        self.note_unrecognised(unknown)
        sizes = sorted({get_type(k).size for k in fillable}, reverse=True)
        # Cards that left the tray when their last piece went down. Most are used up, but a card
        # misread once would leave a piece in the tray (and the layout unsaveable), so they're
        # all looked for in one sweep at the end. Finding out by sweeping the whole tray for
        # each size as it ran out cost 40-100 s a time (2026-12-06/07 fills).
        gone: set[str] = set()
        last: str | None = None  # the type just put down from a card on the tray as it is now
        for _ in range(500):
            # Biggest pieces first: small ones fit in the gaps big ones can't use.
            t0 = time.perf_counter()
            found = None
            start = None
            if last is not None:
                start = self.read_tray()
                if last not in {c.label for c in start[1].cards}:
                    gone.add(last)
                last = None
            for sz in sizes:
                want = {k for k in fillable - gave_up - gone if get_type(k).size == sz}
                if not want:
                    continue
                found = self.find_card(want, start)
                start = None  # find_card may have scrolled
                if found is not None:
                    break
                gave_up |= want  # a whole sweep of the tray found none of these: they're used up
            if found is None and gone and not self.final_sweep:
                gave_up |= gone  # left to the save: it puts down whatever is still in the tray
                gone.clear()
            if found is None and gone:
                found = self.find_card(gone, start)  # the one sweep that checks they're all used up
                if found is None:
                    gave_up |= gone
                else:
                    gone.discard(found[0].label)
            if found is None:
                break
            card, before, tray = found
            key = card.label
            size = get_type(key).size
            missed += self.requeue
            self.requeue.clear()
            own = next((m for m in missed if m.type == key and (m.x, m.y) not in bad
                        and not self.occupied[m.x: m.x + size, m.y: m.y + size].any()), None)
            if own is not None:
                missed.remove(own)
                spot = (own.x, own.y)
            else:
                spot = self.free_spot(size, placed, bad, spread=get_type(key).category == "trap")
            if spot is None:
                self.log(f"  no free space left for {key}")
                out.append(StepResult(key, -1, -1, "not_found", note="no free space"))
                gave_up.add(key)
                continue
            b = Building(key, *spot)
            if get_type(key).category == "trap":
                res = self.place_trap(b, card, before, tray)
            else:
                res = self.place(b, card, before, tray)
            out.append(res)
            self.log(f"[fill {len(out)}] {key} -> {spot}: {res.status} {res.note}".rstrip()
                     + f" [{time.perf_counter() - t0:.1f}s]")
            if res.status == "failed":
                bad.add(spot)
                if res.note in (REFUSED, TRAY_UNCHANGED):  # something unseen is under it: try elsewhere
                    self.bad_tiles[spot[0]: spot[0] + size, spot[1]: spot[1] + size] = True
                self.failures[key] = self.failures.get(key, 0) + 1
                if self.failures[key] >= 4:
                    self.log(f"  giving up on {key}")
                    gave_up.add(key)
            else:
                self.failures[key] = 0
                placed.append(spot)
                last = key
        self.wait_for_debug()
        self.log_timing("fill", len(out))
        return out

    def note_unrecognised(self, icons: list[np.ndarray]) -> None:
        """Cards in the tray that no labelled icon matches stay there: the builder can't tell
        what they are. Usually a picture that changed (an upgrade, a seasonal look: Skeleton
        Traps went unplaced that way on 2026-12-09). Count them, save the new pictures for
        labelling, and say so, rather than leave them unmentioned."""
        from .tray import same_card, signature

        distinct: list[tuple[np.ndarray, tuple]] = []
        for icon in icons:  # the same card seen at two scroll positions counts once
            sig = signature(icon)
            if not same_card(sig, [s for _, s in distinct]):
                distinct.append((icon, sig))
        self.unrecognised_count = len(distinct)
        self.unknown_pictures = [icon for icon, _ in distinct]
        if not distinct:
            return
        where = ""
        try:
            store = UnlabelledIcons(self.library)
            self.unrecognised = [p for icon, _ in distinct if (p := store.add(icon)) is not None]
            if self.unrecognised:
                where = f"; new pictures saved to {store.dir}"
        except OSError as e:  # saving them is a help, not a reason to stop the build
            self.log(f"  couldn't save the unrecognised tray cards: {e}")
        self.log(f"  {len(distinct)} tray card(s) not recognised: they'll stay in the tray. Label them "
                 f"(`autobuild calibrate`) so they get placed{where}")

    def place_trap(self, b: Building, card: Card, before: np.ndarray, tray: Tray) -> StepResult:
        """Drop a trap and check it went down. Traps are small and don't redraw much of the lawn,
        so success is read from the tray instead: the card's count drops (or the card goes)."""
        note = self.drop_by_tray(get_type(b.type).size, (b.x, b.y), card, before, tray, b)
        if note:
            return StepResult(b.type, b.x, b.y, "failed", note=note)
        self.mark_patch(b.type, b.x, b.y)
        return StepResult(b.type, b.x, b.y, "placed")

    def drop_by_tray(self, size: int, spot: tuple[int, int], card: Card, before: np.ndarray, tray: Tray,
                     b: Building | None = None) -> str | None:
        """Drag ``card`` so a size x size piece lands with its top-left on ``spot``, and read
        from the tray whether it went down. None if it did, else why not."""
        centre = np.array((spot[0] + size / 2, spot[1] + size / 2))
        target = self.tile_px(*centre)
        finger = self.tile_px(*(centre - self.drop(size)))
        if not (0 <= finger[1] < tray.top - 5):
            return "spot is behind the tray"
        c = np.array(card.centre)
        self.drop_and_deselect([c, c + (finger - c) * 0.3, c + (finger - c) * 0.7, finger, finger],
                               self.scenery_point(before, target[0]))
        after = self.close_popup(self.screen.screenshot(), avoid_x=target[0])
        if not card_changed(before, after, card):
            self.save_debug(b or Building("leftover", *spot), before, after, "failed")
            return TRAY_UNCHANGED
        return None

    def tray_left_end(self) -> tuple[np.ndarray, Tray]:
        """Slide the tray all the way left; its labelled still frame there."""
        frame, tray = self.read_tray()
        for _ in range(40):
            scroll_tray(self.screen, frame, tray, -1)
            after, after_tray = self.still()
            moved = tray_changed(frame, after, tray)
            frame, tray = self.label(after, after_tray)
            if not moved:
                break
        self.tray_dir = 1
        return frame, tray

    def place_leftmost(self, most: int = 15) -> list[str]:
        with self._slow():
            return self._place_leftmost(most)

    def _place_leftmost(self, most: int = 15) -> list[str]:
        """Put the leftmost card in the tray down in free space, every piece of it (up to
        ``most``), whatever it is: the game won't save a layout with anything left in the tray,
        and what's left after the fill is usually a card no labelled picture matches. Decorations
        (labelled ``_ignore``) go last: they don't stop a save. A card with no label could be any
        size, so it goes where a 4x4 piece would fit, then smaller spots if that's refused.
        Returns the names of the pieces put down (none: the tray is empty, or nothing would go)."""
        try:
            frame, tray = self.tray_left_end()
        except TrayNotFound:
            return []  # nothing left in the tray

        def leftmost(tray: Tray) -> Card | None:
            cards = sorted(tray.cards, key=lambda c: c.x0)
            return next((c for c in cards if c.label != IGNORE), cards[0] if cards else None)

        card = leftmost(tray)
        if card is None:
            return []
        pic = card_picture(card, frame)
        key = card.label if card.label in CATALOGUE else None
        name = get_type(key).name if key else "unrecognised card"
        sizes = (get_type(key).size,) if key else (4, 3, 2, 1)
        out: list[str] = []
        placed: list[tuple[int, int]] = []
        bad: set[tuple[int, int]] = set()
        while len(out) < most:
            done = False
            for size in sizes:
                for _ in range(2):  # a refused spot gets one more try elsewhere
                    spot = self.free_spot(size, placed, bad, spread=False)
                    if spot is None:
                        break
                    note = self.drop_by_tray(size, spot, card, frame, tray)
                    self.log(f"[leftover {len(out) + 1}] {key or 'unrecognised'} -> {spot} (as {size}x{size}): "
                             + ("placed" if note is None else f"failed {note}"))
                    if note is None:
                        x, y = spot
                        self.occupied[x: x + size, y: y + size] = True
                        self.patched[max(0, x - PATCH_RING): x + size + PATCH_RING,
                                     max(0, y - PATCH_RING): y + size + PATCH_RING] = True
                        placed.append(spot)
                        done = True
                        break
                    bad.add(spot)
                    self.bad_tiles[spot[0]: spot[0] + size, spot[1]: spot[1] + size] = True
                if done:
                    break
            if not done:
                self.log(f"  couldn't put the {name} down anywhere")
                break
            out.append(name)
            try:
                frame, tray = self.read_tray()
            except TrayNotFound:
                break  # that was the last piece in the tray
            card = leftmost(tray)
            if card is None or not same_picture(card_picture(card, frame), pic):
                break  # its last piece went down
        return out


def card_changed(before: np.ndarray, after: np.ndarray, card: Card) -> bool:
    """Did a tray card change: its "xN" count went down, or it left the tray (the cards after it
    slide along)? The count is small, so this counts changed pixels rather than averaging."""
    a = before[card.y0: card.y1, card.x0: card.x1]
    b = after[card.y0: card.y1, card.x0: card.x1]
    if a.shape != b.shape:
        return True
    moved = cv2.absdiff(a, b).max(axis=2) > 40
    return float(moved.mean()) > 0.004


def read_build_log(text: str) -> list[tuple[str, int, int, tuple[int, int]]]:
    """Placed and misplaced buildings from a build's printed log, for resuming it."""
    import re

    out = []
    pat = re.compile(r"\] (\w+) -> \((\d+), (\d+)\): (placed|corrected|misplaced)(?: \(landed \((\d+), (\d+)\)\))?")
    # an unchecked wall logged as placed, then found not to have gone down
    undone = re.compile(r"^\[recheck\] (\w+) -> \((\d+), (\d+)\): failed")
    for line in text.splitlines():
        if u := undone.search(line):
            t, x, y = u.group(1), int(u.group(2)), int(u.group(3))
            out = [d for d in out if (d[0], d[1], d[2]) != (t, x, y)]
            continue
        m = pat.search(line)
        if not m:
            continue
        t, x, y, status, lx, ly = m.groups()
        landed = (int(lx), int(ly)) if lx else (int(x), int(y))
        out.append((t, int(x), int(y), landed))
    return out


def draw_plan(frame: np.ndarray, grid: VillageGrid, layout: Layout, tray: Tray | None = None) -> np.ndarray:
    """Screenshot with the target footprints (and recognised tray cards) drawn on it."""
    out = grid.draw(frame, every=4)
    for b in layout.buildings:
        s = get_type(b.type).size
        pts = grid.to_px([(b.x, b.y), (b.x + s, b.y), (b.x + s, b.y + s), (b.x, b.y + s)]).astype(np.int32)
        cv2.polylines(out, [pts], True, (255, 255, 0) if b.type == "wall" else (0, 165, 255), 2, cv2.LINE_AA)
    if tray:
        for c in tray.cards:
            colour = (0, 200, 0) if c.label else (0, 0, 255)
            cv2.rectangle(out, (c.x0, c.y0), (c.x1, c.y1), colour, 3)
            cv2.putText(out, f"{c.label or '?'} {c.score:.2f}", (c.x0 + 4, c.y0 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Calibration: collect tray icons for labelling
# ---------------------------------------------------------------------------


def on_edge(b: Building) -> bool:
    """Does the piece touch the village's edge?"""
    size = get_type(b.type).size
    return b.x <= 0 or b.y <= 0 or b.x + size >= GRID_SIZE or b.y + size >= GRID_SIZE


def without_a_card(steps: list[StepResult], filled: list[StepResult], known: set[str]) -> set[str]:
    """Types the layout needed whose card the build never found. Not one whose card it did name
    (``known``): that piece was lost some other way (a Laboratory whose landing wasn't seen,
    2026-12-21), and ``auto_label`` would call whatever is left in the tray, a statue say, by its
    name in every build after."""
    return ({s.type for s in steps if s.status == "not_found" and s.note in ("no labelled icon", "none left in the tray")}
            - {f.type for f in filled if f.status in ("placed", "misplaced")} - {TRAY_CARD.get(k, k) for k in known} - known)


def auto_label(library: IconLibrary, pictures: list[np.ndarray], missing: set[str],
               log=print) -> str | None:
    """Name an unrecognised tray card by elimination: when the fill saw exactly one card no
    icon matched and exactly one type the layout needed had no card, that card is that type.
    Saves it as ``<icons>/<type>/auto_NNN.png`` (the library reloads it on the next build).
    Returns the type, or None when it's not that clear-cut."""
    missing = {k for k in missing if k != IGNORE and get_type(k).category != "trap"}
    if len(pictures) != 1 or len(missing) != 1:
        return None
    key = next(iter(missing))
    folder = library.root / key
    try:
        folder.mkdir(parents=True, exist_ok=True)
        n = max([int(p.stem.split("_")[-1]) for p in folder.glob("auto_*.png")
                 if p.stem.split("_")[-1].isdigit()] + [0]) + 1
        path = folder / f"auto_{n:03d}.png"
        if not cv2.imwrite(str(path), pictures[0]):
            return None
    except OSError as e:
        log(f"  couldn't save the auto-labelled card: {e}")
        return None
    log(f"  auto-labelled the unrecognised tray card as {key}: saved {path} (delete it if that's wrong)")
    return key


class UnlabelledIcons:
    """``<icons>/_unlabelled/card_NNN.png``: tray pictures waiting for a label (``autobuild
    calibrate`` / ``label`` name them). ``add`` saves a picture unless it's like one already
    labelled or already waiting (the same card again, e.g. with another "xN" count)."""

    def __init__(self, library: IconLibrary):
        from .tray import UNLABELLED, next_number, signature

        self.dir = library.root / UNLABELLED
        self.known = [sig for _, sig in library.entries]
        for p in sorted(self.dir.glob("*.png")) if self.dir.exists() else []:
            img = cv2.imread(str(p))
            if img is not None:
                self.known.append(signature(img))
        self.n = next_number(library.root) - 1

    def add(self, icon: np.ndarray) -> Path | None:
        from .tray import same_card, signature

        sig = signature(icon)
        if same_card(sig, self.known):
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n += 1
        path = self.dir / f"card_{self.n:03d}.png"
        cv2.imwrite(str(path), icon)
        self.known.append(sig)
        return path


def collect_icons(screen: Screen, library: IconLibrary, log: Callable[[str], None] = print) -> list[Path]:
    """Scroll through the whole tray and save every icon not already known to
    ``<icons>/_unlabelled/card_NNN.png``."""
    store = UnlabelledIcons(library)
    unl = store.dir
    saved: list[Path] = []

    def sweep_to_end(direction: int) -> None:
        for _ in range(40):
            frame, tray = still_frame(screen)
            scroll_tray(screen, frame, tray, direction)
            if not tray_changed(frame, still_frame(screen)[0], tray):
                return

    sweep_to_end(-1)  # start at the left end
    for _ in range(40):
        frame, tray = still_frame(screen)
        for c in tray.cards:
            if (path := store.add(c.icon(frame))) is not None:
                saved.append(path)
        scroll_tray(screen, frame, tray, 1)
        if not tray_changed(frame, still_frame(screen)[0], tray):
            break
    log(f"saved {len(saved)} new icons to {unl}")
    return saved


def contact_sheet(paths: list[Path], cols: int = 8, cell: int = 120) -> np.ndarray:
    rows = max(1, -(-len(paths) // cols))
    sheet = np.full((rows * (cell + 24), cols * cell, 3), 255, np.uint8)
    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        r, c = divmod(i, cols)
        img = cv2.resize(img, (cell - 8, cell - 8))
        y, x = r * (cell + 24), c * cell
        sheet[y + 4: y + cell - 4, x + 4: x + cell - 4] = img
        cv2.putText(sheet, p.stem.split("_")[-1], (x + 6, y + cell + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return sheet
