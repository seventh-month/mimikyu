"""A second look at a finished build: scan the finished base and compare it with what the build
reported, piece by piece.

The builder judges a piece the moment it lands, from what changed on screen. That goes wrong in
crowded spots, and most walls aren't looked at one by one. Two things that don't depend on it are
read off the finished base here:

* the scan model's boxes: which building stands where;
* bare lawn: a spot that looks as it did on the empty village the build started from.

A piece is only judged again on clear evidence. "Not seen" alone says nothing (the model can't
read some looks, and a tower hides the walls behind it): the builder's word stands then.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from .autobuild import TRAY_CARD, StepResult
from .catalogue import CATALOGUE, GRID_SIZE, get_type
from .checks import visible
from .detect import snap_box_float
from .grid import VillageGrid

ON_TARGET = ("placed", "corrected")
SURE = 0.5  # a box at least this confident can say a building is somewhere else...
SEEN = 0.35  # ...and one this confident that it's on its spot
MIN_MATCHES = 15  # buildings that must line up with the plan, or the picture isn't read at all
NEAR = 0.45  # tiles: read this close to its spot, a building is on it
OFF = 0.68  # and from here on it's off: past what the model is out by for one that's on its spot
REACH = 2.5  # tiles from its spot that a building is looked for
# Lab difference from the empty village, a tile. Measured on 33 builds: bare lawn is under 30
# (beside a building 15-25, from its grass), a wall over 85.
BARE = 40.0
# Tiles the model (buildings_v10) reads a type off by, always the same way: its picture isn't
# centred on its footprint. Only the types it's out by 0.1 or more on; measured on the same builds.
LEAN = {"air_defense": (-0.21, -0.33), "air_sweeper": (0.13, 0.11), "army_camp": (-0.06, -0.13),
        "barracks": (0.12, 0.08), "bomb_tower": (-0.14, -0.15), "dark_barracks": (-0.03, 0.11),
        "dark_elixir_drill": (0.23, 0.05), "elixir_storage": (0.15, 0.09), "firecracker_tower": (-0.09, -0.18),
        "giga_bomb": (0.10, 0.00), "helper_hut": (-0.09, -0.24), "hero_hall": (-0.09, -0.30),
        "laboratory": (0.21, 0.26), "multi_archer_tower": (0.36, 0.08), "seasonal_defense": (0.18, 0.18),
        "spell_factory": (0.17, 0.10), "spiky_tower": (-0.34, -0.09), "squad_barracks": (-0.13, 0.09),
        "town_hall": (0.27, 0.05), "workshop": (-0.17, 0.07), "x_bow": (0.13, 0.07)}
# Which way a move of one tile goes on screen.
WAYS = {(1, 0): "down-right", (-1, 0): "up-left", (0, 1): "down-left", (0, -1): "up-right",
        (1, 1): "down", (-1, -1): "up", (1, -1): "right", (-1, 1): "left"}


@dataclass
class Recheck:
    """What the second look changed: (the step as it is now, the status it had)."""
    changes: list[tuple[StepResult, str]] = field(default_factory=list)

    @property
    def cleared(self) -> list[StepResult]:
        """In doubt or given up on, and there after all."""
        return [s for s, was in self.changes if s.status in ON_TARGET and was not in ON_TARGET]

    @property
    def caught(self) -> list[StepResult]:
        """Reported as on target, and not."""
        return [s for s, was in self.changes if s.status not in ON_TARGET and was in ON_TARGET]

    def log_lines(self) -> list[str]:
        """For the build log, as autobuild.read_build_log reads it (so /resume knows too)."""
        out = []
        for s, _ in self.changes:
            head = f"[recheck] {s.type} -> ({s.x}, {s.y}): "
            out.append(head + "failed")  # forget what the log said before
            if s.status != "failed":
                out.append(head + s.status + (f" (landed {tuple(s.landed)})" if s.status == "misplaced" else ""))
        return out


def way(dx: int, dy: int) -> str:
    """"1 tile up-left": a move of (dx, dy) tiles as it goes on screen."""
    if dx and dy and abs(dx) != abs(dy):
        return f"{way(dx, 0)} and {way(0, dy)}"
    n = max(abs(dx), abs(dy))
    return f"{n} tile{'s' if n != 1 else ''} {WAYS[(int(np.sign(dx)), int(np.sign(dy)))]}"


def _kind(key: str) -> str:
    return TRAY_CARD.get(key, key)  # a build's steps say Mortar for a Multi Mortar


def read(boxes, grid: VillageGrid) -> list[tuple[str, float, float, float]]:
    """(type, x, y, confidence) of each box: where its footprint's top corner is, in tiles."""
    out = []
    for label, box, conf in boxes:
        key = label.partition("@")[0]
        if key in CATALOGUE:
            fx, fy = snap_box_float(grid, box, key)
            lx, ly = LEAN.get(key, (0.0, 0.0))
            out.append((_kind(key), fx - lx, fy - ly, conf))
    return out


def line_up(seen, steps) -> tuple[float, float] | None:
    """How far everything read sits from the plan, in tiles (the view can move a little for the
    last picture): where most buildings agree. None if too few do."""
    spots = defaultdict(list)
    for s in steps:
        if s.type != "wall":
            spots[s.type].append((s.x, s.y))
    d = np.array([(x - px, y - py) for k, x, y, c in seen if c >= SEEN and k != "wall"
                  for px, py in spots.get(k, ()) if abs(x - px) < 6 and abs(y - py) < 6])
    if len(d) < MIN_MATCHES:
        return None
    close = np.hypot(*(d[:, None] - d[None]).transpose(2, 0, 1)) < 0.6
    best = close[int(np.argmax(close.sum(axis=1)))]
    if best.sum() < MIN_MATCHES:
        return None
    return tuple(float(v) for v in np.median(d[best], axis=0))


def lawn_difference(start: np.ndarray, start_grid: VillageGrid, final: np.ndarray, grid: VillageGrid) -> np.ndarray:
    """Each tile's difference between the finished base and the empty village (indexed [x, y])."""
    corners = np.array([(0, 0), (GRID_SIZE, 0), (0, GRID_SIZE)], float)
    m = cv2.getAffineTransform(start_grid.to_px(corners).astype(np.float32), grid.to_px(corners).astype(np.float32))
    h, w = final.shape[:2]
    was = cv2.warpAffine(start, m, (w, h))
    lab = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2LAB), (0, 0), 1.2).astype(np.float32) for i in (was, final)]
    diff = np.abs(lab[0] - lab[1]).sum(axis=2)
    inside = np.linspace(0.2, 0.8, 6)
    pts = np.array([(x + u, y + v) for x in range(GRID_SIZE) for y in range(GRID_SIZE) for u in inside for v in inside])
    px = np.rint(grid.to_px(pts)).astype(int)
    out = diff[px[:, 1].clip(0, h - 1), px[:, 0].clip(0, w - 1)]
    off = (px[:, 0] < 0) | (px[:, 0] >= w) | (px[:, 1] < 0) | (px[:, 1] >= h)
    out[off] = np.inf  # not in the picture: not known to be bare
    return np.percentile(out.reshape(GRID_SIZE, GRID_SIZE, -1), 75, axis=2, method="higher")


def _tiles(x: int, y: int, size: int) -> set[tuple[int, int]]:
    return {(i, j) for i in range(x, x + size) for j in range(y, y + size)}


def recheck(steps: list[StepResult], filled, boxes, final: np.ndarray, grid: VillageGrid,
            start: np.ndarray | None = None, start_grid: VillageGrid | None = None) -> Recheck | None:
    """Judge ``steps`` (BuildReport.steps; changed in place) again from the finished base.

    ``boxes``: what the scan model saw on ``final`` (YoloDetector.boxes), down to its weakest;
    ``grid``: the village on it; ``start``, ``start_grid``: the empty village before the build;
    ``filled``: what went in free space. None if the picture can't be lined up with the plan."""
    seen = read(boxes, grid)
    moved = line_up(seen, steps)
    if moved is None:
        return None
    seen = [(k, x - moved[0], y - moved[1], c) for k, x, y, c in seen]
    bare = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    if start is not None and start_grid is not None:
        # The model is out by a tenth of a tile or so overall: only a real move of the view counts.
        view = grid if max(map(abs, moved)) < 0.3 else VillageGrid(*(
            tuple(map(float, p)) for p in grid.to_px(np.array(
                [(0, 0), (GRID_SIZE, 0), (GRID_SIZE, GRID_SIZE), (0, GRID_SIZE)], float) + moved)))
        bare = lawn_difference(start, start_grid, final, view) < BARE

    out = Recheck()

    def judge(s: StepResult, status: str, note: str, landed=None) -> None:
        if s.status != status and not (s.status in ON_TARGET and status in ON_TARGET):
            out.changes.append((s, s.status))
        elif status == "misplaced" and tuple(s.landed or ()) != landed:
            out.changes.append((s, s.status))
        s.status, s.note, s.landed, s.sure = status, note, landed, True

    walls: dict[tuple[int, int], float] = {}
    for k, x, y, c in seen:
        if k == "wall":
            t = (int(round(x)), int(round(y)))
            walls[t] = max(walls.get(t, 0.0), c)
    buildings = [s for s in steps if s.type != "wall" and visible(s.type)]

    # Which box is which building: the closest pairs first, each used once.
    pairs = sorted((max(abs(x - s.x), abs(y - s.y)), -c, i, j) for i, s in enumerate(buildings)
                   for j, (k, x, y, c) in enumerate(seen)
                   if k == _kind(s.type) and c >= SEEN and max(abs(x - s.x), abs(y - s.y)) <= REACH)
    box_of: dict[int, tuple] = {}
    used: set[int] = set()
    for _, _, i, j in pairs:
        if i not in box_of and j not in used:
            box_of[i] = seen[j]
            used.add(j)

    def empty(s: StepResult) -> bool:
        """Mostly bare, and in the middle too: a low-level Air Defense leaves most of its spot bare."""
        size = get_type(s.type).size
        spot, edge = bare[s.x: s.x + size, s.y: s.y + size], (size - 1) // 2
        return bool(spot.mean() >= 0.5 and spot[edge: size - edge, edge: size - edge].all())

    there: set[int] = set()
    for i, s in enumerate(buildings):
        if i in box_of:
            _, x, y, _ = box_of[i]
            if max(abs(x - s.x), abs(y - s.y)) <= NEAR and not empty(s):
                there.add(i)
                if s.status not in ON_TARGET:
                    judge(s, "placed", "on its spot after all")

    # The tiles that are taken for certain: nothing else can be on them.
    taken: Counter = Counter()
    for i, s in enumerate(buildings):
        if i in there or (s.status in ON_TARGET and i not in box_of):
            taken.update(_tiles(s.x, s.y, get_type(s.type).size))
    for s in steps:
        if s.type == "wall" and not bare[s.x, s.y] and (walls.get((s.x, s.y), 0) >= SEEN or s.status in ON_TARGET):
            taken[(s.x, s.y)] += 1
    fill_down = Counter(_kind(f.type) for f in filled or [] if f.status in ("placed", "misplaced"))

    for i, s in enumerate(buildings):
        if i in there:
            continue
        size = get_type(s.type).size
        if i in box_of:
            _, x, y, c = box_of[i]
            if max(abs(x - s.x), abs(y - s.y)) < OFF or c < SURE:
                continue
            # Off by whole tiles: the nearest spot that's free, within reach of where it was read.
            spots = [(max(abs(x - a), abs(y - b)), a, b) for a in range(s.x - 3, s.x + 4) for b in range(s.y - 3, s.y + 4)
                     if (a, b) != (s.x, s.y) and 0 <= a <= GRID_SIZE - size and 0 <= b <= GRID_SIZE - size
                     and max(abs(x - a), abs(y - b)) <= NEAR and not any(taken[t] for t in _tiles(a, b, size))]
            if not spots or (s.status not in (*ON_TARGET, "misplaced") and fill_down[_kind(s.type)]):
                continue  # nowhere it could be; or it's the one the fill put down
            _, a, b = min(spots)
            judge(s, "misplaced", f"move it {way(s.x - a, s.y - b)}", (a, b))
        elif empty(s) and s.status in (*ON_TARGET, "misplaced"):
            judge(s, "failed", "nothing is there")

    for s in steps:
        if s.type != "wall":
            continue
        if bare[s.x, s.y]:
            if s.status in (*ON_TARGET, "misplaced"):
                judge(s, "failed", "nothing is there")
        elif walls.get((s.x, s.y), 0) >= SEEN and s.status not in ON_TARGET:
            judge(s, "placed", "on its spot after all")
    return out
