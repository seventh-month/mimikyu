"""Turn raw detections into a consistent layout.

Every detector produces *candidates*: a building type at a (possibly fractional)
top-left tile with a confidence. ``place`` picks which ones end up on the grid:

* walls go first, up to ``WALL_MAX``. Wall boxes are small and land on the right
  tile far more reliably than a big building's box, so a building overlapping
  walls is usually a building snapped one tile too close to a wall line;
* weak wall boxes (below the trusted threshold) are only used to close short gaps
  in wall lines: a run of at most ``MAX_GAP`` weak tiles with a trusted wall at
  each end. A weak wall on its own is ignored;
* then buildings, most confident first, so a weak box never pushes out a strong one;
* each type is filled up to its ``TH19_MAX`` count, using lower-confidence boxes
  (down to the detector's fill threshold) for slots the confident ones left empty;
* footprints never overlap. A confident building whose snapped spot is taken is
  moved by one tile if a free neighbouring spot exists. If none does, it takes
  the spot (where it was seen, or one tile off) that removes the fewest walls,
  never one with another building in it; with no such spot it is dropped. Weak
  "fill" boxes are never moved and never remove walls.

Nothing is invented: a building with no box at all is reported as missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .catalogue import GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from .layout import Building

# One-tile moves tried for a blocked confident building.
_NUDGES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
# Longest run of weak wall boxes accepted between two trusted walls.
MAX_GAP = 3


@dataclass
class Candidate:
    type: str
    fx: float  # unrounded top-left tile of the footprint
    fy: float
    level: int | None = None
    confidence: float | None = None

    @property
    def size(self) -> int:
        return get_type(self.type).size

    @classmethod
    def from_building(cls, b: Building) -> "Candidate":
        return cls(type=b.type, fx=float(b.x), fy=float(b.y), level=b.level, confidence=b.confidence)


@dataclass
class Placement:
    buildings: list[Building] = field(default_factory=list)
    filled: int = 0  # buildings placed from boxes below the confident threshold
    walls_filled: int = 0  # wall-line gaps closed with weak wall boxes
    nudged: int = 0  # moved one tile to avoid an overlap
    dropped_overlap: int = 0  # confident buildings blocked by another building
    walls_removed: int = 0  # walls taken out to make room for a confident building
    missing: dict[str, int] = field(default_factory=dict)  # type -> how many short of its count (walls too)


def _clamp(v: int, size: int) -> int:
    return max(0, min(GRID_SIZE - size, v))


def _max_count(key: str) -> int:
    return WALL_MAX if key == "wall" else TH19_MAX.get(key, 0)


def _gap_walls(weak: dict[tuple[int, int], Candidate], walls: set[tuple[int, int]],
               free: np.ndarray) -> list[Candidate]:
    """Weak wall boxes that close a straight gap of <= MAX_GAP tiles between two trusted walls.

    Never creates a 2x2 block of walls (walls are one tile wide), never uses a tile
    something else already stands on.
    """
    out: list[Candidate] = []
    done: set[tuple[int, int]] = set()
    for (x, y) in sorted(weak, key=lambda t: -(weak[t].confidence or 0)):
        if (x, y) in done or (x, y) in walls or not free[y, x]:
            continue
        for dx, dy in ((1, 0), (0, 1)):
            # Walk both ways along the axis through weak tiles until a trusted wall (or not).
            run = [(x, y)]
            ends = 0
            for sgn in (-1, 1):
                cx, cy = x + sgn * dx, y + sgn * dy
                while (cx, cy) in weak and (cx, cy) not in walls and len(run) <= MAX_GAP:
                    run.append((cx, cy))
                    cx, cy = cx + sgn * dx, cy + sgn * dy
                ends += (cx, cy) in walls
            if ends < 2 or len(run) > MAX_GAP or not all(free[ty, tx] for tx, ty in run):
                continue
            new = walls | set(run)
            if any({(tx, ty), (tx + a, ty), (tx, ty + b), (tx + a, ty + b)} <= new
                   for tx, ty in run for a in (-1, 1) for b in (-1, 1)):
                continue
            walls |= set(run)
            done |= set(run)
            out += [weak[t] for t in run]
            break
    return out


def place(candidates: list[Candidate], sure_conf: float = 0.0) -> Placement:
    """Place candidates on the grid without overlaps, up to each type's count.

    ``sure_conf``: candidates at or above it are trusted (and may be nudged one tile);
    those below only fill empty slots, at exactly the spot they were seen.
    Candidates without a confidence (rule-based detectors) count as sure.
    """
    owner = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=np.int32)  # index into ``placed``, -1 = free
    placed: list[Building | None] = []
    used: dict[str, int] = {}
    out = Placement()

    def conf(c: Candidate) -> float:
        return 1.0 if c.confidence is None else c.confidence

    def put(c: Candidate, x: int, y: int) -> None:
        owner[y:y + c.size, x:x + c.size] = len(placed)
        conf_out = None if c.confidence is None else round(c.confidence, 3)
        placed.append(Building(type=c.type, x=x, y=y, level=c.level, confidence=conf_out))
        used[c.type] = used.get(c.type, 0) + 1

    walls = [c for c in candidates if c.type == "wall"]
    others = [c for c in candidates if c.type != "wall"]

    # 1. Trusted walls, most confident first.
    weak: dict[tuple[int, int], Candidate] = {}
    for c in sorted(walls, key=lambda c: -conf(c)):
        t = (_clamp(int(round(c.fx)), 1), _clamp(int(round(c.fy)), 1))
        if conf(c) < sure_conf:
            if t not in weak or conf(c) > conf(weak[t]):
                weak[t] = c
        elif owner[t[1], t[0]] < 0 and used.get("wall", 0) < WALL_MAX:
            put(c, *t)

    # 2. Weak walls that close short gaps in wall lines.
    wall_tiles = {(b.x, b.y) for b in placed if b is not None}
    for c in _gap_walls(weak, wall_tiles, owner < 0):
        if used.get("wall", 0) >= WALL_MAX:
            break
        put(c, _clamp(int(round(c.fx)), 1), _clamp(int(round(c.fy)), 1))
        out.walls_filled += 1

    # 3. Buildings, most confident first.
    for c in sorted(others, key=lambda c: -conf(c)):
        if used.get(c.type, 0) >= _max_count(c.type):
            continue
        size = c.size
        sure = conf(c) >= sure_conf
        tx, ty = _clamp(int(round(c.fx)), size), _clamp(int(round(c.fy)), size)
        spots = [(tx, ty)]
        if sure:
            near = {(_clamp(tx + dx, size), _clamp(ty + dy, size)) for dx, dy in _NUDGES} - {(tx, ty)}
            spots += sorted(near, key=lambda p: (p[0] - c.fx) ** 2 + (p[1] - c.fy) ** 2)
        spot = next((p for p in spots if (owner[p[1]:p[1] + size, p[0]:p[0] + size] < 0).all()), None)
        if spot is None and sure:
            # Last resort: of the spots blocked only by walls, take the one that removes the
            # fewest walls (nearest first on ties), and clear those walls.
            best = None
            for p in spots:
                blockers = {int(i) for i in np.unique(owner[p[1]:p[1] + size, p[0]:p[0] + size]) if i >= 0}
                if all(placed[i].type == "wall" for i in blockers) and (best is None or len(blockers) < len(best[1])):
                    best = (p, blockers)
            if best is not None:
                spot, blockers = best
                for i in blockers:
                    placed[i] = None
                    owner[owner == i] = -1
                used["wall"] -= len(blockers)
                out.walls_removed += len(blockers)
        if spot is None:
            if sure:
                out.dropped_overlap += 1
            continue
        put(c, *spot)
        out.nudged += spot != (tx, ty)
        out.filled += not sure

    out.buildings = [b for b in placed if b is not None]
    counts = {**TH19_MAX, "wall": WALL_MAX}
    out.missing = {k: n - used.get(k, 0) for k, n in counts.items() if used.get(k, 0) < n}
    return out
