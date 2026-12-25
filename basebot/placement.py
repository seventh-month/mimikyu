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
* a Multi Mortar is one of the base's four mortars, geared up, and mostly gets read as a
  plain one. So a confident mortar too many takes the Multi Mortar's slot if no confident
  Multi Mortar did, and the one of the four that looks most like it gets its name;
* footprints never overlap. A confident building whose snapped spot is taken is
  moved by one tile if a free neighbouring spot exists. If none does, it takes
  the spot (where it was seen, or one tile off) that removes the fewest walls,
  never one with another building in it; with no such spot it is dropped. Weak
  "fill" boxes are never moved and never remove walls;
* but a building seen right on its tiles isn't moved for one doubtful wall (``WALL_DOUBT``):
  that wall is mostly a bit of the building itself, or of its neighbour, read as a wall. It
  goes instead, or the moved building ends up on the next one's spot, which is then lost.

Nothing is invented: a building with no box at all is reported as missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .catalogue import GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from .layout import Building

# One-tile moves tried for a blocked confident building.
_NUDGES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
# A single wall in a building's way goes, rather than the building moving a tile, when it was seen
# this much less surely than the building ...
WALL_DOUBT = 0.3
# ... and the building's box is less than this far from whole tiles.
ON_TILE = 0.3
# Longest run of weak wall boxes accepted between two trusted walls.
MAX_GAP = 3


@dataclass
class Candidate:
    type: str
    fx: float  # unrounded top-left tile of the footprint
    fy: float
    level: int | None = None
    confidence: float | None = None
    multi: float = 0.0  # a mortar's: how much the same spot also looks like a Multi Mortar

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
    mortars: list[tuple[int, float]] = []  # (index into ``placed``, Candidate.multi)
    out = Placement()

    def conf(c: Candidate) -> float:
        return 1.0 if c.confidence is None else c.confidence

    def put(c: Candidate, x: int, y: int) -> None:
        owner[y:y + c.size, x:x + c.size] = len(placed)
        if c.type == "mortar":
            mortars.append((len(placed), c.multi))
        conf_out = None if c.confidence is None else round(c.confidence, 3)
        placed.append(Building(type=c.type, x=x, y=y, level=c.level, confidence=conf_out))
        used[c.type] = used.get(c.type, 0) + 1

    def under(x: int, y: int, size: int) -> set[int]:
        """What stands on a footprint, as indices into ``placed``."""
        return {int(i) for i in np.unique(owner[y:y + size, x:x + size]) if i >= 0}

    def clear(wall_ids: set[int]) -> None:
        for i in wall_ids:
            placed[i] = None
            owner[owner == i] = -1
        used["wall"] -= len(wall_ids)
        out.walls_removed += len(wall_ids)

    def one_doubtful_wall(ids: set[int], c: Candidate) -> bool:
        """Is it a single wall, seen much less surely than building ``c``?"""
        if len(ids) != 1:
            return False
        w = placed[next(iter(ids))]
        return w.type == "wall" and w.confidence is not None and w.confidence < conf(c) - WALL_DOUBT

    # Read over a tile outside the village: scenery. Slid onto the edge, it would push what stands there.
    candidates = [c for c in candidates if min(c.fx, c.fy) >= -1 and max(c.fx, c.fy) + c.size <= GRID_SIZE + 1]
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

    # 3. Buildings, most confident first. Confident mortars beyond their count wait until the
    # other confident buildings are down: a Multi Mortar seen as one goes before them.
    ranked = sorted(others, key=lambda c: -conf(c))
    extra = [c for c in ranked if c.type == "mortar" and conf(c) >= sure_conf][_max_count("mortar"):]
    late = {id(c) for c in extra}
    ranked = [c for c in ranked if id(c) not in late]
    n_sure = sum(conf(c) >= sure_conf for c in ranked)
    for c in ranked[:n_sure] + extra + ranked[n_sure:]:
        multi_slot = False
        if used.get(c.type, 0) >= _max_count(c.type):
            multi_slot = id(c) in late and not used.get("multi_mortar")
            if not multi_slot:
                continue
        size = c.size
        sure = conf(c) >= sure_conf
        tx, ty = _clamp(int(round(c.fx)), size), _clamp(int(round(c.fy)), size)
        spots = [(tx, ty)]
        if sure:
            near = {(_clamp(tx + dx, size), _clamp(ty + dy, size)) for dx, dy in _NUDGES} - {(tx, ty)}
            spots += sorted(near, key=lambda p: (p[0] - c.fx) ** 2 + (p[1] - c.fy) ** 2)
        spot = next((p for p in spots if not under(*p, size)), None)
        if sure and spot not in (None, (tx, ty)) and max(abs(c.fx - tx), abs(c.fy - ty)) < ON_TILE:
            in_way = under(tx, ty, size)
            if one_doubtful_wall(in_way, c):
                clear(in_way)
                spot = (tx, ty)
        if spot is None and sure:
            # Last resort: of the spots blocked only by walls, take the one that removes the
            # fewest walls (nearest first on ties), and clear those walls.
            best = None
            for p in spots:
                blockers = under(*p, size)
                if all(placed[i].type == "wall" for i in blockers) and (best is None or len(blockers) < len(best[1])):
                    best = (p, blockers)
            if best is not None:
                spot, blockers = best
                clear(blockers)
        if spot is None:
            if sure:
                out.dropped_overlap += 1
            continue
        put(c, *spot)
        if multi_slot:
            placed[max(mortars, key=lambda m: (m[1], m[0]))[0]].type = "multi_mortar"
            used["mortar"] -= 1
            used["multi_mortar"] = 1
        out.nudged += spot != (tx, ty)
        out.filled += not sure

    out.buildings = [b for b in placed if b is not None]
    counts = {**TH19_MAX, "wall": WALL_MAX}
    out.missing = {k: n - used.get(k, 0) for k, n in counts.items() if used.get(k, 0) < n}
    return out
