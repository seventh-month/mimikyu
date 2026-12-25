"""Base generator: makes a TH19 layout on its own from the catalogue (sizes, counts, defence
reach) and what it learned from the saved layouts in the library.

How it works:

1. **Walls**: by default the plan of one of the saved bases (``remix_plan``): its walls and
   the spots its buildings stood on, turned or mirrored at random. Which building goes on
   which spot is the generator's choice. Real bases close wall lines with buildings, so the
   spots are kept: moving buildings off them would open the base up. Or (style "rings", or nothing saved) a ring template:
   three square rings round the centre joined by spokes, varying with the seed.
2. **Depth**: every tile gets how many walls a ground troop must break to reach it from the
   edge (a 0-1 BFS, diagonal steps allowed, as troops slip between diagonal walls). 0 is
   outside every wall; the core has the most. Divided by the deepest tile it runs 0..1.
3. **Profile**: how deep each building type usually sits compared with the rest of its base
   (``depth_rank``: 0 the most exposed building, 1 the deepest), the median over the saved bases
   (``learn_profile``), falling back to ``DEFAULT_DEPTH`` for types with too few examples.
   That's the "knowledge": the more bases are saved, the more the generator builds like them.
4. **Placement**: buildings go in greedily, biggest and deepest-wanted first, each to the
   free spot whose depth is closest to its profile. Defences go first and only behind a
   wall (unless there's no room left there, which the score then punishes).
5. **Search**: simulated annealing moves and swaps buildings, keeping a change when the
   score improves (or, early on, sometimes when it doesn't, to escape dead ends).

Score (``score``), higher is better:

* ground and air coverage of every building tile by defences in reach (``DEFENCES``);
* how close each building's depth rank is to its profile;
* how spread out defences of the same type are (one splash or Air Defense can't cover
  for another one next to it);
* how many defences reach the Town Hall;
* minus defences an attacker reaches without breaking a wall.

``tweak`` (/generate's default) doesn't make a base from scratch: it keeps a saved base's walls and
spots, facing the same way, and swaps some of its buildings where that costs no score.

It only knows what the catalogue and the saved bases tell it: it can't attack its own
bases, so the score stands in for how strong a base really is.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

import numpy as np

from .catalogue import DEFENCES, GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from .checks import over_limits, problems
from .layout import Building, Layout

C = GRID_SIZE // 2  # rings are centred between tiles C-1 and C

# Depth rank (0 the most exposed building, 1 the deepest) of each type when the saved bases don't say.
DEFAULT_DEPTH: dict[str, float] = {
    "town_hall": 1.0, "monolith": 1.0, "giga_bomb": 1.0, "clan_castle": 0.9, "inferno_tower": 0.9,
    "x_bow": 0.8, "super_wizard_tower": 0.7, "air_defense": 0.7, "multi_gear_tower": 0.7,
    "spell_tower": 0.7, "hidden_tesla": 0.7, "guardian_shrine": 0.7, "revenge_tower": 0.7,
    "wizard_tower": 0.6, "multi_archer_tower": 0.6, "ricochet_cannon": 0.6, "firespitter": 0.6,
    "multi_mortar": 0.6, "mortar": 0.6, "bomb_tower": 0.6, "firecracker_tower": 0.6,
    "spiky_tower": 0.5, "seasonal_defense": 0.5, "air_sweeper": 0.5,
    "dark_elixir_storage": 0.6, "gold_storage": 0.4, "elixir_storage": 0.4,
}
OUTSIDE_DEPTH = 0.0  # anything not listed (collectors, army buildings, huts) goes outside
MIN_EXAMPLES = 3  # buildings of a type the saved bases need before their median counts

COVER_CAP = 8.0  # weighted defences on a tile beyond which more cover adds nothing
WEIGHTS = {"ground": 3.0, "air": 2.0, "depth": 4.0, "spread": 1.0, "town_hall": 1.0,
           "exposed": -8.0}  # a defence outside every wall is a free kill


# ---- walls ---------------------------------------------------------------------------

def _ring(h: int) -> list[tuple[int, int]]:
    """Tiles of the square ring with half-size ``h`` round the centre (side 2h tiles)."""
    a, b = C - h, C - 1 + h
    tiles = [(x, a) for x in range(a, b + 1)] + [(x, b) for x in range(a, b + 1)]
    tiles += [(a, y) for y in range(a + 1, b)] + [(b, y) for y in range(a + 1, b)]
    return tiles


def _spoke(inner: int, outer: int, side: int, offset: int) -> list[tuple[int, int]]:
    """A wall across the band between rings ``inner`` and ``outer`` (half-sizes), on ``side``
    (0 top, 1 right, 2 bottom, 3 left), ``offset`` tiles from the centre line along it."""
    run = range(C - outer + 1, C - inner)  # the band's tiles on the top side, outside in
    if side == 0:
        return [(C + offset, y) for y in run]
    if side == 1:
        return [(GRID_SIZE - 1 - y, C + offset) for y in run]
    if side == 2:
        return [(C - 1 - offset, GRID_SIZE - 1 - y) for y in run]
    return [(y, C - 1 - offset) for y in run]


def ring_walls(rng: random.Random, budget: int = WALL_MAX) -> set[tuple[int, int]]:
    """The wall template: three rings joined by spokes, exactly ``budget`` walls."""
    core = rng.choice([5, 5, 6])
    mid = core + 1 + rng.choice([5, 6])
    outer = mid + 1 + rng.choice([5, 6])
    while outer > C - 4:  # leave at least 4 tiles outside for army camps and collectors
        outer -= 1
    walls: set[tuple[int, int]] = set()
    for h in (core, mid, outer):
        walls.update(_ring(h))
    bands = [(core, mid), (mid, outer)]
    # spokes, more in the longer outer band; each band's spokes turn like a pinwheel
    left = budget - len(walls)
    per_band = [0, 0]
    widths = [mid - core - 1, outer - mid - 1]
    while left >= min(widths):
        k = 1 if per_band[1] <= per_band[0] * 1.6 and left >= widths[1] else 0
        if left < widths[k]:
            k = 1 - k
        per_band[k] += 1
        left -= widths[k]
    for (inner, out), n in zip(bands, per_band):
        span = inner - 2  # keep spokes off the inner ring's corners
        for i in range(n):
            side = i % 4
            j = i // 4
            per_side = (n - side + 3) // 4
            offset = round((j + 0.5) / per_side * 2 * span - span) + rng.choice([-1, 0, 0, 1])
            offset = max(-span, min(span - 1, offset))
            walls.update(_spoke(inner, out, side, offset))
    # whatever is left doubles the middle of one side of the outer ring, from outside
    double = _ring(outer + 1)
    side = rng.randrange(4)
    order = sorted(double, key=lambda p: abs(_rotate(p, -side)[0] - C + 0.5) + 100 * (
        _rotate(p, -side)[1] != C - outer - 1))  # that side's middle first
    for p in order:
        if len(walls) >= budget:
            break
        walls.add(p)
    return walls


def _rotate(p: tuple[int, int], quarter: int) -> tuple[int, int]:
    """Turn tile ``p`` by ``quarter`` quarter-turns clockwise round the map's centre."""
    x, y = p
    for _ in range(quarter % 4):
        x, y = GRID_SIZE - 1 - y, x
    return x, y


def wall_depth(walls: np.ndarray) -> np.ndarray:
    """Walls a ground troop breaks to reach each tile from outside the map (0-1 BFS).
    ``walls`` is a bool grid indexed [y, x]."""
    n = walls.shape[0]
    depth = np.full(walls.shape, 10**6, int)
    q: deque[tuple[int, int]] = deque()
    for i in range(n):
        for x, y in ((i, 0), (i, n - 1), (0, i), (n - 1, i)):
            d = int(walls[y, x])
            if d < depth[y, x]:
                depth[y, x] = d
                (q.appendleft if d == 0 else q.append)((x, y))
    while q:
        x, y = q.popleft()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if (dx or dy) and 0 <= nx < n and 0 <= ny < n:
                    if dx and dy and walls[y, nx] and walls[ny, x]:
                        continue  # two walls touching at a corner block the diagonal
                    w = int(walls[ny, nx])
                    if depth[y, x] + w < depth[ny, nx]:
                        depth[ny, nx] = depth[y, x] + w
                        (q.appendleft if w == 0 else q.append)((nx, ny))
    return depth


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """``a`` moved by (dy, dx), filling with False (no wrap-around)."""
    out = np.zeros_like(a)
    n, m = a.shape
    out[max(dy, 0):n + min(dy, 0), max(dx, 0):m + min(dx, 0)] = a[max(-dy, 0):n - max(dy, 0),
                                                                  max(-dx, 0):m - max(dx, 0)]
    return out


def close_gaps(walls: np.ndarray, blocked: np.ndarray | None = None, reach: int = 2) -> np.ndarray:
    """``walls`` with short gaps in wall lines filled: a tile with a wall on each side along
    a row, column or diagonal, at most ``reach`` + 1 tiles apart in all. Scans miss a wall
    here and there, and one missing tile lets the depth BFS leak into the core. Tiles in
    ``blocked`` (buildings) are never filled."""
    add = np.zeros_like(walls)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        # a wall at -k1 and one at +k2, and the line carries on past at least one of them:
        # two parallel lines a tile apart are not a gap
        for k1 in range(1, reach + 1):
            for k2 in range(1, reach + 2 - k1):
                before = _shift(walls, dy * k1, dx * k1)
                after = _shift(walls, -dy * k2, -dx * k2)
                carries = (before & _shift(walls, dy * (k1 + 1), dx * (k1 + 1))) | (
                    after & _shift(walls, -dy * (k2 + 1), -dx * (k2 + 1)))
                add |= before & after & carries
    add &= ~walls
    out = walls | add
    if blocked is not None:
        out &= ~blocked | walls
    return out


def _transform(p: tuple[int, int], k: int) -> tuple[int, int]:
    """Tile ``p`` under one of the 8 turns and mirrors of the map (``k`` 0..7)."""
    x, y = _rotate(p, k % 4)
    return (GRID_SIZE - 1 - x, y) if k >= 4 else (x, y)


def _neighbours(p: tuple[int, int]):
    x, y = p
    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
        if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
            yield nx, ny


Slot = tuple[int, int, int]  # x, y, size: a spot a building stood on in a saved base


def remix_plan(layout: Layout, rng: random.Random, budget: int = WALL_MAX) -> tuple[set[tuple[int, int]], list[Slot]]:
    """The wall plan of saved ``layout``: its walls (trimmed or padded to exactly ``budget``)
    and the spots its buildings stood on, all turned or mirrored at random. The generator
    decides which building goes on which spot.

    The spots matter as much as the walls: real bases end wall lines at buildings and let
    the buildings close the gap, so moving buildings off their spots opens the base up."""
    out = {(b.x, b.y) for b in layout.buildings
           if b.type == "wall" and 0 <= b.x < GRID_SIZE and 0 <= b.y < GRID_SIZE}
    slots = [(b.x, b.y, b.size) for b in layout.buildings
             if b.type != "wall" and 0 <= b.x and b.x + b.size <= GRID_SIZE and 0 <= b.y and b.y + b.size <= GRID_SIZE]
    taken = {(x + i, y + j) for x, y, sz in slots for i in range(sz) for j in range(sz)}
    out -= taken
    # too many: drop lone walls, then the ends of stubs, which close nothing
    while len(out) > budget:
        out.discard(min(out, key=lambda p: (sum(q in out for q in _neighbours(p)), rng.random())))
    # too few (the scan missed some): double the outermost wall from outside
    if len(out) < budget:
        grid = np.zeros((GRID_SIZE, GRID_SIZE), bool)
        for x, y in out | taken:
            grid[y, x] = True
        depth = wall_depth(grid)
        anchor = rng.choice(sorted(out)) if out else (C, C)
        edge = [(x, y) for y in range(GRID_SIZE) for x in range(GRID_SIZE)
                if not grid[y, x] and depth[y, x] == 0 and any(q in out for q in _neighbours((x, y)))]
        edge.sort(key=lambda p: (p[0] - anchor[0]) ** 2 + (p[1] - anchor[1]) ** 2)
        out.update(edge[:budget - len(out)])
        free = [(x, y) for y in range(GRID_SIZE - 1, -1, -1) for x in range(GRID_SIZE)
                if (x, y) not in out and (x, y) not in taken]
        out.update(free[:budget - len(out)])  # still short (a tiny wall plan): along the map's edge
    k = rng.randrange(1, 8)  # never as saved: always turned or mirrored
    turned = []
    for x, y, sz in slots:
        corners = [_transform((x + dx, y + dy), k) for dx in (0, sz - 1) for dy in (0, sz - 1)]
        turned.append((min(c[0] for c in corners), min(c[1] for c in corners), sz))
    return {_transform(p, k) for p in out}, turned


def slot_depth(walls: np.ndarray, slots: list[Slot]) -> np.ndarray:
    """Normalised depth (0..1) for a wall plan whose buildings close some of its gaps: walls
    and spots both block the BFS, and each spot gets the depth of the open tiles round it
    (the side an attacker reaches it from)."""
    block = walls.copy()
    for x, y, sz in slots:
        block[y:y + sz, x:x + sz] = True
    d = wall_depth(block).astype(float)
    out = d.copy()
    for x, y, sz in slots:
        y0, x0, y1, x1 = max(y - 1, 0), max(x - 1, 0), min(y + sz + 1, GRID_SIZE), min(x + sz + 1, GRID_SIZE)
        around = d[y0:y1, x0:x1][~block[y0:y1, x0:x1]]
        out[y:y + sz, x:x + sz] = around.min() if around.size else d[y:y + sz, x:x + sz].min()
    return _norm_depth(out, walls)


def wall_sources(layouts: list[Layout], min_walls: int = 320) -> list[Layout]:
    """Saved layouts whose walls are complete enough to build a new base in: a Town Hall and
    at least ``min_walls`` walls (a partial scan's walls leave the base open)."""
    return [lay for lay in layouts
            if sum(b.type == "wall" for b in lay.buildings) >= min_walls
            and any(b.type == "town_hall" for b in lay.buildings)]


def _norm_depth(depth: np.ndarray, walls: np.ndarray) -> np.ndarray:
    top = depth[~walls].max() if (~walls).any() else 0
    return depth / top if top else np.zeros_like(depth, float)


# ---- learning from saved bases ---------------------------------------------------------

def depth_rank(depths: np.ndarray) -> np.ndarray:
    """Each building's depth as a share of the base's buildings less deep than it (ties count
    half): 0 the most exposed, 1 the deepest. Scale-free, so bases with two rings and bases
    with eight compare."""
    if len(depths) < 2:
        return np.full(len(depths), 0.5)
    below = (depths[None, :] < depths[:, None]).sum(1)
    same = (depths[None, :] == depths[:, None]).sum(1) - 1
    return (below + 0.5 * same) / (len(depths) - 1)


def learn_profile(layouts: list[Layout], min_walls: int = 250) -> dict[str, float]:
    """Median depth rank (``depth_rank``, 0..1) of each building type over ``layouts`` with at least ``min_walls``
    walls and a Town Hall (partial scans would teach it wrong). Types seen fewer than
    ``MIN_EXAMPLES`` times use ``DEFAULT_DEPTH``."""
    seen: dict[str, list[float]] = defaultdict(list)
    for layout in layouts:
        walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
        for b in layout.buildings:
            if b.type == "wall" and 0 <= b.x < GRID_SIZE and 0 <= b.y < GRID_SIZE:
                walls[b.y, b.x] = True
        if walls.sum() < min_walls or not any(b.type == "town_hall" for b in layout.buildings):
            continue
        taken = np.zeros_like(walls)
        for b in layout.buildings:
            if b.type != "wall":
                taken[max(b.y, 0):b.y + b.size, max(b.x, 0):b.x + b.size] = True
        walls = close_gaps(walls, taken)
        depth = wall_depth(walls)
        pieces = [b for b in layout.buildings if b.type != "wall"]
        found = []
        for b in pieces:
            x0, y0 = max(b.x, 0), max(b.y, 0)
            x1, y1 = min(b.x + b.size, GRID_SIZE), min(b.y + b.size, GRID_SIZE)
            patch = depth[y0:y1, x0:x1][~walls[y0:y1, x0:x1]]
            found.append(float(patch.min()) if patch.size else None)
        kept = [(b, d) for b, d in zip(pieces, found) if d is not None]
        for (b, _), r in zip(kept, depth_rank(np.array([d for _, d in kept]))):
            seen[b.type].append(float(r))
    profile = {t: DEFAULT_DEPTH.get(t, OUTSIDE_DEPTH) for t in TH19_MAX}
    for t, vals in seen.items():
        if t in profile and len(vals) >= MIN_EXAMPLES:
            profile[t] = float(np.median(vals))
    return profile


# ---- scoring -------------------------------------------------------------------------

def _kernel(t: str) -> tuple[np.ndarray, int]:
    """Tiles a defence of type ``t`` reaches, relative to its top-left tile, padded by ``m``."""
    d, s = DEFENCES[t], get_type(t).size
    m = math.ceil(d.reach) + 1
    idx = np.arange(-m, m + s) + 0.5 - s / 2
    dist = np.hypot(idx[None, :], idx[:, None])
    return (dist <= d.reach) & (dist >= d.min_reach), m


_KERNELS: dict[str, tuple[np.ndarray, int]] = {}
PAD = max(math.ceil(d.reach) + 1 for d in DEFENCES.values())


def kernel(t: str) -> tuple[np.ndarray, int]:
    if t not in _KERNELS:
        _KERNELS[t] = _kernel(t)
    return _KERNELS[t]


@dataclass
class Score:
    total: float
    ground: float  # share of building tiles with full ground cover (0..1, capped per tile)
    air: float
    depth: float  # 1 = every building at its profile depth
    spread: float
    town_hall: float
    exposed: int = 0  # defences an attacker reaches without breaking a wall
    uncovered: int = 0  # building tiles no ground defence reaches

    def summary(self) -> str:
        return (f"ground cover {self.ground:.0%}, air cover {self.air:.0%}, depth fit {self.depth:.0%}, "
                f"spread {self.spread:.0%}, Town Hall cover {self.town_hall:.0%}, "
                f"{self.exposed} defence{'s' if self.exposed != 1 else ''} reachable without breaking a wall")


def score(buildings: list[Building], nd: np.ndarray, profile: dict[str, float]) -> Score:
    n = GRID_SIZE + 2 * PAD
    g = np.zeros((n, n))
    a = np.zeros((n, n))
    target = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    depths = []
    by_type: dict[str, list[tuple[float, float]]] = defaultdict(list)
    th = None
    for b in buildings:
        s = b.size
        target[b.y:b.y + s, b.x:b.x + s] = True
        depths.append(float(nd[b.y:b.y + s, b.x:b.x + s].min()))
        cx, cy = b.x + s / 2, b.y + s / 2
        if b.type == "town_hall":
            th = (cx, cy)
        d = DEFENCES.get(b.type)
        if d is None:
            continue
        by_type[b.type].append((cx, cy))
        k, m = kernel(b.type)
        y0, x0 = PAD + b.y - m, PAD + b.x - m
        sl = (slice(y0, y0 + k.shape[0]), slice(x0, x0 + k.shape[1]))
        if d.ground:
            g[sl] += k * d.weight
        if d.air:
            a[sl] += k * d.weight
    g, a = g[PAD:-PAD, PAD:-PAD], a[PAD:-PAD, PAD:-PAD]
    gt, at = g[target], a[target]
    ground = float(np.minimum(gt, COVER_CAP).mean() / COVER_CAP) if gt.size else 0.0
    air = float(np.minimum(at, COVER_CAP).mean() / COVER_CAP) if at.size else 0.0
    depth = 0.0
    if buildings:
        want = np.array([profile.get(b.type, OUTSIDE_DEPTH) for b in buildings])
        heavy = np.array([2.0 if b.type in DEFENCES else 1.0 for b in buildings])
        err = (depth_rank(np.array(depths)) - want) ** 2 * heavy
        depth = 1.0 - float(err.sum() / heavy.sum())
    gaps = []
    for pts in by_type.values():
        if len(pts) < 2:
            continue
        p = np.array(pts)
        dist = np.hypot(*(p[:, None, :] - p[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(dist, np.inf)
        gaps.extend(np.minimum(dist.min(axis=1), 8.0) / 8.0)
    spread = float(np.mean(gaps)) if gaps else 1.0
    th_cover = 0.0
    if th is not None:
        ty, tx = int(th[1]), int(th[0])
        th_cover = min((g[ty, tx] + a[ty, tx]) / (4 * COVER_CAP), 1.0)
    is_def = [b.type in DEFENCES for b in buildings]
    exposed = sum(1 for d, x in zip(depths, is_def) if x and d == 0)
    parts = {"ground": ground, "air": air, "depth": depth, "spread": spread, "town_hall": th_cover,
             "exposed": exposed / max(sum(is_def), 1)}
    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return Score(total, ground, air, depth, spread, th_cover, exposed, int((gt == 0).sum()))


# ---- placement and search --------------------------------------------------------------

def _windows(free: np.ndarray, s: int) -> np.ndarray:
    """Bool grid [y, x]: an s-by-s building fits with its top-left tile at (x, y)."""
    c = np.pad(free.astype(int), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    n = free.shape[0] - s + 1
    sums = c[s:s + n, s:s + n] - c[0:n, s:s + n] - c[s:s + n, 0:n] + c[0:n, 0:n]
    return sums == s * s


@dataclass
class Generated:
    layout: Layout
    score: Score
    seed: int
    profile: dict[str, float]
    learned_from: int = 0  # saved bases the profile came from
    left_out: list[str] = field(default_factory=list)  # buildings that didn't fit
    walls_from: str = ""  # the saved base whose walls it uses ("" for the ring template)


def generate(seed: int | None = None, profile: dict[str, float] | None = None, iterations: int = 4000,
             counts: dict[str, int] | None = None, title: str = "", learned_from: int = 0,
             walls_of: Layout | None = None, walls_from: str = "") -> Generated:
    """A new layout with every building in ``counts`` (default: a maxed TH19) and
    ``WALL_MAX`` walls: the walls of ``walls_of`` (a saved base, see ``remix_plan``) if
    given (its building spots too), else the ring template. ``walls_from`` names that base for the reply."""
    seed = random.randrange(10**6) if seed is None else seed
    rng = random.Random(seed)
    profile = profile or {t: DEFAULT_DEPTH.get(t, OUTSIDE_DEPTH) for t in TH19_MAX}
    counts = counts or TH19_MAX

    slots: list[Slot] | None = None
    if walls_of is not None:
        wall_set, slots = remix_plan(walls_of, rng)
    else:
        wall_set = ring_walls(rng)
    walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    for x, y in wall_set:
        walls[y, x] = True
    nd = slot_depth(walls, slots) if slots else _norm_depth(wall_depth(walls), walls)

    occ = np.where(walls, -1, 0)  # -1 wall, 0 free, i+1 building i
    inside = nd > 0  # behind at least one wall: a footprint without walls is all one depth

    def room(t: str) -> np.ndarray:
        """Free tiles a building of type ``t`` may move to: defences stay behind the walls."""
        return (occ == 0) & inside if t in DEFENCES else occ == 0
    pieces = [t for t, n in counts.items() for _ in range(n)]
    # defences first (they need the room behind the walls), then biggest and deepest-wanted first
    pieces.sort(key=lambda t: (t not in DEFENCES, -get_type(t).size, -profile.get(t, OUTSIDE_DEPTH), rng.random()))
    buildings: list[Building] = []
    left_out = []
    for t in pieces:
        s = get_type(t).size
        want = profile.get(t, OUTSIDE_DEPTH)
        if slots:  # a free spot of its size from the saved base, behind the walls for a defence
            spots = [(x, y) for x, y, sz in slots if sz == s and not occ[y:y + s, x:x + s].any()]
            if t in DEFENCES and any(nd[y, x] > 0 for x, y in spots):
                spots = [(x, y) for x, y in spots if nd[y, x] > 0]
            if spots:
                x, y = min(spots, key=lambda p: abs(nd[p[1], p[0]] - want) + rng.random() * 0.15)
                buildings.append(Building(t, x, y))
                occ[y:y + s, x:x + s] = len(buildings)
                continue
        ok = _windows(room(t), s)
        if not ok.any():  # no room behind the walls: anywhere free, and the score counts it exposed
            ok = _windows(occ == 0, s)
        ys, xs = np.nonzero(ok)
        if not len(xs):
            left_out.append(t)
            continue
        cost = np.abs(nd[ys, xs] - want) + np.array([rng.random() * 0.15 for _ in xs])
        if t == "town_hall" and walls_of is None:  # the ring template's core is the middle
            cost = cost + np.hypot(xs + s / 2 - C, ys + s / 2 - C) * 0.05
        i = int(np.argmin(cost))
        b = Building(t, int(xs[i]), int(ys[i]))
        buildings.append(b)
        occ[b.y:b.y + s, b.x:b.x + s] = len(buildings)

    current = score(buildings, nd, profile)
    best, best_pos = current, [(b.x, b.y) for b in buildings]
    temp0 = 0.05
    for it in range(iterations):
        temp = temp0 * (1 - it / max(iterations, 1)) + 1e-4
        i = rng.randrange(len(buildings))
        b = buildings[i]
        s = b.size
        r = rng.random()
        occ[b.y:b.y + s, b.x:b.x + s] = 0
        if r < (0.7 if slots else 0.2):  # swap with another of the same size
            # same size, and never a defence onto a spot outside the walls
            same = [j for j, o in enumerate(buildings) if o.size == s and o.type != b.type
                    and (slots or b.type not in DEFENCES or inside[o.y, o.x])
                    and (slots or o.type not in DEFENCES or inside[b.y, b.x])]
            if not same:
                occ[b.y:b.y + s, b.x:b.x + s] = i + 1
                continue
            j = rng.choice(same)
            o = buildings[j]
            old = (b.x, b.y, o.x, o.y)
            b.x, b.y, o.x, o.y = o.x, o.y, b.x, b.y
            new = score(buildings, nd, profile)
            if new.total >= current.total or rng.random() < math.exp((new.total - current.total) / temp):
                current = new
                occ[b.y:b.y + s, b.x:b.x + s] = i + 1
                occ[o.y:o.y + s, o.x:o.x + s] = j + 1
            else:
                b.x, b.y, o.x, o.y = old
                occ[b.y:b.y + s, b.x:b.x + s] = i + 1
        elif slots:  # to an empty spot of its size: buildings stay on the saved base's spots
            spots = [(x, y) for x, y, sz in slots if sz == s and not occ[y:y + s, x:x + s].any()]
            if not spots:
                occ[b.y:b.y + s, b.x:b.x + s] = i + 1
                continue
            old = (b.x, b.y)
            b.x, b.y = rng.choice(spots)
            new = score(buildings, nd, profile)
            if new.total >= current.total or rng.random() < math.exp((new.total - current.total) / temp):
                current = new
            else:
                b.x, b.y = old
            occ[b.y:b.y + s, b.x:b.x + s] = i + 1
        else:
            ok = _windows(room(b.type), s)
            if r < 0.75:  # a short hop
                x0, y0 = max(b.x - 3, 0), max(b.y - 3, 0)
                near = np.zeros_like(ok)
                near[y0:b.y + 4, x0:b.x + 4] = ok[y0:b.y + 4, x0:b.x + 4]
                ok = near
            ys, xs = np.nonzero(ok)
            if not len(xs):
                occ[b.y:b.y + s, b.x:b.x + s] = i + 1
                continue
            k = rng.randrange(len(xs))
            old = (b.x, b.y)
            b.x, b.y = int(xs[k]), int(ys[k])
            new = score(buildings, nd, profile)
            if new.total >= current.total or rng.random() < math.exp((new.total - current.total) / temp):
                current = new
            else:
                b.x, b.y = old
            occ[b.y:b.y + s, b.x:b.x + s] = i + 1
        if current.total > best.total:
            best, best_pos = current, [(o.x, o.y) for o in buildings]

    for b, (x, y) in zip(buildings, best_pos):
        b.x, b.y = x, y
    out = [Building("wall", x, y) for x, y in sorted(wall_set)] + buildings
    layout = Layout(out, title or f"Generated base #{seed}")
    return Generated(layout, best, seed, profile, learned_from, left_out, walls_from)


STYLES = ("saved", "rings")


def generate_from_library(library, seed: int | None = None, iterations: int = 4000,
                          title: str = "", style: str = "saved") -> Generated:
    """``generate`` with the depth profile learned from every layout in ``library``.

    ``style`` "saved" (the default) builds in the walls of one of the saved bases, picked by
    the seed, so the base looks like the ones people actually use; "rings" (or no saved base
    with complete walls) uses the ring template."""
    saved = library.all() if library is not None else []
    layouts = [s.layout for s in saved]
    seed = random.randrange(10**6) if seed is None else seed
    walls_of, walls_from = None, ""
    if style == "saved":
        sources = [s for s in saved if wall_sources([s.layout])]
        if sources:
            pick = sources[seed % len(sources)]
            walls_of, walls_from = pick.layout, f"#{pick.id}" + (f" {pick.title}" if pick.title else "")
    return generate(seed, learn_profile(layouts), iterations, title=title, learned_from=len(layouts),
                    walls_of=walls_of, walls_from=walls_from)


# ---- tweaking a saved base -------------------------------------------------------------

TWEAK_SWAPS = 12  # pairs of buildings that trade places: enough to throw off an attack planned on the original
MIN_SWAPS = 8  # fewer than this isn't worth handing out (and must stay over library.SAME_SWAPPED buildings)
TWEAK_TRIES = 60  # pairs looked at for each swap
MAX_OUTWARD = 3.0  # tiles further from the middle a defence may end up (trading with another defence)...
MAX_SHALLOWER = 0.2  # ...and how much less deep in the walls (0..1): the score alone lets one go to the map's edge


def tweakable(layout: Layout) -> bool:
    """Can ``tweak`` work on this saved base? A whole Town Hall 19 base, buildable as it is: most of
    its walls, a Town Hall, nothing overlapping and nothing a TH19 base doesn't have."""
    return bool(wall_sources([layout])) and not problems(layout) and not over_limits(layout)


@dataclass
class Tweaked:
    layout: Layout
    seed: int
    before: Score
    after: Score
    swaps: list[tuple[Building, Building]]  # the buildings that traded places, where they stand now


def tweak(base: Layout, seed: int | None = None, profile: dict[str, float] | None = None,
          swaps: int = TWEAK_SWAPS, title: str = "") -> Tweaked:
    """``base`` with up to ``swaps`` pairs of same-sized buildings trading places. Walls, the Town
    Hall and every building's footprint stay as they are, so the walls close as they did. Each
    building moves at most once, each pair has a defence in it, no defence ends up clearly less protected, and the base never scores worse
    than it did (``score``), nor covers less of itself. ValueError if ``base`` has no ``MIN_SWAPS`` pairs like that."""
    seed = random.randrange(10**6) if seed is None else seed
    rng = random.Random(seed)
    profile = profile or {t: DEFAULT_DEPTH.get(t, OUTSIDE_DEPTH) for t in TH19_MAX}
    layout = Layout([replace(b) for b in base.buildings], title or base.title)
    buildings = [b for b in layout.buildings if b.type != "wall"]
    walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    for b in layout.buildings:
        if b.type == "wall":
            walls[b.y, b.x] = True
    nd = slot_depth(walls, [(b.x, b.y, b.size) for b in buildings])
    before = current = score(buildings, nd, profile)
    movable = [b for b in buildings if b.type != "town_hall" and get_type(b.type).category != "trap"]
    done: list[tuple[Building, Building]] = []

    def worse_off(b: Building, other: Building) -> bool:
        """Would defence ``b`` stand clearly less protected on ``other``'s spot? For a building that
        isn't a defence it never moves out at all."""
        if b.type not in DEFENCES:
            return False
        slack = MAX_OUTWARD if other.type in DEFENCES else 0.0

        def out(px: int, py: int) -> float:
            return max(abs(px + b.size / 2 - C), abs(py + b.size / 2 - C))
        return (out(other.x, other.y) > out(b.x, b.y) + slack
                or nd[other.y, other.x] < nd[b.y, b.x] - MAX_SHALLOWER)

    while len(done) < swaps:
        pairs = [(a, b) for i, a in enumerate(movable) for b in movable[i + 1:]
                 if a.size == b.size and a.type != b.type and (a.type in DEFENCES or b.type in DEFENCES)
                 and not worse_off(a, b) and not worse_off(b, a)]
        for a, b in rng.sample(pairs, min(TWEAK_TRIES, len(pairs))):
            a.x, a.y, b.x, b.y = b.x, b.y, a.x, a.y
            new = score(buildings, nd, profile)
            if (new.total >= before.total and new.exposed <= before.exposed
                    and new.ground >= before.ground and new.air >= before.air):
                current = new
                done.append((a, b))
                movable = [m for m in movable if m is not a and m is not b]
                break
            a.x, a.y, b.x, b.y = b.x, b.y, a.x, a.y
        else:
            break  # nothing left that keeps the base as strong
    if len(done) < MIN_SWAPS:
        raise ValueError("this base has too few buildings that can trade places without making it weaker")
    return Tweaked(layout, seed, before, current, done)
