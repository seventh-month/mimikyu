"""Is a layout buildable? Checked on the blueprint before anything is built or paid for.

A scan can misread a piece onto another one, or past the village's edge (a 4x4 Hero Hall that
can't fit ended a Dec 1 build with "place by hand"). Those can never go down where the layout
says, so they're worth fixing first: ``problems`` lists them. ``warnings`` are softer: more of a
building than a maxed Town Hall 19 base has usually means a misread, but the build still works.

A scan can also miss a building altogether. The build then has it left over and puts it in free
space, so ``missing`` (before a build) and ``unplanned`` (after one) name those pieces: a base with
its Army Camp in a corner was once called "100% on target" (2026-12-21).
"""

from __future__ import annotations

from collections import Counter

from .catalogue import CATALOGUE, GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from .layout import Building, Layout


def _where(b: Building) -> str:
    return f"{get_type(b.type).name} at ({b.x}, {b.y})"


def problems(layout: Layout, most: int = 8) -> list[str]:
    """Pieces that can't go down as the layout says: off the village, on top of another, or of
    a type the bot doesn't know. At most ``most`` lines, the rest counted."""
    out: list[str] = []
    for b in layout.buildings:
        if b.type not in CATALOGUE:
            out.append(f"`{b.type[:40]}` at ({b.x}, {b.y}) isn't a building the bot knows")
            continue
        s = get_type(b.type).size
        if b.x < 0 or b.y < 0 or b.x + s > GRID_SIZE or b.y + s > GRID_SIZE:
            out.append(f"{_where(b)} sticks out of the village")
    # Overlaps: a grid of who's on each tile, so ~450 pieces don't need 100k pair checks.
    owner: dict[tuple[int, int], Building] = {}
    clashes: list[tuple[Building, Building]] = []
    seen: set[tuple[int, int]] = set()
    for i, b in enumerate(layout.buildings):
        s = get_type(b.type).size
        for x in range(b.x, b.x + s):
            for y in range(b.y, b.y + s):
                other = owner.get((x, y))
                if other is not None and (id(other), id(b)) not in seen:
                    seen.add((id(other), id(b)))
                    clashes.append((other, b))
                owner[(x, y)] = b
    out += [f"{_where(a)} overlaps {_where(b)}" for a, b in clashes]
    if len(out) > most:
        out = out[:most] + [f"…and {len(out) - most} more"]
    return out


GONE_AT_TH19 = ("cannon", "archer_tower", "scattershot")  # merged into newer defences: none on a TH19 base


def limit(key: str) -> int | None:
    """The most of ``key`` a maxed Town Hall 19 base can have (None: no limit known, e.g. traps)."""
    if key == "wall":
        return WALL_MAX
    if key in GONE_AT_TH19:
        return 0
    return TH19_MAX.get(key)


def over_limits(layout: Layout) -> list[str]:
    """Pieces there are more of than a base can have (so the bot's game accounts don't have them
    either): a build with any is refused."""
    counts = Counter(b.type for b in layout.buildings)
    out = []
    for key, n in sorted(counts.items()):
        cap = limit(key)
        if cap is not None and n > cap:
            out.append(f"{n} × {get_type(key).name}: a base can have {cap}" if cap else
                       f"{get_type(key).name}: not on a Town Hall 19 base")
    return out


HIDDEN = ("hidden_tesla",)  # besides traps: not to be seen in a screenshot


def visible(key: str) -> bool:
    """Can a scan see this piece? Not traps or Hidden Teslas: they're hidden in every screenshot."""
    return key not in HIDDEN and get_type(key).category != "trap"


FULL = {**{k: n for k, n in TH19_MAX.items() if visible(k)}, "wall": WALL_MAX}  # what a scan of a full base reads
FULL_BUILDINGS = sum(n for k, n in FULL.items() if k != "wall")
# More buildings missing than this isn't a few misses: a lower Town Hall (the scan leaves out what
# isn't on a TH19 base, such as cannons), or part of the base is out of the picture.
MANY_MISSING = 20


def missing(layout: Layout) -> Counter:
    """What a full Town Hall 19 base has and this layout doesn't: how many of each type, walls
    included. The bot's game accounts are full TH19 bases, so a build has these left over."""
    counts = Counter(b.type for b in layout.buildings)
    return Counter({k: n - counts[k] for k, n in FULL.items() if counts[k] < n})


def unplanned(layout: Layout | None, steps, filled=None, leftovers=None) -> Counter:
    """Pieces a build put in free space because its ``layout`` didn't have them, by type. A piece
    the layout has that missed its spot (``steps``: BuildReport.steps) and went in free space
    instead isn't one. ``filled``: what the fill put down; ``leftovers``: names of what saving put
    down. Empty without a layout: then there's no telling."""
    if layout is None or not layout.buildings:
        return Counter()
    lacking = missing(layout)
    lacking["mortar"] += lacking.pop("multi_mortar", 0)  # the game's tray calls it a Mortar too
    keys = {t.name: t.key for t in CATALOGUE.values()}
    down = Counter(f.type for f in filled or [] if f.status in ("placed", "misplaced", "corrected"))
    down.update(keys[name] for name in leftovers or [] if name in keys)
    down.subtract(Counter(s.type for s in steps if s.status in ("failed", "not_found")))
    return down & lacking


def buildings_in(counts: Counter) -> int:
    return sum(n for k, n in counts.items() if k != "wall")


def tally(counts: Counter) -> str:
    """``3 buildings, 6 walls``."""
    parts = [(buildings_in(counts), "building"), (counts["wall"], "wall")]
    return ", ".join(f"{n} {what}{'s' if n != 1 else ''}" for n, what in parts if n)


def warnings(layout: Layout) -> list[str]:
    """Counts a maxed Town Hall 19 base never has (usually a misread), and a missing Town Hall."""
    counts = Counter(b.type for b in layout.buildings)
    out = []
    for key, n in sorted(counts.items()):
        cap = WALL_MAX if key == "wall" else TH19_MAX.get(key)
        if cap is not None and n > cap:
            out.append(f"{n} × {get_type(key).name} (a maxed base has {cap})")
    if layout.buildings and not counts.get("town_hall"):
        out.append("no Town Hall")
    return out
