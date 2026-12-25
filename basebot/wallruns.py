"""Walls in straight runs, laid with the layout editor's wall arrows.

In Village Edit Mode a wall just put down, or one tapped, while the tray still holds walls of
its level, shows four big pulsing arrows, one along each grid direction except towards a
neighbour or into a one-tile gap (measured on MuMu, 1600x1200, fully zoomed out,
2026-12-21). Dragging one lays a straight line of walls from that wall towards the finger,
out of the tray, in one gesture, on past any wall in the way.
The line follows the finger (it shrinks again if the finger comes back), and its last wall is
left selected with the big arrows, so the next line can turn the corner from there. A wall
whose level is down to its last LOW_STOCK walls in the tray shows only the small green arrows
that move it. So a base's ~350 walls go down as a few dozen chains of drags instead of one
drop each.

This module only plans: which straight runs to lay, chained in what order (``plan_legs``), and
how far past the last wall to put the finger (``ArrowAim``). The builder
(``AutoBuilder.build_wall_runs``) does the dragging and checks each run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalogue import GRID_SIZE

Tile = tuple[int, int]

# Grid directions, by the arrow that goes that way. On screen: +x down-right, +y down-left,
# -x up-left, -y up-right.
AXES: dict[str, Tile] = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}

# Where to grab an arrow: this many tiles from the selected wall's centre, along its direction
# (the middle of the arrow's sprite; its tip is ~2.5 tiles out).
ARROW_GRAB = 1.55
# Where to look for the big arrow before grabbing it, in tiles out: past the reach of the small
# arrows that move a wall (they end ~1.5 tiles out; dragging one would move the wall instead),
# and inside the big arrow even when its pulse has it pulled in (its tip then ~2 tiles out).
ARROW_CHECKS = (1.7, 1.85, 2.0)

# How far short of the finger a run stops, in tiles, per direction: the finger goes this much
# past the last wall wanted. Measured 2026-12-21: +x exact twice; +y exact once, a tile short
# once; -y a tile short; -x two tiles short twice. Learnt further while building (ArrowAim).
ARROW_BIAS = {"+x": 0.0, "+y": 0.5, "-x": 2.0, "-y": 1.0}
# Drags under this many tiles past the grab go further out first, then come back to the aim.
SHORT_DRAG = 2.5
LEARN_MOST = 2.0  # a run this many tiles longer or shorter than expected says nothing about the aim
# The big arrows only show while the tray holds more than this many walls of the selected
# wall's level (trial builds, 2026-12-21: gone with 3 left of 25, and with 1 left of 212). Nor
# does one show towards a gap of a single tile.
LOW_STOCK = 3

# A run worth dropping a wall for and then dragging: shorter ones cost about the same as
# dropping each wall. Runs that go on from the last wall down only need the drag, so are worth
# it from MIN_LEG walls.
MIN_START = 3
MIN_LEG = 2


@dataclass
class Leg:
    """One arrow drag's worth of walls. ``anchor``: the wall to drag from (the last tile of the
    leg before), or None to drop ``tiles[0]`` from the tray first and drag on from it."""

    anchor: Tile | None
    direction: str
    tiles: list[Tile]


def _line(start: Tile, direction: str, n: int) -> list[Tile]:
    dx, dy = AXES[direction]
    return [(start[0] + k * dx, start[1] + k * dy) for k in range(n)]


def straight_segments(walls: set[Tile], min_len: int = MIN_LEG) -> tuple[list[list[Tile]], list[Tile]]:
    """Cover ``walls`` with straight lines, longest first: (lines of ``min_len`` or more, each
    in +x or +y order; walls left over)."""
    left = set(walls)
    segments: list[list[Tile]] = []
    while left:
        best: list[Tile] = []
        for x, y in sorted(left):
            for d in ("+x", "+y"):
                dx, dy = AXES[d]
                if (x - dx, y - dy) in left:
                    continue  # not the start of this line
                n = 0
                while (x + n * dx, y + n * dy) in left:
                    n += 1
                if n > len(best):
                    best = _line((x, y), d, n)
        if len(best) < min_len:
            break
        segments.append(best)
        left -= set(best)
    return segments, sorted(left)


def _reverse(direction: str) -> str:
    return ("-" if direction[0] == "+" else "+") + direction[1]


def plan_legs(walls: set[Tile], min_start: int = MIN_START,
              min_leg: int = MIN_LEG) -> tuple[list[Leg], list[Tile]]:
    """Legs that lay ``walls``, in order, and the walls left to drop one by one.

    Legs come in chains: a chain starts by dropping the first wall of a line (the longest line
    left, worth MIN_START walls or more) and dragging along it. Each next leg is one more drag
    from where the last one ended: a line that starts next to it along its own direction, or
    round a corner, a line whose end tile is next to it the other way (one drag lays that tile,
    or the last leg simply goes one further; the next lays the rest of the line). A line is
    started from whichever end lets the chain go on from the other."""
    segments, singles = straight_segments(walls, min_leg)
    remaining = list(range(len(segments)))

    def axis(seg: list[Tile]) -> str:
        return "+x" if seg[1][0] != seg[0][0] else "+y"

    def nexts(end: Tile, skip: int | None = None) -> list[tuple[tuple, int, list[Leg]]]:
        """Ways to go on from ``end``: (preference, line index, legs that lay that line)."""
        out = []
        for i in remaining:
            if i == skip:
                continue
            seg = segments[i]
            d = axis(seg)
            for tiles, run in ((seg, d), (seg[::-1], _reverse(d))):
                first = tiles[0]
                step = (first[0] - end[0], first[1] - end[1])
                if step == AXES[run]:  # straight on along the line
                    out.append(((1, len(tiles)), i, [Leg(end, run, list(tiles))]))
                elif step in AXES.values():  # round a corner: its end tile first, then the rest
                    turn = next(k for k, v in AXES.items() if v == step)
                    out.append(((0, len(tiles)), i, [Leg(end, turn, [first]), Leg(first, run, list(tiles[1:]))]))
        return out

    legs: list[Leg] = []

    def add(leg: Leg) -> None:
        last = legs[-1] if legs else None
        if last is not None and leg.anchor == last.tiles[-1] and leg.direction == last.direction:
            last.tiles += leg.tiles  # the same drag, just further
        else:
            legs.append(leg)

    while True:
        starts = sorted((i for i in remaining if len(segments[i]) >= min_start),
                        key=lambda i: (-len(segments[i]), segments[i][0]))
        if not starts:
            break
        i = starts[0]
        remaining.remove(i)
        seg, d = segments[i], axis(segments[i])
        if not nexts(seg[-1]) and nexts(seg[0]):  # end where the chain can go on
            seg, d = seg[::-1], _reverse(d)
        add(Leg(None, d, list(seg)))
        end = seg[-1]
        while cands := nexts(end):
            def score(c):
                pref, j, more = c
                return pref, bool(nexts(more[-1].tiles[-1], skip=j)), more[0].tiles[0]
            _, j, more = max(cands, key=score)
            remaining.remove(j)
            for leg in more:
                add(leg)
            end = more[-1].tiles[-1]
    for i in remaining:
        singles += segments[i]
    return legs, sorted(singles)


class ArrowAim:
    """How far past the last wall wanted to put the finger, per direction, learnt from runs.

    A run that ends ``got`` walls out when the finger was ``aimed`` tiles out says the bias is
    within half a tile of ``aimed - got``; the median of the latest of those, started from
    ARROW_BIAS, puts the finger as far from either neighbouring outcome as the readings allow."""

    def __init__(self, prior: dict[str, float] | None = None, keep: int = 7):
        self.keep = keep
        self.seen = {d: [float(v)] for d, v in (prior or ARROW_BIAS).items()}
        # Short drags go out and come back (see is_short), and the line shrinks back differently
        # from how it grows: they keep their own readings, used once there are any.
        self.short_seen: dict[str, list[float]] = {d: [] for d in self.seen}

    def bias(self, direction: str, short: bool = False) -> float:
        got = self.short_seen[direction] if short and self.short_seen[direction] else self.seen[direction]
        return float(np.median(got[-self.keep:]))

    def finger(self, direction: str, n: int) -> float:
        """Tiles from the selected wall's centre to put the finger for ``n`` more walls."""
        f = n + self.bias(direction)
        return n + self.bias(direction, short=True) if is_short(f) else f

    def learn(self, direction: str, aimed: float, got: int) -> None:
        if abs(aimed - got - self.bias(direction, is_short(aimed))) > LEARN_MOST:
            # Not how the arrow behaves: walls not seen (25 level 1 walls went down, 9 were
            # counted, and the next runs went up to 8 tiles too far, 2026-12-25), or none left.
            return
        (self.short_seen if is_short(aimed) else self.seen)[direction].append(aimed - got)


def is_short(aim: float) -> bool:
    """Is a drag to ``aim`` tiles too short for the game to take (it ignores ones under ~2 tiles
    along the arrow), so it has to go further out and come back?"""
    return aim - ARROW_GRAB < SHORT_DRAG


def on_grid(t: Tile) -> bool:
    return 0 <= t[0] < GRID_SIZE and 0 <= t[1] < GRID_SIZE
