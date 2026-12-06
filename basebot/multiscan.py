"""Read several screenshots of one base together.

Each screenshot is read on its own (its own grid, its own candidates), then they're lined up
on the reference screenshot's tiles and their candidates merged before placing:

* **Lining up.** Each screenshot's grid is found separately, and can be a whole tile or more
  out from the reference's (a close-up's grid is fitted to its own buildings, so it can sit
  anywhere on the 44x44 grid). The shift is found by voting: every pair of same-type
  confident candidates, one from each screenshot, votes for the shift that puts them on the
  same tile; the true shift collects far more votes than any other.
* **Filling gaps.** The reference's own candidates are kept exactly as they are. The others
  only add what lands on tiles where the reference saw nothing at all (a building hidden
  behind a tall sprite, or too small to read zoomed out). Measured on hand-labelled bases,
  letting them also move, confirm or outvote the reference's sightings made the result
  worse than the reference alone: screenshots of one base make the same mistakes, and each
  grid sits a fraction of a tile differently. Of the additions, the same building seen in
  several screenshots (same type, within about half a tile) becomes one candidate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalogue import GRID_SIZE, get_type
from .placement import Candidate

SPAN = GRID_SIZE  # shifts searched: -SPAN..SPAN tiles each way
BUILDING_VOTE = 3.0  # a building pair is rarer than a wall pair, so it says more
WALL_VOTE = 1.0
MIN_VOTES = 8.0  # the best shift must collect at least this much
CLEAR_MARGIN = 1.5  # ... and this many times the best shift two or more tiles away
MIN_AGREEMENT = 0.3  # share of a screenshot's confident candidates that must land on the reference's
SAME = 0.6  # tiles: closer than this (each way), the same building


@dataclass
class Alignment:
    dx: int  # whole tiles
    dy: int
    votes: float
    runner_up: float
    agreement: float
    # The full shift, with the fraction of a tile by which the two grids sit apart (each is
    # found from its own screenshot): measured on the matched pairs. Without it, positions
    # near a tile boundary land on the wrong tile.
    sx: float = 0.0
    sy: float = 0.0


def _sure(cands: list[Candidate], sure_conf: float) -> list[Candidate]:
    return [c for c in cands if c.confidence is None or c.confidence >= sure_conf]


def align(ref: list[Candidate], other: list[Candidate], sure_conf: float) -> Alignment | None:
    """The whole-tile shift that puts ``other``'s candidates on ``ref``'s, or None if there's
    no clear one (too little in common, or more than one shift fits about as well)."""
    ref, other = _sure(ref, sure_conf), _sure(other, sure_conf)
    votes = np.zeros((2 * SPAN + 1, 2 * SPAN + 1))
    for t in {c.type for c in other}:
        a = np.array([(round(c.fx), round(c.fy)) for c in ref if c.type == t], dtype=int).reshape(-1, 2)
        b = np.array([(round(c.fx), round(c.fy)) for c in other if c.type == t], dtype=int).reshape(-1, 2)
        if not len(a) or not len(b):
            continue
        d = (a[:, None, :] - b[None, :, :]).reshape(-1, 2)
        d = d[(np.abs(d) <= SPAN).all(axis=1)]
        np.add.at(votes, (d[:, 0] + SPAN, d[:, 1] + SPAN), WALL_VOTE if t == "wall" else BUILDING_VOTE)
    bx, by = np.unravel_index(int(np.argmax(votes)), votes.shape)
    best = float(votes[bx, by])
    far = votes.copy()
    far[max(0, bx - 1): bx + 2, max(0, by - 1): by + 2] = 0  # neighbours share the best one's votes
    runner = float(far.max())
    if best < MIN_VOTES or best < CLEAR_MARGIN * runner:
        return None
    dx, dy = int(bx) - SPAN, int(by) - SPAN
    at = {(c.type, round(c.fx), round(c.fy)): c for c in ref}
    pairs = [(at[k], c) for c in other if (k := (c.type, round(c.fx) + dx, round(c.fy) + dy)) in at]
    agreement = len(pairs) / len(other) if other else 0.0
    if agreement < MIN_AGREEMENT:
        return None
    sx = float(np.median([r.fx - c.fx for r, c in pairs]))
    sy = float(np.median([r.fy - c.fy for r, c in pairs]))
    return Alignment(dx, dy, best, runner, agreement, sx, sy)


def _combine(confs: list[float]) -> float:
    # The highest, not a boost for agreeing: screenshots of one base make the same mistakes,
    # so two weak sightings of a false building aren't one strong one (measured: boosting
    # made merged scans worse than the overview alone).
    return max(confs)


def _conf(c: Candidate) -> float:
    return 1.0 if c.confidence is None else c.confidence


def _footprint(c: Candidate) -> tuple[int, int, int]:
    return round(c.fx), round(c.fy), get_type(c.type).size


def merge(shots: list[list[Candidate]], extra_min_conf: float = 0.0) -> tuple[list[Candidate], int]:
    """One candidate list from several screenshots' (already lined up; the reference's
    first): the reference's as they are, plus the others' on tiles it saw nothing on. Returns
    the list and how many additions there were (each may still lose out in ``place()``)."""
    ref = list(shots[0])
    if len(shots) == 1:
        return ref, 0
    seen = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    for c in ref:
        x, y, s = _footprint(c)
        seen[max(0, x): max(0, x + s), max(0, y): max(0, y + s)] = True

    def new(c: Candidate) -> bool:
        if _conf(c) < extra_min_conf:
            return False
        x, y, s = _footprint(c)
        return 0 <= x and 0 <= y and x + s <= GRID_SIZE and y + s <= GRID_SIZE and not seen[x: x + s, y: y + s].any()

    extra = _dedupe([[c for c in cands if new(c)] for cands in shots[1:]])
    return ref + extra, len(extra)


def _dedupe(shots: list[list[Candidate]]) -> list[Candidate]:
    """The same building seen in several screenshots (same type, within ``SAME`` tiles) as one
    candidate: where they agree, at the highest confidence. A screenshot's own duplicates are
    left for ``place()``, as with a single screenshot."""
    clusters: list[tuple[str, list[tuple[int, Candidate]]]] = []
    buckets: dict[tuple[str, int, int], list[int]] = {}
    tagged = [(i, c) for i, cands in enumerate(shots) for c in cands]
    for i, c in sorted(tagged, key=lambda ic: -_conf(ic[1])):
        rx, ry = round(c.fx), round(c.fy)
        best, best_d = None, None
        for x in (rx - 1, rx, rx + 1):
            for y in (ry - 1, ry, ry + 1):
                for k in buckets.get((c.type, x, y), ()):
                    members = clusters[k][1]
                    if any(j == i for j, _ in members):
                        continue  # one screenshot's duplicates stay apart, as with one screenshot
                    head = members[0][1]
                    ex, ey = abs(head.fx - c.fx), abs(head.fy - c.fy)
                    if ex < SAME and ey < SAME and (best_d is None or ex + ey < best_d):
                        best, best_d = k, ex + ey
        if best is None:
            best = len(clusters)
            clusters.append((c.type, []))
            buckets.setdefault((c.type, rx, ry), []).append(best)
        clusters[best][1].append((i, c))
    out = []
    for t, members in clusters:
        cands = [c for _, c in members]
        w = np.array([max(_conf(c), 1e-3) for c in cands])
        fx = float(np.average([c.fx for c in cands], weights=w))
        fy = float(np.average([c.fy for c in cands], weights=w))
        conf = None if any(c.confidence is None for c in cands) else _combine([c.confidence for c in cands])
        level = next((c.level for c in cands if c.level is not None), None)
        out.append(Candidate(type=t, fx=fx, fy=fy, level=level, confidence=conf))
    return out


def shifted(cands: list[Candidate], dx: float, dy: float) -> list[Candidate]:
    return [Candidate(type=c.type, fx=c.fx + dx, fy=c.fy + dy, level=c.level, confidence=c.confidence)
            for c in cands]
