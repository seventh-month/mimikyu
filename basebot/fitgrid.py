"""Find the village grid from detected buildings and walls (works on any scenery).

Every detection box's bottom-centre is a tile corner: the bottom corner of a wall's
tile or of a building's footprint, once what its type is always read off by is taken out
(``LEAN`` in basebot/detect.py). Those points all lie on one isometric lattice, so
fitting the lattice gives the tile size and the grid's position to a fraction of a
tile, whatever the ground looks like.

The lattice repeats every tile, so it can't tell which corner is tile (0, 0). That
whole-tile offset is where the fewest detections stick out of the 44x44 grid; if that
leaves room, a rough grid (the lawn reader's) decides, or else the grid is centred.
"""

from __future__ import annotations

import numpy as np

from .catalogue import GRID_SIZE, get_type
from .detect import LEAN
from .grid import ISO_ASPECT, GridNotFound, VillageGrid

MIN_POINTS = 25
PLACE_MIN_BUILDINGS = 30  # with at least this many buildings, they alone decide where the grid goes
MIN_SCORE = 0.9  # lattice fit quality, 0..2 (2 = every point exactly on a tile corner)


def _lattice(px: np.ndarray, py: np.ndarray, tw: float, lean=(0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Grid coordinates (up to a constant) of pixel points for tile width tw: +1 in a is one
    tile along +x (down-right), +1 in b one tile along +y (down-left). ``lean``: what the points
    are off by, in tiles (one number for all or one each, for x and for y)."""
    h = tw * ISO_ASPECT
    return px / tw + py / h - lean[0], py / h - px / tw - lean[1]


def _coherence(v: np.ndarray, w: np.ndarray) -> complex:
    return complex(np.sum(w * np.exp(2j * np.pi * v)) / np.sum(w))


def fit_lattice(points: np.ndarray, weights: np.ndarray, tw_guess: float,
                lean=(0.0, 0.0)) -> tuple[float, float, float, float]:
    """(tile width, phase a, phase b, score) of the lattice that best explains the points
    (``lean``: see ``_lattice``).

    Searches tile widths within -25%..+30% of the guess, which excludes the half- and
    double-size lattices that also fit.
    """
    px, py = points[:, 0], points[:, 1]
    best = (0.0, tw_guess)
    for tw in np.linspace(tw_guess * 0.75, tw_guess * 1.3, 400):
        a, b = _lattice(px, py, tw, lean)
        score = abs(_coherence(a, weights)) + abs(_coherence(b, weights))
        if score > best[0]:
            best = (score, tw)
    score, tw = best
    for step in (tw * 0.002, tw * 0.0005):  # polish
        for t in np.arange(tw - 10 * step, tw + 10 * step, step):
            a, b = _lattice(px, py, t, lean)
            s = abs(_coherence(a, weights)) + abs(_coherence(b, weights))
            if s > score:
                score, tw = s, t
    a, b = _lattice(px, py, tw, lean)
    pa = np.angle(_coherence(a, weights)) / (2 * np.pi)
    pb = np.angle(_coherence(b, weights)) / (2 * np.pi)
    return float(tw), float(pa), float(pb), float(score)


# A rough grid whose tile size is further than this from the detections' own estimate is ignored.
HINT_MAX_SCALE_ERROR = 0.3


def _grid_at(tw: float, a_top: float, b_top: float) -> VillageGrid:
    h = tw * ISO_ASPECT
    top = np.array([(a_top - b_top) * tw / 2, (a_top + b_top) * h / 2])
    ex, ey = np.array([tw / 2, h / 2]), np.array([-tw / 2, h / 2])
    return VillageGrid(
        top=tuple(top), right=tuple(top + GRID_SIZE * ex),
        bottom=tuple(top + GRID_SIZE * (ex + ey)), left=tuple(top + GRID_SIZE * ey),
    )


def place_axis(v: np.ndarray, sizes: np.ndarray, phase: float = 0.0, hint: float | None = None) -> float:
    """Where the grid's top corner goes along one axis, for footprints whose far corners are at
    ``v``: on the lattice (phase + whole number), where the fewest footprints stick out of 0..44,
    and of those places the one closest to the hint (or that centres them best)."""
    if len(v) > 40:  # ignore the odd stray detection outside the base
        lo_v, hi_v = np.percentile(v, [1, 99])
        keep = (v >= lo_v) & (v <= hi_v)
        v, sizes = v[keep], sizes[keep]
    far, near = v - GRID_SIZE, v - sizes  # a footprint is inside if the top corner is between its two
    # A base as wide as the village leaves no room at all, and a misread box or two then put the
    # farthest far a tile or more above the nearest near. Halfway between those two is a guess, and
    # a misread lawn's place worse: whole bases were read 1 to 11 tiles off. So count.
    lo, hi = sorted((float(far.max()), float(near.min())))
    want = min(max((lo + hi) / 2 if hint is None else hint, lo), hi)
    spots = phase + np.arange(np.floor(lo - phase), np.ceil(hi - phase) + 1)
    outside = [int(np.sum((far - s > 0.5) | (near - s < -0.5))) for s in spots]
    return float(min(zip(outside, np.abs(spots - want), spots))[2])


def grid_from_boxes(boxes: list[tuple[str, tuple[float, float, float, float], float]],
                    hint: VillageGrid | None = None, min_conf: float = 0.4,
                    min_score: float = MIN_SCORE, min_points: int = MIN_POINTS,
                    both_guesses: bool = False, info: dict | None = None) -> VillageGrid:
    """Grid from detections [(type, (x1, y1, x2, y2), confidence)], optionally a rough grid.

    ``both_guesses``: judge the tile size from the buildings' widths and from the walls'
    separately and keep the better fit (close-ups, where sprites can look narrower than their
    footprint and the buildings' guess alone misses the true size).

    ``info``: if given, ``info["hint_used"]`` says whether the rough grid placed it (else the
    detections were centred in the room they leave, a guess when part of the base is cut off).

    Raises GridNotFound if there are too few detections or they don't line up (lattice fit
    below min_score).
    """
    sel = [(k, b, c) for k, b, c in boxes if c >= min_conf]
    if len(sel) < min_points:
        raise GridNotFound(f"only {len(sel)} confident detections, too few to find the grid from")
    pts = np.array([((b[0] + b[2]) / 2, b[3]) for _, b, _ in sel], dtype=np.float64)
    sizes = np.array([get_type(k).size for k, _, _ in sel], dtype=np.float64)
    # walls sit exactly on their tile; big sprites' bottoms are a little less exact
    w = np.array([c * (1.0 if k == "wall" else 0.6) for k, _, c in sel])

    # a sprite is roughly as wide as its footprint
    widths = [(b[2] - b[0]) / get_type(k).size for k, b, _ in sel if get_type(k).size >= 2]
    if len(widths) >= 5:
        tw_guess = float(np.median(widths)) * 0.9
    else:  # walls only (e.g. an edit-mode walls shot): a wall box is ~0.6 tile wide
        wall_w = [b[2] - b[0] for k, b, _ in sel if k == "wall"]
        if not wall_w:
            raise GridNotFound("no buildings or walls to judge the tile size from")
        tw_guess = float(np.median(wall_w)) / 0.62
    guesses = [tw_guess]
    if hint is not None:
        # The classic-lawn reader can lock onto the wrong scale on other sceneries (e.g. the Greek
        # checkerboard lawn reads at about half the tile size): only trust a hint that agrees.
        # It can still be a quarter out, too far for the search to get from there to the right
        # size, so the detections' own guess is tried as well.
        if abs(hint.tile_width_px / tw_guess - 1) <= HINT_MAX_SCALE_ERROR:
            guesses.append(hint.tile_width_px)
        else:
            hint = None
    wall_w = [b[2] - b[0] for k, b, _ in sel if k == "wall"]
    if both_guesses and wall_w and hint is None:
        guesses.append(float(np.median(wall_w)) / 0.62)
    lean = np.array([LEAN.get(k, (0.0, 0.0)) for k, _, _ in sel]).T
    tw, pa, pb, score = max((fit_lattice(pts, w, g, lean) for g in guesses), key=lambda fit: fit[3])
    if score < min_score:
        raise GridNotFound(f"detections don't line up on a tile grid (fit {score:.2f} of 2)")

    a, b = _lattice(pts[:, 0], pts[:, 1], tw, lean)
    ha = hb = None
    if hint is not None:
        ha, hb = _lattice(np.array([hint.top[0]]), np.array([hint.top[1]]), tw)
        ha, hb = float(ha[0]), float(hb[0])
    # bottom corner of a footprint sits at grid coordinate (x + size, y + size).
    # Stray false detections outside the base are nearly always walls (in rocks, dirt), so place
    # the grid by the buildings when there are enough of them.
    keep = np.array([k != "wall" for k, _, _ in sel]) if sum(k != "wall" for k, _, _ in sel) >= PLACE_MIN_BUILDINGS \
        else np.ones(len(sel), bool)
    a_top = place_axis(a[keep], sizes[keep], pa, ha)
    b_top = place_axis(b[keep], sizes[keep], pb, hb)
    if info is not None:
        info["hint_used"] = hint is not None
    return _grid_at(tw, a_top, b_top)
