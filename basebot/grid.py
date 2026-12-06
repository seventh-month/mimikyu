"""Find the 44x44 village grid in a screenshot and map between image pixels and tiles.

Two stages:

1. **Coarse**: the buildable lawn is a lighter, smoother green than the
   surrounding grass and trees. Segment it by colour + low texture and fit its
   two upper edges (the bottom is often hidden behind the UI tray or troops).
   This gives good directions but an imprecise extent.
2. **Refine**: the lawn has thin dark lines between tiles. Lock onto them:
   per line family find the exact angle, spacing and phase from the image
   spectrum, then pick the 44x44 window of tiles that actually show grid
   lines. That pins the grid to the real tile boundaries.

Tile space: (0, 0) at the top corner, x increases towards the right corner,
y increases towards the left corner; the bottom corner is (44, 44).
"""

from __future__ import annotations

from dataclasses import dataclass

import warnings

import cv2
import numpy as np

from .catalogue import GRID_SIZE


class GridNotFound(Exception):
    pass


@dataclass
class VillageGrid:
    top: tuple[float, float]
    right: tuple[float, float]
    bottom: tuple[float, float]
    left: tuple[float, float]

    def __post_init__(self) -> None:
        src = np.float32([self.top, self.right, self.bottom, self.left])
        dst = np.float32([[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]])
        self._to_tile = cv2.getPerspectiveTransform(src, dst)
        self._to_px = cv2.getPerspectiveTransform(dst, src)

    @property
    def tile_width_px(self) -> float:
        """Horizontal width of one tile's diamond in pixels."""
        return (self.right[0] - self.left[0]) / GRID_SIZE

    def to_tile(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._to_tile).reshape(-1, 2)

    def to_px(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._to_px).reshape(-1, 2)

    def draw(self, image: np.ndarray, every: int = 4) -> np.ndarray:
        """Overlay the detected grid (every Nth line, border in red) on a copy of the image."""
        out = image.copy()
        for i in range(0, GRID_SIZE + 1, every):
            a, b = self.to_px([(i, 0), (i, GRID_SIZE)])
            c, d = self.to_px([(0, i), (GRID_SIZE, i)])
            border = i in (0, GRID_SIZE)
            colour = (0, 0, 255) if border else (255, 255, 255)
            thick = 3 if border else 1
            cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), colour, thick, cv2.LINE_AA)
            cv2.line(out, tuple(map(int, c)), tuple(map(int, d)), colour, thick, cv2.LINE_AA)
        if every > 1:  # always draw the outer border
            cv2.polylines(out, [np.int32([self.top, self.right, self.bottom, self.left])], True, (0, 0, 255), 3, cv2.LINE_AA)
        return out


# ---------------------------------------------------------------------------
# Stage 1: coarse rhombus from the lawn outline
# ---------------------------------------------------------------------------


WORK_WIDTH = 750  # px; lawn colour/texture thresholds are tuned at this width


def _lawn_pixels(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Lawn-coloured, low-texture pixels at WORK_WIDTH (uint8 0/255), plus the scale factor used."""
    # Work at a fixed size so grass texture looks the same whatever the screenshot resolution.
    f = min(1.0, WORK_WIDTH / image.shape[1])
    small = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = (7, 7)
    mean = cv2.blur(gray, k)
    std = np.sqrt(np.maximum(cv2.blur(gray * gray, k) - mean * mean, 0))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((std < 16) & (h >= 20) & (h <= 45) & (s > 90) & (v > 120)).astype(np.uint8) * 255
    k_open = max(3, int(3 * small.shape[1] / WORK_WIDTH) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    return mask, f


def lawn_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of the largest lawn-coloured, low-texture region, holes filled."""
    mask, f = _lawn_pixels(image)
    k_close = max(5, int(15 * mask.shape[1] / WORK_WIDTH) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    if f < 1:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise GridNotFound("no lawn-coloured area found")
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == i).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


ISO_ASPECT = 0.751  # village height / width on screen
LAWN_BAND_TILES = 1.5
LAWN_MARGIN_TILES = 4.0  # the classic lawn runs this far past the 44x44 grid


def _rhombus_score(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, cx: float, cy: float, hw: float) -> float:
    """Lawn fraction just inside the rhombus edge minus lawn fraction just outside it."""
    d = np.abs(xs - cx) / hw + np.abs(ys - cy) / (hw * ISO_ASPECT)
    band = LAWN_BAND_TILES / 22
    inner = mask[(d > 1 - band) & (d <= 1)]
    outer = mask[(d > 1) & (d < 1 + band)]
    if inner.size < 50 or outer.size < 50:
        return -1.0
    # Area of the inner band if the whole diamond were on screen; favours diamonds that fit the view.
    full_band = 2 * hw * hw * ISO_ASPECT * (1 - (1 - band) ** 2)
    coverage = min(1.0, inner.size / full_band)
    return float(inner.mean() - outer.mean()) * coverage


def lawn_rhombus(image: np.ndarray, min_score: float = 0.25) -> VillageGrid:
    """Fit the village diamond (fixed isometric shape) to the edge of the lawn.

    For the classic scenery the lawn diamond *is* the 44x44 grid. Works in normal
    view and replays, where there are no tile lines to lock onto; buildings inside
    and stray lawn-coloured specks outside barely move the fit.
    """
    mask, f = _lawn_pixels(image)
    m = (mask > 0).astype(np.float32)
    H, W = m.shape

    # Coarse exhaustive search on a quarter-size mask.
    q = 4
    mq = cv2.resize(m, (W // q, H // q), interpolation=cv2.INTER_AREA)
    yq, xq = np.mgrid[0 : mq.shape[0], 0 : mq.shape[1]].astype(np.float32)
    best = (-2.0, 0.0, 0.0, 0.0)
    wq = mq.shape[1]
    for hw in np.linspace(0.2 * wq, 0.75 * wq, 14):
        for cx in np.linspace(0.15 * wq, 0.85 * wq, 18):
            for cy in np.linspace(0.15 * mq.shape[0], 0.85 * mq.shape[0], 14):
                sc = _rhombus_score(mq, xq, yq, cx, cy, hw)
                if sc > best[0]:
                    best = (sc, cx, cy, hw)
    _, cx, cy, hw = best
    cx, cy, hw = cx * q, cy * q, hw * q

    # Pattern-search refinement at full working size.
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    score = _rhombus_score(m, xs, ys, cx, cy, hw)
    step = hw * 0.04
    while step > 0.25:
        improved = False
        for dcx, dcy, dhw in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            cand = (cx + dcx * step, cy + dcy * step, hw + dhw * step)
            sc = _rhombus_score(m, xs, ys, *cand)
            if sc > score:
                score, (cx, cy, hw), improved = sc, cand, True
        if not improved:
            step /= 2
    if score < min_score:
        raise GridNotFound("no clear lawn edge found")
    hw *= 22 / (22 + LAWN_MARGIN_TILES)  # lawn edge -> grid edge
    hh = hw * ISO_ASPECT
    s = 1 / f
    return VillageGrid(
        top=(cx * s, (cy - hh) * s),
        right=((cx + hw) * s, cy * s),
        bottom=(cx * s, (cy + hh) * s),
        left=((cx - hw) * s, cy * s),
    )


def _fit_line(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Robust y = m*x + c fit."""
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    m = vy / vx
    return float(m), float(y0 - m * x0)


def coarse_grid(image: np.ndarray) -> VillageGrid:
    """Rough rhombus from the lawn outline: good directions and centre, imprecise extent."""
    mask = lawn_mask(image)
    cols = np.where(mask.any(axis=0))[0]
    if len(cols) < 50:
        raise GridNotFound("lawn area too small")
    x_min, x_max = int(cols[0]), int(cols[-1])
    if x_max - x_min < image.shape[1] * 0.25:
        raise GridNotFound("lawn area too small; zoom out so the whole village is visible")

    # Upper outline: first lawn pixel in each column.
    xs = np.arange(x_min, x_max + 1)
    top_y = mask[:, xs].argmax(axis=0).astype(np.float32)
    apex = xs[int(np.argmin(top_y))]

    # Fit each upper edge on its middle 70% (corners are rounded by morphology).
    def edge(lo: int, hi: int) -> tuple[float, float]:
        span = hi - lo
        sel = (xs >= lo + 0.15 * span) & (xs <= hi - 0.15 * span)
        if sel.sum() < 20:
            raise GridNotFound("village edge not visible")
        return _fit_line(xs[sel], top_y[sel])

    m1, c1 = edge(x_min, apex)  # top-left edge (m < 0)
    m2, c2 = edge(apex, x_max)  # top-right edge (m > 0)
    if not (m1 < -0.3 and m2 > 0.3):
        raise GridNotFound("village edges don't look isometric")

    tx = (c2 - c1) / (m1 - m2)
    top = (tx, m1 * tx + c1)
    left = (float(x_min), m1 * x_min + c1)
    right = (float(x_max), m2 * x_max + c2)
    bottom = (left[0] + right[0] - top[0], left[1] + right[1] - top[1])
    return VillageGrid(top=top, right=right, bottom=bottom, left=left)


# ---------------------------------------------------------------------------
# Stage 2: lock onto the lawn's own tile lines
# ---------------------------------------------------------------------------


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample img at pts[..., (x, y)]; NaN outside the image. pts must be (rows, cols, 2)."""
    return cv2.remap(
        img,
        np.ascontiguousarray(pts[..., 0], dtype=np.float32),
        np.ascontiguousarray(pts[..., 1], dtype=np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=np.nan,
    )


def _sample_any(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    # remap needs both dims < 32767: lay points out as a (rows, 1024) image.
    n = len(flat)
    cols = 1024
    rows = (n + cols - 1) // cols
    padded = np.full((rows * cols, 2), -1e6, dtype=np.float64)
    padded[:n] = flat
    out = _sample(img, padded.reshape(rows, cols, 2)).ravel()[:n]
    return out.reshape(shape)


def _line_profile(hp: np.ndarray, theta: float, centre: np.ndarray, reach: float):
    """Mean high-pass intensity along lines at angle theta, as a function of normal offset."""
    d = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-d[1], d[0]])
    s = np.arange(-reach, reach, 0.25)
    t = np.linspace(-reach / 2, reach / 2, 200)
    pts = centre + s[:, None, None] * n + t[None, :, None] * d
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.nanmean(_sample(hp, pts), axis=1)
    return s, prof


def _spectral_peak(prof: np.ndarray, step: float, min_p: float, max_p: float, harmonics: int = 1) -> tuple[float, float]:
    """Strongest period in [min_p, max_p]. With harmonics > 1, score each period by the
    sum of its first N harmonics: thin lines have strong harmonics, so this finds the
    true line spacing rather than a texture peak that happens to be tall."""
    prof = np.nan_to_num(prof - np.nanmean(prof))
    n = len(prof)
    spec = np.abs(np.fft.rfft(prof * np.hanning(n), n=n * 8))
    df = 1.0 / (n * 8 * step)
    if harmonics == 1:
        f = np.fft.rfftfreq(n * 8, step)
        sel = (f > 1 / max_p) & (f < 1 / min_p)
        i = int(np.argmax(np.where(sel, spec, 0)))
        return float(spec[i]), float(1 / f[i])

    def peak(freq: float) -> float:
        i = int(round(freq / df))
        return float(spec[max(0, i - 3) : i + 4].max()) if i < len(spec) else 0.0

    periods = np.arange(min_p, max_p, 0.02)
    scores = np.array([sum(peak(k / p) for k in range(1, harmonics + 1)) for p in periods])
    i = int(np.argmax(scores))
    # Polish on the fundamental bin for sub-sample precision.
    p0 = periods[i]
    _, fine = _spectral_peak(prof, step, p0 * 0.97, p0 * 1.03)
    return float(scores[i]), fine


def _refine_family(hp, theta0, centre, reach, approx_spacing, angle_range=4.0):
    """Best angle, line spacing and line phase for one family of parallel grid lines."""
    lo, hi = approx_spacing * 0.8, approx_spacing * 1.25
    best = None
    for dth in np.radians(np.arange(-angle_range, angle_range + 0.01, 0.1)):
        s, prof = _line_profile(hp, theta0 + dth, centre, reach)
        power, spacing = _spectral_peak(prof, 0.25, lo, hi)
        if best is None or power > best[0]:
            best = (power, theta0 + dth, spacing, s, prof)
    _, theta, spacing, s, prof = best
    # Phase: offset where the dark lines sit = minimum mean profile along a comb.
    prof = np.nan_to_num(prof - np.nanmean(prof))
    k = np.arange(-int(reach / spacing) + 1, int(reach / spacing) - 1)
    phases = np.arange(0, spacing, 0.25)
    scores = [prof[np.clip(((ph + k * spacing) - s[0]) / 0.25, 0, len(s) - 1).astype(int)].mean() for ph in phases]
    phase = float(phases[int(np.argmin(scores))])
    return theta, spacing, phase


# Isometric angles of the two grid-line families. The Clash camera is fixed, so
# these are the same for every scenery and device (only zoom/position change).
ISO_ANGLE_V = np.radians(36.8)   # lines running towards the right corner
ISO_ANGLE_U = np.radians(143.2)  # lines running towards the left corner


def _highpass(image: np.ndarray, normalise: bool = False) -> np.ndarray:
    """Thin-line response: dark grid lines come out strongly negative.

    With ``normalise`` the response is divided by the local contrast, so faint
    lines on a dark, pale or low-contrast scenery score like crisp ones on the
    classic lawn. Scaled so the classic lawn keeps roughly its original range.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 2.5)
    if normalise:
        local = cv2.GaussianBlur(np.abs(hp), (0, 0), 8)
        hp = hp / (local + 0.5) * 5.0
    return hp


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    """Fill enclosed holes in a small boolean map (tile space)."""
    m = binary.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    pad = np.pad(m, 1)
    flood = pad.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = (flood == 0)[1:-1, 1:-1]
    return (m > 0) | holes


def _fit_lattice(image, hp, th_v0, th_u0, centre, reach, approx_spacing, hint=None, angle_range=4.0):
    """Lock onto the grid lines and pick the 44x44 window of tiles that shows them.

    Scenery-independent: uses only the thin dark lines between tiles, never colour.
    ``hint`` (a coarse top corner) limits the window search; without it the whole
    image is searched.
    """
    th_v, sp_v, ph_v = _refine_family(hp, th_v0, centre, reach, approx_spacing, angle_range)
    th_u, sp_u, ph_u = _refine_family(hp, th_u0, centre, reach, approx_spacing, angle_range)

    v = np.array([np.cos(th_v), np.sin(th_v)])  # tile-x direction
    u = np.array([np.cos(th_u), np.sin(th_u)])  # tile-y direction
    n_v = np.array([-v[1], v[0]])  # normal of lines running along v
    n_u = np.array([-u[1], u[0]])
    # One tile step along u crosses one spacing of the v-lines, and vice versa.
    eu = u * sp_v / abs(n_v @ u)
    ev = v * sp_u / abs(n_u @ v)
    # A lattice node lies on both a v-line and a u-line.
    node = np.linalg.solve(np.array([n_v, n_u]), np.array([n_v @ centre + ph_v, n_u @ centre + ph_u]))
    to_lattice = np.linalg.inv(np.stack([ev, eu], axis=1))

    if hint is not None:
        a0, b0 = to_lattice @ (np.asarray(hint) - node)
        ia = np.floor(a0) + np.arange(-12, GRID_SIZE + 12)
        ib = np.floor(b0) + np.arange(-12, GRID_SIZE + 12)
    else:
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        ab = (to_lattice @ (corners - node).T).T
        ia = np.arange(np.floor(ab[:, 0].min()) - GRID_SIZE // 2, np.ceil(ab[:, 0].max()) + GRID_SIZE // 2)
        ib = np.arange(np.floor(ab[:, 1].min()) - GRID_SIZE // 2, np.ceil(ab[:, 1].max()) + GRID_SIZE // 2)
    A, B = np.meshgrid(ia, ib, indexing="ij")

    def at(fa, fb):
        return node + np.asarray(fa)[..., None] * ev + np.asarray(fb)[..., None] * eu

    # A tile counts as "gridded" when ALL FOUR of its edges show a thin dark line
    # (darker than just either side of it). Scenery texture (grass, sand, snow,
    # trees) almost never does that on all four sides; open buildable ground does,
    # whatever its colour. Measured on the sample: ~30% of lawn tiles pass vs ~2%
    # of scenery tiles (the rest of the lawn is covered or has faint lines).
    ts = (0.2, 0.35, 0.5, 0.65, 0.8)

    def edge_contrast(on_a: bool, offset: float) -> np.ndarray:
        if on_a:
            on = [at(A + offset, B + t) for t in ts]
            off = [at(A + offset + d, B + t) for t in ts for d in (-0.15, 0.15)]
        else:
            on = [at(A + t, B + offset) for t in ts]
            off = [at(A + t, B + offset + d) for t in ts for d in (-0.15, 0.15)]
        return np.nanmean(_sample_any(hp, np.stack(off)), axis=0) - np.nanmean(_sample_any(hp, np.stack(on)), axis=0)

    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        contrast = np.stack([edge_contrast(True, 0), edge_contrast(True, 1), edge_contrast(False, 0), edge_contrast(False, 1)])
    offscreen = np.isnan(contrast).any(axis=0)
    gridded = (np.nan_to_num(contrast, nan=-1).min(axis=0) > 2.0) & ~offscreen
    if gridded.sum() < 20:
        raise GridNotFound("couldn't find the village's tile lines")

    # Learn THIS scenery's ground colour from the gridded tiles (they are almost all
    # buildable ground), instead of assuming the classic green lawn.
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    centres = at(A + 0.5, B + 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tile_lab = np.stack([_sample_any(lab[..., c], centres) for c in range(3)], axis=-1)
    ground = np.median(tile_lab[gridded], axis=0)
    dist = np.linalg.norm(np.nan_to_num(tile_lab - ground, nan=255.0), axis=-1)
    spread = np.median(dist[gridded])
    ground_like = dist < max(12.0, 3.0 * spread)
    # Buildings/walls inside the base aren't ground-coloured: fill holes in tile space.
    in_ground = _fill_holes(ground_like & ~offscreen)

    # +1: gridded (open buildable ground)   0: ground area without visible lines
    # (buildings, walls, faint lines) or off-screen   -1: anything else (scenery, UI).
    lawn = np.where(gridded, 1.0, np.where(in_ground, 0.0, -1.0))
    lawn[offscreen] = 0.0

    g = GRID_SIZE
    if lawn.shape[0] < g or lawn.shape[1] < g:
        raise GridNotFound("village is too small in the image")
    csum = np.pad(lawn.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    na, nb = lawn.shape[0] - g + 1, lawn.shape[1] - g + 1
    win = csum[g : g + na, g : g + nb] - csum[:na, g : g + nb] - csum[g : g + na, :nb] + csum[:na, :nb]
    oa, ob = np.unravel_index(int(np.argmax(win)), win.shape)
    if gridded[oa : oa + g, ob : ob + g].sum() < 0.08 * g * g:
        raise GridNotFound("couldn't find the village's tile lines")
    origin = at(ia[oa], ib[ob])
    return VillageGrid(
        top=tuple(origin),
        right=tuple(origin + g * ev),
        bottom=tuple(origin + g * ev + g * eu),
        left=tuple(origin + g * eu),
    )


def refine_grid(image: np.ndarray, coarse: VillageGrid) -> VillageGrid:
    """Snap a coarse grid estimate onto the lawn's actual tile lines."""
    top, right, left = (np.array(p, dtype=np.float64) for p in (coarse.top, coarse.right, coarse.left))
    return _fit_lattice(
        image,
        _highpass(image),
        float(np.arctan2(*(right - top)[::-1])),
        float(np.arctan2(*(left - top)[::-1])),
        centre=(left + right) / 2,
        reach=float(np.linalg.norm(right - left)) * 0.45,
        approx_spacing=coarse.tile_width_px * 0.6,  # perpendicular line spacing ~ 0.6 x diamond width
        hint=top,
    )


def line_grid(image: np.ndarray) -> VillageGrid:
    """Find the grid from its tile lines alone: no colour assumptions, works for any scenery."""
    hp = _highpass(image, normalise=True)
    h, w = image.shape[:2]
    centre = np.array([w / 2, h / 2])
    reach = min(w, h) * 0.4
    # Tile size depends on zoom/resolution: find the line spacing from the spectrum.
    # Thin lines produce strong harmonics (spacing/2, /3, ...) and the ground's
    # 2-tile checker adds a peak at 2x spacing, so pick the period whose first four
    # harmonics are strongest together (harmonic sum), not the single biggest peak.
    _, prof = _line_profile(hp, ISO_ANGLE_V, centre, reach)
    prof = np.nan_to_num(prof - np.nanmean(prof))
    n = len(prof)
    spec = np.abs(np.fft.rfft(prof * np.hanning(n), n=n * 8))
    df = 1.0 / (n * 8 * 0.25)

    def peak(freq: float) -> float:
        i = int(round(freq / df))
        return float(spec[max(0, i - 3) : i + 4].max()) if i < len(spec) else 0.0

    periods = np.arange(8.0, 80.0, 0.05)
    score = [sum(peak(k / p) for k in (1, 2, 3, 4)) for p in periods]
    spacing = float(periods[int(np.argmax(score))])
    # The camera angle is fixed, so only allow a small angle correction.
    return _fit_lattice(image, hp, ISO_ANGLE_V, ISO_ANGLE_U, centre, reach, spacing, angle_range=1.0)


def detect_grid(image: np.ndarray) -> VillageGrid:
    """Detect the 44x44 village grid in a BGR screenshot.

    Uses the colour-free tile-line search first (works for any scenery, zoom
    level and framing). If that can't find the lines, falls back to the
    classic-lawn colour route, and finally to fitting the lawn diamond's edge.
    """
    try:
        return line_grid(image)
    except GridNotFound:
        pass
    try:
        return refine_grid(image, coarse_grid(image))
    except GridNotFound:
        # Normal view / replays have no tile lines: fit the lawn diamond's edge instead.
        return lawn_rhombus(image)


# ---------------------------------------------------------------------------
# Edit mode on an empty layout: the lawn is a 44x44 checkerboard of tiles
# ---------------------------------------------------------------------------


def _fit_diamond(top, right, bottom, left, tol: float = 3.0):
    """Snap four measured lawn corners to a diamond with upright diagonals (top and bottom
    share x, left and right share y), which the lawn always is on screen.

    Something can cover a corner: on an empty layout the game's "Drag buildings from the
    inventory" hint sits right where the bottom corner is when the view isn't fully zoomed
    out, and that corner then comes out short and to one side, skewing the whole grid. Three
    corners fix the diamond, so if the four don't agree (by more than ``tol`` px), drop the
    one that fits worst and rebuild it from the other three."""
    names = ("top", "right", "bottom", "left")
    pts = dict(zip(names, (np.array(p, float) for p in (top, right, bottom, left))))
    # corner = (cx, cy) + (a, b) . offset; unknowns cx, cy, a (half width), b (half height)
    rows = {"top": ((1, 0, 0, 0), (0, 1, 0, -1)), "bottom": ((1, 0, 0, 0), (0, 1, 0, 1)),
            "left": ((1, 0, -1, 0), (0, 1, 0, 0)), "right": ((1, 0, 1, 0), (0, 1, 0, 0))}

    def fit(use):
        A = np.array([r for k in use for r in rows[k]], float)
        y = np.array([v for k in use for v in pts[k]], float)
        p, *_ = np.linalg.lstsq(A, y, rcond=None)
        rms = float(np.sqrt(np.mean((A @ p - y) ** 2)))
        return p, rms

    p, rms = fit(names)
    if rms > tol:
        p, rms = min((fit([k for k in names if k != drop]) for drop in names), key=lambda f: f[1])
    cx, cy, a, b = p
    return (cx, cy - b), (cx + a, cy), (cx, cy + b), (cx - a, cy)


def checker_grid(image: np.ndarray, tray_top: int | None = None) -> VillageGrid:
    """Grid of an empty layout in Village Edit Mode, where the lawn is a checkerboard of
    tiles (one square per tile) surrounded by a different border (path, sand, grass).

    Takes the green region at the screen centre, its four extreme points as the corners,
    and checks the result: the right shape, and 44 checker squares along an edge.
    """
    try:
        return _checker_grid(image, tray_top, _green_mask(image))
    except GridNotFound as first:
        # Sceneries whose grass round the lawn is green too (the forest one): the lawn's own
        # hue, taken from the screen centre, and its edges fitted as lines.
        try:
            return _checker_grid(image, tray_top, _lawn_hue_mask(image), fit_edges=True)
        except GridNotFound:
            raise first from None


def _green_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (30, 80, 90), (55, 255, 255))


def _lawn_hue_mask(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (9, 9), 0), cv2.COLOR_BGR2HSV)
    cy, cx = int(h * 0.47), w // 2
    hue = float(np.median(hsv[cy - 40: cy + 40, cx - 40: cx + 40, 0]))
    mask = (np.abs(hsv[..., 0].astype(np.float32) - hue) <= 1.5).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # the checker's darker squares


ISO_SLOPE = 0.752  # the village diamond's height / width (isometric view, same on every screen)


def _edge_fit(xs: np.ndarray, ys: np.ndarray):
    """Corners of the diamond whose four edges best bound these pixels: edges run along
    y ± ISO_SLOPE·x, placed at robust extremes (a few stray pixels don't move them)."""
    u, v = ys + ISO_SLOPE * xs, ys - ISO_SLOPE * xs
    u0, u1 = np.percentile(u, [0.3, 99.7])
    v0, v1 = np.percentile(v, [0.3, 99.7])

    def corner(a, b):  # where y + kx = a meets y - kx = b
        return (float((a - b) / (2 * ISO_SLOPE)), float((a + b) / 2))

    return corner(u0, v0), corner(u1, v0), corner(u1, v1), corner(u0, v1)  # top, right, bottom, left


def _checker_grid(image: np.ndarray, tray_top: int | None, green: np.ndarray,
                  fit_edges: bool = False) -> VillageGrid:
    h, w = image.shape[:2]
    if tray_top:
        green[tray_top:] = 0
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    cy, cx = int(h * 0.47), w // 2
    i = labels[cy, cx]
    if i == 0:
        raise GridNotFound("screen centre isn't lawn")
    ys, xs = np.nonzero(labels == i)
    if fit_edges:
        top, right, bottom, left = _edge_fit(xs.astype(np.float64), ys.astype(np.float64))
    else:
        top = (float(xs[ys == ys.min()].mean()), float(ys.min()))
        bottom = (float(xs[ys == ys.max()].mean()), float(ys.max()))
        left = (float(xs.min()), float(ys[xs == xs.min()].mean()))
        right = (float(xs.max()), float(ys[xs == xs.max()].mean()))
        top, right, bottom, left = _fit_diamond(top, right, bottom, left)
    width, height = right[0] - left[0], bottom[1] - top[1]
    if width < 0.3 * w or not (0.68 < height / width < 0.82):
        raise GridNotFound("lawn region isn't the village diamond")
    if abs(top[0] - bottom[0]) > 0.03 * width or abs(left[1] - right[1]) > 0.03 * height:
        raise GridNotFound("lawn region isn't symmetric (something covers a corner?)")

    # Count checker squares along the top-right edge, just inside it.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t, r = np.array(top), np.array(right)
    centre = (t + r + np.array(bottom) + np.array(left)) / 4
    pts = np.array([t + (r - t) * s + (centre - (t + r) / 2) * 0.06 for s in np.linspace(0.05, 0.95, 2000)])
    v = gray[pts[:, 1].astype(int).clip(0, h - 1), pts[:, 0].astype(int).clip(0, w - 1)]
    v = v - cv2.GaussianBlur(v.reshape(-1, 1), (1, 201), 0).ravel()
    spec = np.abs(np.fft.rfft(v - v.mean()))
    cycles = int(np.argmax(spec[5:]) + 5)
    tiles = 2 * cycles / 0.9
    if abs(tiles - GRID_SIZE) > 2.5:
        raise GridNotFound(f"lawn checkerboard has {tiles:.0f} squares per edge, not {GRID_SIZE}")
    return VillageGrid(top=top, right=right, bottom=bottom, left=left)
