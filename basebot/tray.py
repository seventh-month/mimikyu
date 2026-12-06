"""The building inventory tray at the bottom of Village Edit Mode.

The tray is a row of light-blue cards, each with a building picture, an "xN" count
on top and "Level N" underneath. This module finds the cards in a screenshot and
says which building each one is by comparing its picture to labelled examples
(``data/tray_icons/<building_type>/*.png``), which ``autobuild calibrate`` collects.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .catalogue import CATALOGUE

ICONS_DIR = Path("data/tray_icons")
UNLABELLED = "_unlabelled"
IGNORE = "_ignore"  # cards the builder should never use (traps, decorations, ...)
SIG_SIZE = 48  # icons are compared at this size


def _card_blue(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (85, 40, 150), (112, 255, 255)) > 0


@dataclass
class Card:
    x0: int
    x1: int
    y0: int
    y1: int
    label: str | None = None
    score: float = 0.0

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def icon(self, frame: np.ndarray) -> np.ndarray:
        """The building picture without the count and level text (or the tray's scroll
        arrows, which sit over the edge of the first and last cards)."""
        w, h = self.x1 - self.x0, self.y1 - self.y0
        return frame[self.y0 + int(0.2 * h): self.y1 - int(0.22 * h), self.x0 + int(0.15 * w): self.x1 - int(0.15 * w)]


@dataclass
class Tray:
    y0: int
    y1: int
    cards: list[Card] = field(default_factory=list)

    @property
    def top(self) -> int:
        return self.y0


class TrayNotFound(Exception):
    pass


def find_tray(frame: np.ndarray) -> Tray:
    """Find the tray band and the fully visible cards in it."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = _card_blue(hsv)
    # Tray rows are card-blue across the whole width; water in the scenery (the lake right
    # above the tray in the forest scenery) is the same blue but only on one side.
    quarters = np.stack([q.mean(axis=1) for q in np.array_split(blue, 4, axis=1)], axis=1)
    rows = np.where(quarters.min(axis=1) > 0.2)[0]
    rows = rows[rows > h * 0.6]
    if len(rows) < h * 0.05:
        raise TrayNotFound("no inventory tray at the bottom of the screen; is Village Edit Mode open?")
    # The longest run of tray rows (ignores stray blue rows elsewhere). Big building pictures
    # can hide the blue across the middle of the cards, so bridge short breaks.
    breaks = np.where(np.diff(rows) > 0.06 * h)[0]
    runs = np.split(rows, breaks + 1)
    band = max(runs, key=len)
    y0, y1 = int(band[0]), int(band[-1])
    height = y1 - y0

    # Gaps between cards are the dark tray background, top to bottom.
    col = blue[y0 + 5: y1 - 5].mean(axis=0) < 0.08
    gaps: list[float] = []
    start = None
    for x, g in enumerate(np.append(col, False)):
        if g and start is None:
            start = x
        elif not g and start is not None:
            if x - start >= 5:
                gaps.append((start + x) / 2)
            start = None
    if len(gaps) < 2:
        raise TrayNotFound("could not find the gaps between inventory cards")

    # Cards repeat at a fixed pitch; icons occasionally make a fake gap, so fit the lattice.
    diffs = np.diff(gaps)
    good = diffs[(diffs > 0.85 * height) & (diffs < 1.4 * height)]
    if not len(good):
        raise TrayNotFound("inventory cards don't have a regular spacing")
    pitch = float(np.median(good))
    best_phase, best_n = gaps[0], -1
    for g in gaps:
        n = sum(abs(((o - g + pitch / 2) % pitch) - pitch / 2) < 0.08 * pitch for o in gaps)
        if n > best_n:
            best_phase, best_n = g, n
    lines = best_phase + pitch * np.arange(-int(best_phase / pitch) - 1, int((w - best_phase) / pitch) + 2)
    cards = [
        Card(int(a + 0.04 * pitch), int(b - 0.04 * pitch), y0, y1)
        for a, b in zip(lines[:-1], lines[1:])
        if a >= 0 and b <= w
    ]
    return Tray(y0, y1, cards)


def tray_dimmed(frame: np.ndarray) -> bool:
    """Is a popup covering the screen? The game halves the brightness of everything behind
    one (e.g. the hero picker that opens when a hero banner is put down), tray included, so
    the tray is missing as it is but found once the brightness is doubled back."""
    try:
        find_tray(frame)
        return False
    except TrayNotFound:
        pass
    try:
        find_tray(cv2.convertScaleAbs(frame, alpha=2.0))
        return True
    except TrayNotFound:
        return False


# ---------------------------------------------------------------------------
# Icon matching
# ---------------------------------------------------------------------------


def signature(icon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resized icon (float, zero-mean per channel) and a mask of non-card-background pixels."""
    small = cv2.resize(icon, (SIG_SIZE, SIG_SIZE), interpolation=cv2.INTER_AREA)
    mask = ~_card_blue(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    return small.astype(np.float32), mask


def similarity(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    """Normalised correlation over the pixels where either icon shows a building."""
    (ia, ma), (ib, mb) = a, b
    m = ma | mb
    if m.sum() < 30:
        return 0.0
    va, vb = ia[m], ib[m]
    va = va - va.mean(axis=0)
    vb = vb - vb.mean(axis=0)
    den = np.sqrt((va * va).sum() * (vb * vb).sum())
    shape = float((ma & mb).sum() / m.sum())  # silhouettes overlap
    return 0.0 if den == 0 else 0.7 * float((va * vb).sum() / den) + 0.3 * shape


class IconLibrary:
    def __init__(self, root: Path = ICONS_DIR, threshold: float = 0.6):
        self.root = Path(root)
        self.threshold = threshold
        self.entries: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = []
        if self.root.exists():
            for d in sorted(self.root.iterdir()):
                if not d.is_dir() or d.name == UNLABELLED:
                    continue
                if d.name not in CATALOGUE and d.name != IGNORE:
                    raise ValueError(f"{d}: folder name must be a building type from catalogue.py (or {IGNORE})")
                for p in sorted(d.glob("*.png")):
                    img = cv2.imread(str(p))
                    if img is not None:
                        self.entries.append((d.name, signature(img)))

    @property
    def labels(self) -> set[str]:
        return {k for k, _ in self.entries}

    def classify(self, icon: np.ndarray) -> tuple[str | None, float]:
        sig = signature(icon)
        best, score = None, 0.0
        for key, ref in self.entries:
            s = similarity(sig, ref)
            if s > score:
                best, score = key, s
        return (best, score) if score >= self.threshold else (None, score)

    def label_tray(self, frame: np.ndarray, tray: Tray) -> Tray:
        """Name every card. A picture identical to the pixel to one named before gets the same
        answer without comparing it again (between pieces most of the tray hasn't changed)."""
        cache = self.__dict__.setdefault("_cache", {})
        for c in tray.cards:
            icon = c.icon(frame)
            key = (icon.shape, hashlib.blake2b(np.ascontiguousarray(icon).tobytes(), digest_size=16).digest())
            if key not in cache:
                if len(cache) > 2000:
                    cache.clear()
                cache[key] = self.classify(icon)
            c.label, c.score = cache[key]
        return tray


def tray_changed(a: np.ndarray, b: np.ndarray, tray: Tray) -> bool:
    """Did the tray strip change between two screenshots (i.e. did it scroll)?"""
    sa, sb = a[tray.y0: tray.y1], b[tray.y0: tray.y1]
    if sa.shape != sb.shape:
        return True
    return float(np.mean(cv2.absdiff(sa, sb))) > 4.0
