"""Is a build still on the map, after the game was closed and opened again?

The game sometimes keeps an unsaved layout and sometimes doesn't, so the bot looks: the tiles with
something on them now are compared with those in the last picture from before (and with the build's
log, for what went down after that picture). Tiles, not pixels: the buildings are animated, and the
view is never in exactly the same place twice. Each picture is read against the empty lawn the
build started from. Nothing here touches the emulator.
"""
from __future__ import annotations

import cv2
import numpy as np

from .autobuild import camera_transform, tiles_changed, transformed
from .catalogue import GRID_SIZE, get_type
from .grid import VillageGrid

HERE = 0.5  # a piece is still there if this share of its tiles has something on it
NOISE = 0.05  # this share of the tiles may differ elsewhere (sprites overlapping, animations) ...
NOISE_TILES = 16  # ... or this many: one piece that was just going down when the game closed
RISE = 3  # tiles behind a piece that its sprite may cover


def grass_tiles(grid: VillageGrid, frame: np.ndarray) -> np.ndarray:
    """44x44 bool: tiles whose middle shows plain green grass (no building or wall on them)."""
    u = np.array([0.3, 0.5, 0.7])
    tx, ty, du, dv = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), u, u, indexing="ij")
    pts = grid.to_px(np.stack([tx + du, ty + dv], axis=-1).reshape(-1, 2)).reshape(GRID_SIZE, GRID_SIZE, 9, 2)
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    px = hsv[pts[..., 1].astype(int).clip(0, h - 1), pts[..., 0].astype(int).clip(0, w - 1)]
    green = (px[..., 0] >= 30) & (px[..., 0] <= 55) & (px[..., 1] >= 70) & (px[..., 2] >= 100)
    return green.mean(axis=2) >= 0.8


def filled_tiles(empty: np.ndarray, grid0: VillageGrid, frame: np.ndarray, tray_top: int) -> np.ndarray | None:
    """44x44 bool: tiles of ``frame`` with something on them. ``empty``: the empty lawn, with its
    grid. None if the two can't be lined up."""
    M = camera_transform(empty, frame, grid0, tray_top)
    if M is None:
        return None
    lawn = cv2.warpAffine(empty, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    grid = transformed(grid0, M)
    return tiles_changed(grid, lawn, frame, tray_top) & ~grass_tiles(grid, frame)


def still_there(now: np.ndarray, before: np.ndarray | None, done) -> bool:
    """Does the map (``now``, from filled_tiles) still hold the build? ``before``: the same from the
    last picture before the game closed, if there is one. ``done``: the pieces its log says went
    down (read_build_log). One missing wall behind another piece can't be seen, so it may be missed."""
    seen = before if before is not None else np.zeros((GRID_SIZE, GRID_SIZE), bool)
    pieces = np.zeros_like(seen)
    may = seen.copy()  # tiles that may have something on them
    gone = 0
    for key, _, _, (x, y) in done:
        size = get_type(key).size
        foot = np.zeros_like(seen)
        foot[max(0, x): x + size, max(0, y): y + size] = True
        pieces |= foot
        look = foot & seen
        if not look.any():  # it went down after the picture
            look = foot
            may[max(0, x - RISE): x + size, max(0, y - RISE): y + size] = True
        gone += now[look].mean() < HERE if look.any() else 0
    if gone > len(done) // 50:
        return False
    allowed = max(NOISE_TILES, NOISE * int((seen | pieces).sum()))
    return int((now & ~may).sum()) <= allowed and int((seen & ~pieces & ~now).sum()) <= allowed
