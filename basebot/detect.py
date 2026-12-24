"""Building detectors.

A detector turns a screenshot + its grid into a list of buildings on tiles.

* ``YoloDetector`` runs a trained object-detection model (see training/README.md)
  and snaps each box to the grid using the building's footprint; ``basebot.placement``
  then picks a non-overlapping set, up to each type's TH19 count.
* ``GhostWallDetector`` reads the cyan wall outlines that appear in Village Edit
  Mode after opening a copied layout link. Fully deterministic, no model needed.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .catalogue import CATALOGUE, GRID_SIZE, get_type
from .grid import VillageGrid
from .layout import Building
from .placement import Candidate, place


class Detector(Protocol):
    def detect(self, image: np.ndarray, grid: VillageGrid) -> list[Building]: ...


def snap_box_float(grid: VillageGrid, box: tuple[float, float, float, float], type_key: str) -> tuple[float, float]:
    """Unrounded top-left tile of a box's footprint (see ``snap_box``)."""
    size = get_type(type_key).size
    x1, y1, x2, y2 = box
    gx, gy = grid.to_tile([((x1 + x2) / 2, y2)])[0]
    return float(gx - size), float(gy - size)


def snap_box(grid: VillageGrid, box: tuple[float, float, float, float], type_key: str) -> tuple[int, int]:
    """Snap an image bounding box (x1, y1, x2, y2) to a footprint's top-left tile.

    A building's footprint diamond touches the bottom of its bounding box (the
    sprite rises above the ground but never below it), so the bottom-centre of
    the box is the footprint's bottom corner, i.e. tile (x + size, y + size).
    """
    size = get_type(type_key).size
    fx, fy = snap_box_float(grid, box, type_key)
    clamp = GRID_SIZE - size
    return max(0, min(clamp, int(round(fx)))), max(0, min(clamp, int(round(fy))))


class YoloDetector:
    """Ultralytics YOLO model whose class names are catalogue keys, optionally suffixed with
    ``@<level>`` (e.g. ``x_bow@13``) if you train level-specific classes."""

    def __init__(self, model_path: str | Path, conf: float = 0.35, fill_conf: float = 0.05, imgsz: int = 1280):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install ultralytics to use a trained detector") from e
        self.model = YOLO(str(model_path))
        self._lock = threading.Lock()  # around predict: the bot scans in threads (asyncio.to_thread)
        self.conf = conf  # boxes at least this confident are trusted
        # Weaker boxes, down to this, only fill a type's slots the trusted ones left empty
        # (see basebot/placement.py). Set it equal to ``conf`` to turn filling off.
        self.fill_conf = min(fill_conf, conf)
        # Inference size. Zoomed-out screenshots have tiny walls (~14 px a tile at 1024);
        # 1280 finds far more of them and scores better on the validation set too.
        self.imgsz = imgsz

    def boxes(self, image: np.ndarray, conf: float | None = None) -> list[tuple[str, tuple[float, float, float, float], float]]:
        """Raw detections [(label, (x1, y1, x2, y2), confidence)]; labels may carry '@level'.

        ``conf`` defaults to the trusted threshold; pass ``self.fill_conf`` to get fill candidates too.
        """
        with self._lock:  # one model, scans in several threads: Ultralytics predict isn't thread-safe
            result = self.model.predict(image, conf=self.conf if conf is None else conf, imgsz=self.imgsz,
                                        max_det=800, verbose=False)[0]
        names = result.names
        return [(names[int(c)], tuple(b), float(p))
                for b, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())]

    def candidates(self, image: np.ndarray, grid: VillageGrid, boxes=None) -> list[Candidate]:
        out: list[Candidate] = []
        for label, box, conf in boxes if boxes is not None else self.boxes(image, self.fill_conf):
            key, _, level = label.partition("@")
            if key not in CATALOGUE:
                continue
            fx, fy = snap_box_float(grid, box, key)
            out.append(Candidate(type=key, fx=fx, fy=fy, level=int(level) if level else None, confidence=conf))
        return out

    def detect(self, image: np.ndarray, grid: VillageGrid, boxes=None) -> list[Building]:
        return place(self.candidates(image, grid, boxes), sure_conf=self.conf).buildings


class GhostWallDetector:
    """Find tiles outlined in cyan (wall placements shown in edit mode after opening a layout link)."""

    def __init__(self, min_edge: float = 0.5):
        self.min_edge = min_edge  # fraction of each of the 4 edges that must be cyan

    def detect(self, image: np.ndarray, grid: VillageGrid) -> list[Building]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(hsv, (78, 60, 140), (102, 255, 255))
        cyan = cv2.dilate(cyan, np.ones((3, 3), np.uint8))
        h, w = cyan.shape
        # Sample points along each of the four edges of a tile, slightly inset.
        # Every edge must be outlined: a non-wall tile next to two walls (common in
        # diagonal "staircase" walls) only has two cyan edges.
        ts = np.linspace(0.25, 0.75, 5)
        inset = 0.03  # outlines sit right on the tile boundary
        edges = np.array(
            [[(t, inset) for t in ts], [(t, 1 - inset) for t in ts], [(inset, t) for t in ts], [(1 - inset, t) for t in ts]]
        )  # (4 edges, 5 points, 2)
        tx, ty = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
        origins = np.stack([tx, ty], axis=-1).reshape(-1, 1, 1, 2)  # (tiles, 1, 1, 2)
        # Try small sub-tile shifts per tile so mild grid misalignment (or slight camera
        # perspective) doesn't drop walls near the corners; keep the best-scoring shift.
        best = np.zeros(len(origins))
        on_screen_all = np.ones(len(origins), dtype=bool)
        for dx in (-0.1, 0.0, 0.1):
            for dy in (-0.1, 0.0, 0.1):
                pts = grid.to_px((origins + edges + [dx, dy]).reshape(-1, 2)).reshape(len(origins), 4, -1, 2)
                inside = (pts[..., 0] >= 0) & (pts[..., 0] < w) & (pts[..., 1] >= 0) & (pts[..., 1] < h)
                on_screen_all &= inside.reshape(len(origins), -1).all(axis=1)
                xs = np.clip(pts[..., 0].astype(int), 0, w - 1)
                ys = np.clip(pts[..., 1].astype(int), 0, h - 1)
                edge_frac = (cyan[ys, xs] > 0).mean(axis=2)  # (tiles, 4)
                best = np.maximum(best, edge_frac.min(axis=1))
        keep = (best >= self.min_edge) & on_screen_all
        return [Building(type="wall", x=int(x), y=int(y)) for (x, y) in origins.reshape(-1, 2)[keep]]
