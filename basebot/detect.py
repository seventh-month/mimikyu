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


# A Multi Mortar (a geared-up Mortar) mostly gets read as a plain one, with a faint Multi Mortar box
# on the same spot. Those are read down to this, only to tell which of a base's mortars it is.
MULTI_HINT_CONF = 0.01
# Tiles the model (buildings_v10) reads each type off by, always the same way: its picture isn't centred
# on its footprint. A scan takes it out: a Clan Castle or a Hero Hall, out by half a tile, would land on
# the next tile about as often as on its own. Measured against the walls, which read dead on: 37 finished
# builds, 142 other bases and the training labels agree. It comes from how those labels are drawn.
# (basebot/recheck.py has a table of its own: it lines a picture up by the buildings, not the walls.)
LEAN = {"air_defense": (0.02, -0.34), "air_sweeper": (0.32, 0.01), "army_camp": (0.10, -0.21),
        "barracks": (0.24, 0.01), "blacksmith": (0.14, -0.05), "bobs_hut": (0.17, -0.12),
        "bomb_tower": (0.03, -0.23), "builders_hut": (0.19, -0.11), "clan_castle": (0.42, -0.06),
        "dark_barracks": (0.16, -0.05), "dark_elixir_drill": (0.30, -0.10),
        "dark_elixir_storage": (0.16, -0.14), "dark_spell_factory": (0.16, -0.09),
        "elixir_collector": (0.13, -0.06), "elixir_storage": (0.23, -0.07), "firecracker_tower": (0.09, -0.24),
        "firespitter": (0.19, -0.07), "giga_bomb": (0.19, -0.08), "gold_mine": (0.14, -0.14),
        "gold_storage": (0.19, -0.07), "guardian_shrine": (0.22, -0.05), "helper_hut": (0.06, -0.20),
        "hero_banner": (0.13, -0.12), "hero_hall": (0.12, -0.54), "hidden_tesla": (-0.09, -0.40),
        "inferno_tower": (0.21, -0.11), "laboratory": (0.34, 0.08), "monolith": (0.07, -0.17),
        "mortar": (0.07, -0.21), "multi_archer_tower": (0.38, -0.06), "multi_gear_tower": (0.12, -0.17),
        "multi_mortar": (0.07, -0.21), "pet_house": (0.12, -0.09), "revenge_tower": (0.15, -0.07),
        "ricochet_cannon": (0.16, -0.14), "seasonal_defense": (0.31, -0.02), "spell_factory": (0.23, -0.01),
        "spell_tower": (0.20, -0.05), "spiky_tower": (-0.15, -0.20), "squad_barracks": (-0.06, -0.07),
        "super_wizard_tower": (0.10, -0.13), "town_hall": (0.31, -0.05), "wizard_tower": (0.17, -0.13),
        "workshop": (0.20, -0.12), "x_bow": (0.26, -0.04)}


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

    @property
    def weakest(self) -> float:
        """The confidence a scan reads boxes down to (see MULTI_HINT_CONF)."""
        return min(self.fill_conf, MULTI_HINT_CONF)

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
        """Every box down to ``fill_conf`` on the grid. ``boxes``: from ``self.boxes``, if already read."""
        if boxes is None:
            boxes = self.boxes(image, self.weakest)
        out: list[Candidate] = []
        multis: list[Candidate] = []
        for label, box, conf in boxes:
            key, _, level = label.partition("@")
            if key not in CATALOGUE or (conf < self.fill_conf and key != "multi_mortar"):
                continue
            fx, fy = snap_box_float(grid, box, key)
            lx, ly = LEAN.get(key, (0.0, 0.0))
            c = Candidate(type=key, fx=fx - lx, fy=fy - ly, level=int(level) if level else None, confidence=conf)
            if key == "multi_mortar":
                multis.append(c)
            if conf >= self.fill_conf:
                out.append(c)
        for c in out:
            if c.type == "mortar":
                c.multi = max((m.confidence for m in multis if abs(m.fx - c.fx) < 1 and abs(m.fy - c.fy) < 1), default=0.0)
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
