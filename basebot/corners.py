"""Village corner model: a YOLO pose model that predicts the 4 corners of the 44x44 grid.

Works on any scenery once it has seen that scenery in training (see
training/README.md, "Corner model"). Keypoint order: top, right, bottom, left.
The corners are the edge of the 44x44 *buildable* grid, not the outer map edge
(many sceneries draw a border about 3 tiles further out).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .grid import GridNotFound, VillageGrid

KEYPOINTS = ("top", "right", "bottom", "left")
# Horizontal flip swaps the left and right corners (used by training augmentation).
FLIP_IDX = [0, 3, 2, 1]


def grid_from_keypoints(kpts: np.ndarray, min_conf: float = 0.3) -> VillageGrid:
    """kpts: (4, 3) array of x, y, confidence in KEYPOINTS order.

    If one corner is unsure (e.g. hidden behind the UI), rebuild it from the
    other three: the grid is a parallelogram, so missing = a + c - b.
    """
    kpts = np.asarray(kpts, dtype=np.float64)
    pts = kpts[:, :2].copy()
    conf = kpts[:, 2] if kpts.shape[1] > 2 else np.ones(4)
    weak = np.where(conf < min_conf)[0]
    if len(weak) > 1:
        raise GridNotFound("corner model isn't confident about the village corners")
    if len(weak) == 1:
        i = int(weak[0])
        pts[i] = pts[(i - 1) % 4] + pts[(i + 1) % 4] - pts[(i + 2) % 4]
    return VillageGrid(*(tuple(p) for p in pts))


class CornerModel:
    def __init__(self, model_path: str | Path, conf: float = 0.25):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install ultralytics to use the corner model") from e
        self.model = YOLO(str(model_path))
        self._lock = threading.Lock()  # around predict: the bot scans in threads (asyncio.to_thread)
        self.conf = conf

    def predict(self, image: np.ndarray) -> VillageGrid:
        with self._lock:  # one model, scans in several threads: Ultralytics predict isn't thread-safe
            result = self.model.predict(image, conf=self.conf, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            raise GridNotFound("corner model found no village")
        best = int(np.argmax(result.boxes.conf.cpu().numpy()))
        kp = result.keypoints.data[best].cpu().numpy()  # (4, 3): x, y, conf
        return grid_from_keypoints(kp)
