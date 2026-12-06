"""Load a screenshot, or pick the best early frame from a replay recording."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def load_image(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"couldn't read image {path}")
    return img


def sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def best_replay_frame(path: str | Path, window_s: float = 4.0, step_s: float = 0.25) -> np.ndarray:
    """Return the sharpest frame from the start of a replay.

    The first seconds of a replay show the whole base before any troops are
    deployed, which is the cleanest view for detection. Early frames are often
    mid-transition (blurred/faded), so we take the sharpest one in the window.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"couldn't open video {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * step_s)))
        last = int(fps * window_s)
        best, best_score = None, -1.0
        idx = 0
        while idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                score = sharpness(frame)
                if score > best_score:
                    best, best_score = frame, score
            idx += 1
    finally:
        cap.release()
    if best is None:
        raise ValueError("video has no readable frames")
    return best


def load_frame(path: str | Path) -> np.ndarray:
    return best_replay_frame(path) if is_video(path) else load_image(path)
