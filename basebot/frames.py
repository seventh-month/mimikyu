"""Load a screenshot, or pick the best early frame from a replay recording."""

from __future__ import annotations

import math
from contextlib import closing
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
FILE_TYPES = "a PNG, JPG, WEBP or BMP picture, or an MP4, MOV, M4V, WEBM, MKV or AVI screen recording"
WINDOW_S = 4.0  # a recording is looked at this many seconds at a time ...
LOOK_S = 60.0  # ... for at most this long, until the village is in view


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def load_image(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise _unreadable(path, "That file isn't a picture the bot can open (an iPhone HEIC photo or a PDF "
                                f"renamed, maybe?). Send {FILE_TYPES}.")
    return img


def _unreadable(path: str | Path, text: str) -> ValueError:
    """Shown to members, so it never names ``path`` (that's only in a traceback, as a note)."""
    e = ValueError(text)
    e.add_note(str(path))
    return e


def sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _fps(value: float) -> float:
    """A recording's frame rate, or 30 when it doesn't say anything sensible (phones' variable
    frame rate recordings can give 0, NaN or 90000)."""
    return value if math.isfinite(value) and 1 <= value <= 240 else 30.0


def replay_frames(path: str | Path, window_s: float = WINDOW_S, step_s: float = 0.25,
                  look_s: float = LOOK_S) -> Iterator[np.ndarray]:
    """The sharpest frame of each ``window_s`` seconds of a recording, for its first ``look_s``.

    The first seconds of a replay show the whole base before any troops are
    deployed, which is the cleanest view for detection. Early frames are often
    mid-transition (blurred/faded), so we take the sharpest one in the window.
    The later ones are for a recording that starts somewhere else (the battle log).
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise _unreadable(path, f"That file isn't a recording the bot can open. Send {FILE_TYPES}.")
        fps = _fps(cap.get(cv2.CAP_PROP_FPS))
        step = max(1, int(round(fps * step_s)))
        window = max(1, int(fps * window_s))
        found = False
        best, best_score = None, -1.0
        for idx in range(int(fps * look_s)):
            if idx and idx % window == 0 and best is not None:
                yield best
                best, best_score = None, -1.0
            if idx % step:
                if not cap.grab():  # skipped: not worth converting
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            found = True
            score = sharpness(frame)
            if score > best_score:
                best, best_score = frame, score
        if best is not None:
            yield best
        if not found:
            raise _unreadable(path, f"That recording has nothing in it the bot can read. Send {FILE_TYPES}.")
    finally:
        cap.release()


def best_replay_frame(path: str | Path, window_s: float = WINDOW_S, step_s: float = 0.25) -> np.ndarray:
    """The sharpest frame from the start of a replay (see ``replay_frames``)."""
    with closing(replay_frames(path, window_s, step_s, look_s=window_s)) as frames:
        return next(frames)


def load_frame(path: str | Path) -> np.ndarray:
    return best_replay_frame(path) if is_video(path) else load_image(path)
