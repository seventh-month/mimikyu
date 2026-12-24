"""Layout model and JSON format.

A layout is a list of buildings on the 44x44 grid. ``x``/``y`` are the
top-left tile of the building's footprint, with (0, 0) at the village's top
corner as seen in-game, x running down-right and y running down-left.

JSON shape::

    {"title": "Name #TAG", "buildings": [{"type": "x_bow", "level": 13, "x": 10, "y": 12}, ...]}

``level`` may be null when it is unknown (e.g. the detector only found the type).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .catalogue import CLASS_NAMES, GRID_SIZE, get_type


MAX_PIECES = 1500  # most pieces a layout sent to the bot may have: a full TH19 base is ~450


def _whole(value) -> int:
    """A tile position: a whole number (or text of one). ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("a piece's x and y must be whole numbers")
    try:
        return int(value)
    except (ValueError, OverflowError) as e:  # text, NaN, infinity
        raise ValueError("a piece's x and y must be whole numbers") from e


def _number(value, kind=float):
    """``value`` if it's a finite number, else None (a level or confidence that isn't known)."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return kind(value) if ok else None


@dataclass
class Building:
    type: str
    x: int
    y: int
    level: int | None = None
    confidence: float | None = None

    @property
    def size(self) -> int:
        return get_type(self.type).size


@dataclass
class Layout:
    buildings: list[Building] = field(default_factory=list)
    title: str = ""

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "buildings": [
                {k: v for k, v in asdict(b).items() if v is not None or k == "level"}
                for b in self.buildings
            ],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> "Layout":
        """ValueError (saying what's wrong) if ``data`` isn't shaped like a layout. A title that
        isn't text, or a level or confidence that isn't a number, counts as not given."""
        pieces = data.get("buildings", []) if isinstance(data, dict) else None
        if not isinstance(pieces, list):
            raise ValueError("it has no list of buildings")
        buildings = []
        for b in pieces:
            if not isinstance(b, dict) or not isinstance(b.get("type"), str) or "x" not in b or "y" not in b:
                raise ValueError("every piece needs a type, an x and a y")
            buildings.append(Building(type=b["type"], x=_whole(b["x"]), y=_whole(b["y"]),
                                      level=_number(b.get("level"), int), confidence=_number(b.get("confidence"))))
        title = data.get("title")
        return cls(title=title if isinstance(title, str) else "", buildings=buildings)

    @classmethod
    def from_json(cls, text: str) -> "Layout":
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> "Layout":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    # ---- geometry ------------------------------------------------------
    def occupancy(self) -> np.ndarray:
        """44x44 int grid: 0 = empty, otherwise 1 + index into CLASS_NAMES (-1 for unknown types)."""
        grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
        for b in self.buildings:
            code = CLASS_NAMES.index(b.type) + 1 if b.type in CLASS_NAMES else -1
            x0, y0 = max(b.x, 0), max(b.y, 0)
            x1, y1 = min(b.x + b.size, GRID_SIZE), min(b.y + b.size, GRID_SIZE)
            grid[y0:y1, x0:x1] = code
        return grid

    def overlaps(self) -> list[tuple[Building, Building]]:
        """Pairs of buildings whose footprints overlap (useful to flag bad detections)."""
        out = []
        for i, a in enumerate(self.buildings):
            for b in self.buildings[i + 1 :]:
                if a.x < b.x + b.size and b.x < a.x + a.size and a.y < b.y + b.size and b.y < a.y + a.size:
                    out.append((a, b))
        return out
