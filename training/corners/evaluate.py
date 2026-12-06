"""Measure how accurately the grid is found, in tiles, on labelled screenshots.

    python training/corners/evaluate.py tests/fixtures/sceneries/corners.json --images tests/fixtures/sceneries
    python training/corners/evaluate.py ... --corners training/corners/runs/corners/weights/best.pt

Without --corners it evaluates the rule-based detector. Error is the worst
corner's distance from the label, in tiles: under 0.5 means buildings snap to
the right tile.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from basebot.catalogue import GRID_SIZE  # noqa: E402
from basebot.corners import KEYPOINTS  # noqa: E402
from basebot.frames import load_image  # noqa: E402
from basebot.grid import GridNotFound  # noqa: E402
from basebot.pipeline import Scanner  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", type=Path)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--corners", default=None, help="corner model weights")
    args = p.parse_args()

    scanner = Scanner.default(corner_model_path=args.corners)
    labels = json.loads(args.labels.read_text())
    errors = []
    for name, corners in sorted(labels.items()):
        truth = np.array([corners[k] for k in KEYPOINTS])
        tile_px = (truth[1, 0] - truth[3, 0]) / GRID_SIZE  # diamond width of one tile
        try:
            g = scanner.find_grid(load_image(args.images / name))
        except GridNotFound as e:
            print(f"{name:24s} not found ({e})")
            errors.append(np.inf)
            continue
        got = np.array([g.top, g.right, g.bottom, g.left])
        err = np.linalg.norm(got - truth, axis=1).max() / tile_px
        errors.append(err)
        print(f"{name:24s} worst corner off by {err:5.2f} tiles {'OK' if err < 0.5 else 'X'}")
    ok = sum(e < 0.5 for e in errors)
    print(f"\n{ok}/{len(errors)} within half a tile")


if __name__ == "__main__":
    main()
