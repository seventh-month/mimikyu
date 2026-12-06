"""Turn corner labels into a YOLO pose dataset.

    python training/corners/export_dataset.py LABELS.json [LABELS2.json ...] --images-from DIR [DIR ...]

LABELS.json maps image file names to corners:
    {"doomed.webp": {"top": [x, y], "right": [x, y], "bottom": [x, y], "left": [x, y]}, ...}

Writes training/corners/dataset/{images,labels}/{train,val} and dataset.yaml.
Images of the same base go into the same split, so validation measures how
well the model handles bases it hasn't seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent))

from basebot.corners import FLIP_IDX, KEYPOINTS  # noqa: E402


def label_line(corners: dict, width: int, height: int, pad: float = 0.02) -> str:
    """One YOLO pose line: class cx cy w h, then x y visibility for each keypoint (normalised)."""
    pts = np.array([corners[k] for k in KEYPOINTS], dtype=np.float64)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad  # small margin around the rhombus
    x0, x1 = max(0.0, x0 - px), min(width, x1 + px)
    y0, y1 = max(0.0, y0 - py), min(height, y1 + py)
    box = [(x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height]
    kps = []
    for x, y in pts:
        inside = 0 <= x < width and 0 <= y < height
        # visibility: 2 = visible, 1 = labelled but off-screen/hidden (still a valid target)
        kps += [min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0), 2 if inside else 1]
    return "0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in box + kps)


def base_group(name: str, labels_file: Path) -> str:
    # Screenshots listed in one labels file are assumed to show the same base.
    return labels_file.stem


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+", type=Path, help="one JSON per base (see module docstring)")
    p.add_argument("--images-from", nargs="+", type=Path, required=True, help="folders containing the images")
    p.add_argument("--val-share", type=float, default=0.2)
    p.add_argument("--out", type=Path, default=ROOT / "dataset")
    args = p.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)

    counts = {"train": 0, "val": 0}
    for lf in args.labels:
        labels = json.loads(lf.read_text())
        group = base_group("", lf)
        h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 1000 / 1000
        split = "val" if (h < args.val_share and len(args.labels) > 1) else "train"
        for name, corners in labels.items():
            src = next((d / name for d in args.images_from if (d / name).exists()), None)
            if src is None:
                print(f"skip {name}: image not found")
                continue
            img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
            hgt, wid = img.shape[:2]
            stem = f"{group}__{Path(name).stem}"
            cv2.imwrite(str(args.out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (args.out / "labels" / split / f"{stem}.txt").write_text(label_line(corners, wid, hgt) + "\n")
            counts[split] += 1

    yaml = "\n".join(
        [
            f"path: {args.out.as_posix()}",
            "train: images/train",
            "val: images/val" if counts["val"] else "val: images/train",
            "kpt_shape: [4, 3]",
            f"flip_idx: {FLIP_IDX}",
            "names:",
            "  0: village",
        ]
    )
    (ROOT / "dataset.yaml").write_text(yaml + "\n")
    print(f"exported {counts['train']} train / {counts['val']} val images to {args.out}")
    if not counts["val"]:
        print("note: only one base labelled, so validation reuses the training images. Add more bases.")


if __name__ == "__main__":
    main()
