"""Train the building detector.

    pip install ultralytics
    python training/export_classes.py
    python training/train.py --epochs 100

Weights land in training/runs/detect/<name>/weights/best.pt. Point DETECTOR_MODEL
in .env at that file and the bot will start using it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_class_names() -> None:
    """Stop if dataset.yaml's class list isn't the catalogue's. The label files are written
    with catalogue indices (synth.py, prelabel.py), so a stale dataset.yaml trains every class
    under another's name (buildings_v10 learnt walls as firecracker_tower)."""
    import re
    import sys

    sys.path.insert(0, str(ROOT.parent))
    from basebot.catalogue import CLASS_NAMES

    text = (ROOT / "dataset.yaml").read_text(encoding="utf-8")
    names = [n for _, n in re.findall(r"^\s+(\d+):\s*(\S+)", text, re.M)]
    if names != CLASS_NAMES:
        raise SystemExit("training/dataset.yaml doesn't match basebot/catalogue.py: "
                         "run python training/export_classes.py first.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11s.pt", help="base checkpoint to fine-tune")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1280, help="large: buildings are small in full-base screenshots")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--name", default="buildings")
    p.add_argument("--workers", type=int, default=2,
                   help="data-loading processes; on Windows each loads its own PyTorch (~1 GB), so keep this low")
    p.add_argument("--mosaic", type=float, default=0.0,
                   help="mosaic packs 4 bases into one image (~300+ buildings): needs lots of GPU memory")
    args = p.parse_args()
    check_class_names()

    from ultralytics import YOLO

    YOLO(args.model).train(
        data=str(ROOT / "dataset.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        # Game art is rendered at a fixed angle: no flips (would mirror the isometric
        # view) and only mild colour jitter (levels differ by colour/detail).
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        hsv_h=0.005,
        hsv_s=0.2,
        hsv_v=0.2,
        mosaic=args.mosaic,
        workers=args.workers,
        max_det=600,  # a full base has ~100 buildings and ~325 walls
    )


if __name__ == "__main__":
    main()
