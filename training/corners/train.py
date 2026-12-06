"""Train the village-corner model (YOLO pose, 4 keypoints).

    pip install ultralytics
    python training/corners/export_dataset.py ...      # see training/README.md
    python training/corners/train.py --epochs 150

Then set CORNER_MODEL=training/corners/runs/corners/weights/best.pt in .env.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11s-pose.pt", help="base checkpoint, or your last best.pt to fine-tune")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--name", default="corners")
    args = p.parse_args()

    from ultralytics import YOLO

    YOLO(args.model).train(
        data=str(ROOT / "dataset.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        # The camera angle is fixed, so no rotation/shear/vertical flips. A
        # horizontal mirror is still a valid isometric view (left/right corners
        # swap, handled by flip_idx). Zoom and pan vary a lot between screenshots
        # and devices, so scale/translate are strong. Colour jitter is strong too:
        # sceneries differ mostly in colour and lighting.
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        scale=0.6,
        translate=0.2,
        hsv_h=0.1,
        hsv_s=0.6,
        hsv_v=0.4,
        mosaic=0.0,  # mosaics cut villages apart; corners need the whole rhombus
    )


if __name__ == "__main__":
    main()
