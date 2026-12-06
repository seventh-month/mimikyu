"""Copy corner labels from one screenshot to other screenshots of the SAME base.

The scenery changes but the base (walls, buildings) is identical, so the bot can
match the base between images and move the four corners across. Label one
screenshot by hand, then:

    python training/transfer_corners.py labels.json reference.webp other1.webp other2.webp ...

Each image's corners are added to labels.json. Always eyeball the overlays it writes to
out/transfer/ before training on them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from basebot.frames import load_image  # noqa: E402
from basebot.grid import VillageGrid  # noqa: E402

CORNERS = ("top", "right", "bottom", "left")


def _features(img: np.ndarray, sift, ignore_top: int):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    mask[:ignore_top, :] = 0  # skip banners/buttons along the top
    return sift.detectAndCompute(gray, mask)


def transfer(ref_img, ref_corners: dict, target_img, ignore_top: int = 170, min_inliers: int = 60):
    """Return (corners, inliers) for target_img, or raise if the base can't be matched."""
    sift = cv2.SIFT_create(8000)
    kr, dr = _features(ref_img, sift, ignore_top)
    kt, dt = _features(target_img, sift, int(ignore_top * target_img.shape[0] / ref_img.shape[0]))
    if dr is None or dt is None:
        raise ValueError("no features found")
    pairs = cv2.BFMatcher().knnMatch(dr, dt, k=2)
    good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < min_inliers:
        raise ValueError(f"only {len(good)} matches; is it the same base?")
    src = np.float32([kr[m.queryIdx].pt for m in good])
    dst = np.float32([kt[m.trainIdx].pt for m in good])
    # Camera is fixed-angle: only zoom + pan between screenshots (no rotation/shear).
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
    if M is None or int(inl.sum()) < min_inliers:
        raise ValueError("couldn't match the base reliably")
    pts = np.float32([ref_corners[c] for c in CORNERS]).reshape(-1, 1, 2)
    moved = cv2.transform(pts, M).reshape(-1, 2)
    return {c: [round(float(x), 1), round(float(y), 1)] for c, (x, y) in zip(CORNERS, moved)}, int(inl.sum())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("labels", help="JSON file: {image_name: {top|right|bottom|left: [x, y]}}")
    p.add_argument("reference", help="already-labelled screenshot")
    p.add_argument("targets", nargs="+")
    p.add_argument("--out", default="out/transfer")
    args = p.parse_args()

    labels_path = Path(args.labels)
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    ref_name = Path(args.reference).name
    if ref_name not in labels:
        raise SystemExit(f"{ref_name} has no corners in {labels_path}; label it first")
    ref = load_image(args.reference)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in args.targets:
        name = Path(t).name
        img = load_image(t)
        try:
            corners, inliers = transfer(ref, labels[ref_name], img)
        except ValueError as e:
            print(f"{name}: skipped ({e})")
            continue
        labels[name] = corners
        g = VillageGrid(*(tuple(corners[c]) for c in CORNERS))
        cv2.imwrite(str(out / (Path(name).stem + ".jpg")), g.draw(img, every=4))
        print(f"{name}: ok ({inliers} matching points)")
    labels_path.write_text(json.dumps(labels, indent=2))
    print(f"saved {labels_path}; check the overlays in {out}/")


if __name__ == "__main__":
    main()
