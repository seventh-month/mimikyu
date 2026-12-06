"""Fake labelled bases for the building detector, made from cut-out buildings.

Instead of drawing boxes on hundreds of real screenshots, cut every building
out once and paste the cut-outs into thousands of random layouts. Each fake
base comes with its labels for free.

1. Screenshots (same zoom, camera not moved between them; Village Edit Mode is easiest):
     empty.png   : the layout cleared, nothing on the lawn
     placed.png  : one of each building placed on it, at least two empty tiles between buildings
   (several placed screenshots are fine if they all share the empty one; small camera moves are corrected)

2. Cut out the buildings and get a numbered picture:
     python training/synth/synth.py extract empty.png placed.png [placed2.png ...]
   -> training/synth/sprites/numbered.png   (every building with a number)
      training/synth/sprites/names.txt      (fill in: "1 town_hall", "2 x_bow (air)", ...)

3. Fill in names.txt with names from training/classes.txt. Anything after the name is a note
   (e.g. "(air mode)"). Leave a line blank or write "skip" to drop that cut-out.
   Walls are cut separately (training/synth/walls.py) and labelled as "wall".

4. Generate the fake bases (YOLO format, straight into training/dataset):
     python training/synth/synth.py generate --count 2000
   Backgrounds default to the empty screenshot(s). Add more empty lawns with --backgrounds.

Then train as usual: python training/train.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from basebot.catalogue import CATALOGUE, CLASS_NAMES, GRID_SIZE, TH19_MAX  # noqa: E402
from basebot.frames import load_image  # noqa: E402
from basebot.grid import VillageGrid, detect_grid  # noqa: E402
from walls import load_pieces, pieces_for, wall_layout  # noqa: E402

SPRITES = HERE / "sprites"
sys.path.insert(0, str(HERE))
WALL_PIECES = None  # {level: {(axis, conn): [Piece]}}, loaded by main() / tests
DATASET = ROOT / "training" / "dataset"

# Rough Town Hall 19 counts (how many of each a base has). Only buildings with a cut-out are used.
# TH19 has no plain cannons, archer towers or scattershots; the crafting station is the seasonal defense.
TH19_COUNTS = TH19_MAX


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------


def grid_for(image: np.ndarray, corners: dict | None = None) -> VillageGrid:
    if corners:
        return VillageGrid(*(tuple(corners[k]) for k in ("top", "right", "bottom", "left")))
    return detect_grid(image)


def find_blobs(empty: np.ndarray, placed: np.ndarray, grid: VillageGrid, threshold: int = 28):
    """Regions that changed between the two screenshots, standing on the village grid.

    Returns a list of (x1, y1, x2, y2, mask) with mask the full-size uint8 blob mask.
    """
    a = cv2.GaussianBlur(empty, (3, 3), 0).astype(np.int16)
    b = cv2.GaussianBlur(placed, (3, 3), 0).astype(np.int16)
    diff = np.abs(a - b).max(axis=2).astype(np.uint8)
    mask = (diff > threshold).astype(np.uint8) * 255
    tw = grid.tile_width_px
    k = max(3, int(tw * 0.15) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))

    mask = _fill_holes(mask)
    labels = _split_touching(placed, mask, tw)
    min_area = (tw * tw * 0.75 / 2) * 0.8  # most of one tile's diamond
    blobs = []
    for i in range(1, labels.max() + 1):
        m = (labels == i).astype(np.uint8) * 255
        ys, xs = np.nonzero(m)
        if len(xs) < min_area:
            continue
        x, y, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        # Must stand on the grid: the bottom-centre of the blob is inside the 44x44 diamond.
        gx, gy = grid.to_tile([((x + x2) / 2, y2)])[0]
        if not (-0.5 <= gx <= GRID_SIZE + 0.5 and -0.5 <= gy <= GRID_SIZE + 0.5):
            continue
        blobs.append((int(x), int(y), int(x2), int(y2), _fill_holes(m)))
    blobs.sort(key=lambda b: (b[1] + b[3], b[0]))
    return blobs


def _fill_holes(m: np.ndarray) -> np.ndarray:
    out = m.copy()
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


MAX_SINGLE_TILES = 4.6  # wider or taller than this (in tiles) and a blob is probably several buildings touching


def _split_touching(image: np.ndarray, mask: np.ndarray, tw: float) -> np.ndarray:
    """Label image of blobs, with blobs of several touching buildings split apart.

    Each building has a thick core; touching buildings join through thin necks. Cores
    (pixels well inside the mask) seed a watershed that divides the joined blob.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros(mask.shape, np.int32)
    nxt = 1
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        comp = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        if w <= MAX_SINGLE_TILES * tw and h <= MAX_SINGLE_TILES * tw:
            out[y : y + h, x : x + w][comp > 0] = nxt
            nxt += 1
            continue
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        nm, markers = cv2.connectedComponents((dist > 0.45 * tw).astype(np.uint8))
        if nm <= 2:
            out[y : y + h, x : x + w][comp > 0] = nxt
            nxt += 1
            continue
        markers = markers.astype(np.int32)
        markers[comp == 0] = nm  # background marker
        ws = cv2.watershed(np.ascontiguousarray(image[y : y + h, x : x + w]), markers)
        for k in range(1, nm):
            sel = (ws == k) & (comp > 0)
            if sel.any():
                out[y : y + h, x : x + w][sel] = nxt
                nxt += 1
    return out


def cut_sprite(placed: np.ndarray, blob, pad: int = 2) -> np.ndarray:
    """RGBA crop of one building with a soft-edged alpha."""
    x1, y1, x2, y2, m = blob
    h, w = m.shape
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    alpha = cv2.GaussianBlur(m[y1:y2, x1:x2], (3, 3), 0)
    return np.dstack([placed[y1:y2, x1:x2], alpha]), (x1, y1)


def align(empty: np.ndarray, placed: np.ndarray) -> np.ndarray:
    """2x3 similarity transform (zoom + pan) taking empty-screenshot pixels to placed-screenshot pixels.

    The scenery around the base is identical in both shots, so it pins the alignment even if the
    camera moved a little between them; the new buildings are ignored as outliers.
    """
    sift = cv2.SIFT_create(nfeatures=6000)
    ga, gb = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (empty, placed))
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None:
        raise SystemExit("Couldn't match the two screenshots: are they of the same scenery?")
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n2 in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n2.distance]
    if len(good) < 30:
        raise SystemExit("Couldn't match the two screenshots: take them at the same zoom, without moving the camera much")
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=5000)
    if M is None or inliers.sum() < 30:
        raise SystemExit("Couldn't line the two screenshots up")
    return M


def _moved_grid(grid: VillageGrid, M: np.ndarray) -> VillageGrid:
    pts = np.float32([grid.top, grid.right, grid.bottom, grid.left]).reshape(-1, 1, 2)
    t, r, b, l = cv2.transform(pts, M).reshape(-1, 2)
    return VillageGrid(tuple(t), tuple(r), tuple(b), tuple(l))


def extract(empty_path: Path, placed_paths: list[Path], out: Path, corners: dict | None = None, append: bool = False) -> int:
    """Cut buildings out of each placed screenshot. With append, numbering continues after the
    cut-outs already in ``out`` (e.g. another scenery with its own empty screenshot)."""
    empty0 = load_image(empty_path)
    grid0 = grid_for(empty0, corners)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "sprites.json"
    meta = json.loads(meta_path.read_text()) if append and meta_path.exists() else {"backgrounds": [], "sprites": {}}
    index = meta["sprites"]
    n = max((int(k) for k in index), default=0)
    first = n + 1
    numbered_imgs = []
    for placed_path in placed_paths:
        placed = load_image(placed_path)
        M = align(empty0, placed)
        if np.allclose(M, [[1, 0, 0], [0, 1, 0]], atol=0.002) or abs(M[0, 2]) + abs(M[1, 2]) < 0.5 and empty0.shape == placed.shape:
            empty, grid = empty0, grid0
        else:
            empty = cv2.warpAffine(empty0, M, (placed.shape[1], placed.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            grid = _moved_grid(grid0, M)
        vis = placed.copy()
        for blob in find_blobs(empty, placed, grid):
            n += 1
            rgba, (ox, oy) = cut_sprite(placed, blob)
            cv2.imwrite(str(out / f"{n:03d}.png"), rgba)
            x1, y1, x2, y2, _ = blob
            # Anchor: bottom-centre of the blob, snapped to the nearest tile corner (the footprint's bottom corner).
            gx, gy = grid.to_tile([((x1 + x2) / 2, y2)])[0]
            cx, cy = grid.to_px([(round(gx), round(gy))])[0]
            index[str(n)] = {
                "file": f"{n:03d}.png",
                "source": placed_path.name,
                "tile_width": float(grid.tile_width_px),
                # crop's top-left relative to the anchor, in tile widths
                "offset": [float((ox - cx) / grid.tile_width_px), float((oy - cy) / grid.tile_width_px)],
            }
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = str(n)
            fs = max(0.6, grid.tile_width_px / 30)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            tx, ty = (x1 + x2) // 2 - tw // 2, max(th + 4, y1 - 6)
            cv2.rectangle(vis, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 4), (0, 0, 0), -1)
            cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
        numbered_imgs.append((placed_path, vis))

    for placed_path, vis in numbered_imgs:
        cv2.imwrite(str(out / f"numbered_{placed_path.stem}.png"), vis)
    # Remember each empty screenshot and its grid: they are the backgrounds for the fake bases.
    bg = {"path": str(empty_path), "corners": {k: [float(v) for v in getattr(grid0, k)] for k in ("top", "right", "bottom", "left")}}
    meta["backgrounds"] = [b for b in meta["backgrounds"] if b["path"] != bg["path"]] + [bg]
    meta_path.write_text(json.dumps(meta, indent=1))
    names = out / "names.txt"
    existing = names.read_text(encoding="utf-8") if append and names.exists() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    names.write_text(existing + "".join(f"{i} \n" for i in range(first, n + 1)), encoding="utf-8")
    return n - first + 1


# ---------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------


def read_names(path: Path) -> dict[str, str]:
    """'12 x_bow (air mode)' -> {'12': 'x_bow'}. Blank or 'skip' lines are dropped."""
    names, bad = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1].lower() == "skip":
            continue
        num, key = parts[0].rstrip(".:"), parts[1].lower()
        if key != "wall" and key not in CATALOGUE:
            bad.append(f"{num} {key}")
            continue
        names[num] = key
    if bad:
        raise SystemExit("Unknown building names (use the names in training/classes.txt):\n  " + "\n  ".join(bad))
    return names


@dataclass
class Sprite:
    key: str
    rgba: np.ndarray
    tile_width: float
    offset: tuple[float, float]


def load_sprites(sprite_dir: Path = SPRITES) -> dict[str, list[Sprite]]:
    meta = json.loads((sprite_dir / "sprites.json").read_text())["sprites"]
    names = read_names(sprite_dir / "names.txt")
    if not names:
        raise SystemExit(f"No names filled in yet: edit {sprite_dir / 'names.txt'}")
    out: dict[str, list[Sprite]] = {}
    mismatched = []
    for num, key in names.items():
        m = meta.get(num)
        if m is None:
            raise SystemExit(f"names.txt mentions cut-out {num}, which doesn't exist")
        rgba = cv2.imread(str(sprite_dir / m["file"]), cv2.IMREAD_UNCHANGED)
        size = 1 if key == "wall" else CATALOGUE[key].size
        width_tiles = rgba.shape[1] / m["tile_width"]
        if not (size - 0.7 <= width_tiles <= size + 0.9):  # sprites are about as wide as their footprint
            mismatched.append(f"{num} {key}: cut-out is {width_tiles:.1f} tiles wide, a {key} is {size}x{size}")
        out.setdefault(key, []).append(Sprite(key, rgba, m["tile_width"], tuple(m["offset"])))
    if mismatched:
        print("Check these names in names.txt, the sizes don't match:\n  " + "\n  ".join(mismatched))
    return out


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def random_layout(sprites: dict[str, list[Sprite]], rng: random.Random, fill: float = 1.0, walls_on: bool = True):
    """Random TH19-like layout: list of (key, x, y) with no overlapping footprints."""
    occ = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    placed = []

    def free(x, y, s):
        return 0 <= x and 0 <= y and x + s <= GRID_SIZE and y + s <= GRID_SIZE and not occ[y : y + s, x : x + s].any()

    todo = []
    for key in sprites:
        if key == "wall":
            continue
        n = TH19_COUNTS.get(key, 1)
        n = max(1, round(n * fill * rng.uniform(0.7, 1.2))) if n > 1 else 1
        todo += [key] * n
    rng.shuffle(todo)
    todo.sort(key=lambda k: -CATALOGUE[k].size)  # big first, so they fit

    # Real bases cluster in the middle with a lawn margin; sample positions from a spread-out normal.
    margin = rng.randint(1, 5)
    spread = rng.uniform(6, 11)
    if walls_on and WALL_PIECES:
        for x, y in wall_layout(rng, margin):
            occ[y, x] = True
            placed.append(("wall", x, y))
    for key in todo:
        s = CATALOGUE[key].size
        for _ in range(60):
            x = int(round(rng.gauss(GRID_SIZE / 2, spread))) - s // 2
            y = int(round(rng.gauss(GRID_SIZE / 2, spread))) - s // 2
            if margin <= x <= GRID_SIZE - margin - s and margin <= y <= GRID_SIZE - margin - s and free(x, y, s):
                occ[y : y + s, x : x + s] = True
                placed.append((key, x, y))
                break

    return placed


def _paste(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int, owner: np.ndarray | None = None,
           oid: int = 0) -> tuple[int, int, int, int] | None:
    H, W = canvas.shape[:2]
    h, w = rgba.shape[:2]
    cx1, cy1, cx2, cy2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if cx1 >= cx2 or cy1 >= cy2:
        return None
    src = rgba[cy1 - y : cy2 - y, cx1 - x : cx2 - x]
    a = src[..., 3:4].astype(np.float32) / 255
    roi = canvas[cy1:cy2, cx1:cx2]
    roi[:] = (src[..., :3] * a + roi * (1 - a)).astype(np.uint8)
    ys, xs = np.where(src[..., 3] > 127)
    if owner is not None:
        owner[cy1:cy2, cx1:cx2][src[..., 3] > 127] = oid
    if len(xs) == 0:
        return None
    return cx1 + xs.min(), cy1 + ys.min(), cx1 + xs.max() + 1, cy1 + ys.max() + 1


def render_base(background: np.ndarray, grid: VillageGrid, layout, sprites, rng: random.Random):
    """Paste the layout onto the background. Returns the image and [(class_key, x1, y1, x2, y2)]."""
    img = background.copy()
    boxes = []
    tw = grid.tile_width_px
    walls = {(x, y) for key, x, y in layout if key == "wall"}
    owner = np.zeros(img.shape[:2], np.int32)  # which object each pixel shows, to drop hidden ones
    drawn: dict[int, int] = {}
    levels = list(WALL_PIECES or {})
    # Main wall style: one that can draw straight runs both ways; the odd wall of another style mixed in.
    full = [lv for lv in levels if ("x", (-1, 1)) in WALL_PIECES[lv] and ("y", (-1, 1)) in WALL_PIECES[lv]]
    main_level = rng.choice(full or levels) if levels else None
    # Painter's order: things further back (smaller x + y of the bottom corner) first.
    for key, x, y in sorted(layout, key=lambda t: t[1] + t[2] + 2 * CATALOGUE[t[0]].size):
        s = CATALOGUE[key].size
        ax, ay = grid.to_px([(x + s, y + s)])[0]
        if key == "wall":
            if not WALL_PIECES:
                continue
            conn = (tuple(d for d in (-1, 1) if (x + d, y) in walls), tuple(d for d in (-1, 1) if (x, y + d) in walls))
            order = [main_level] + [lv for lv in levels if lv != main_level]
            if rng.random() < 0.08:  # the odd wall of another level
                rng.shuffle(order)
            pieces = next((p for lv in order if (p := pieces_for(WALL_PIECES[lv], *conn, rng))), None)
            if not pieces:
                continue
            top = None
            for pc in pieces:
                k = tw / pc.tile_width
                rgba = pc.rgba if abs(k - 1) < 0.01 else cv2.resize(pc.rgba, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
                oid = len(boxes) + 1
                b = _paste(img, rgba, int(round(ax + pc.offset[0] * tw)), int(round(ay + pc.offset[1] * tw)), owner, oid)
                if b:
                    top = b[1] if top is None else min(top, b[1])
            if top is not None:
                # Label: the post, down to the tile's bottom corner (where the detector snaps it).
                drawn[len(boxes) + 1] = int((owner == len(boxes) + 1).sum())
                boxes.append(("wall", int(ax - 0.3 * tw), top, int(ax + 0.3 * tw), int(ay)))
            continue
        sp = rng.choice(sprites[key])
        k = tw / sp.tile_width
        rgba = sp.rgba if abs(k - 1) < 0.01 else cv2.resize(sp.rgba, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        px, py = int(round(ax + sp.offset[0] * tw)), int(round(ay + sp.offset[1] * tw))
        box = _paste(img, rgba, px, py, owner, len(boxes) + 1)
        if box:
            drawn[len(boxes) + 1] = int((owner == len(boxes) + 1).sum())
            boxes.append((key, *box))
    # Drop labels for things mostly hidden behind something drawn later.
    visible = np.bincount(owner.ravel(), minlength=len(boxes) + 1)
    keep = [b for i, b in enumerate(boxes, 1) if visible[i] >= (0.4 if b[0] == "wall" else 0.25) * max(1, drawn[i])]
    return img, keep


def augment(img: np.ndarray, boxes, rng: random.Random):
    """Zoom/pan crop, colour and quality jitter, so fake bases look like many devices and moments."""
    H, W = img.shape[:2]
    z = rng.uniform(0.75, 1.0)
    cw, ch = int(W * z), int(H * z)
    x0, y0 = rng.randint(0, W - cw), rng.randint(0, H - ch)
    img = img[y0 : y0 + ch, x0 : x0 + cw]
    out_boxes = []
    for key, x1, y1, x2, y2 in boxes:
        bx1, by1, bx2, by2 = max(0, x1 - x0), max(0, y1 - y0), min(cw, x2 - x0), min(ch, y2 - y0)
        if bx2 - bx1 < 0.6 * (x2 - x1) or by2 - by1 < 0.6 * (y2 - y1):
            continue  # mostly cut off by the crop
        out_boxes.append((key, bx1, by1, bx2, by2))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.85, 1.15)
    hsv[..., 2] *= rng.uniform(0.85, 1.15)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    q = rng.randint(60, 95)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return img, out_boxes


def yolo_lines(boxes, w: int, h: int) -> list[str]:
    lines = []
    for key, x1, y1, x2, y2 in boxes:
        cls = CLASS_NAMES.index(key)
        lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def generate(count: int, backgrounds: list[tuple[np.ndarray, VillageGrid]], sprites, out: Path,
             val_share: float = 0.1, seed: int = 0, clean: bool = True) -> int:
    rng = random.Random(seed)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        if clean:
            for old in list((out / "images" / split).glob("synth_*")) + list((out / "labels" / split).glob("synth_*")):
                old.unlink()
    n_boxes = 0
    for i in range(count):
        bg, grid = rng.choice(backgrounds)
        layout = random_layout(sprites, rng, fill=rng.uniform(0.6, 1.0))
        img, boxes = render_base(bg, grid, layout, sprites, rng)
        img, boxes = augment(img, boxes, rng)
        split = "val" if rng.random() < val_share else "train"
        name = f"synth_{i:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(yolo_lines(boxes, img.shape[1], img.shape[0])) + "\n")
        n_boxes += len(boxes)
    return n_boxes


def preview(backgrounds, sprites, path: Path, seed: int = 0) -> None:
    """One fake base with its label boxes drawn, to eyeball before training."""
    rng = random.Random(seed)
    bg, grid = backgrounds[0]
    img, boxes = render_base(bg, grid, random_layout(sprites, rng), sprites, rng)
    for key, x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.putText(img, key, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_backgrounds(paths: list[Path], corners_file: Path | None):
    corners = json.loads(corners_file.read_text()) if corners_file else {}
    out = []
    for p in paths:
        img = load_image(p)
        out.append((img, grid_for(img, corners.get(p.name))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="cut buildings out of placed screenshots")
    e.add_argument("empty", type=Path)
    e.add_argument("placed", type=Path, nargs="+")
    e.add_argument("--out", type=Path, default=SPRITES)
    e.add_argument("--corners", type=Path, help="JSON {filename: {top,right,bottom,left}} if the grid isn't found automatically")
    e.add_argument("--append", action="store_true", help="keep existing cut-outs and continue their numbering")

    b = sub.add_parser("background", help="add an empty scenery screenshot as a background for fake bases")
    b.add_argument("image", type=Path)
    b.add_argument("--sprites", type=Path, default=SPRITES)
    b.add_argument("--corners", type=Path, help="JSON corners if the grid isn't found automatically")

    g = sub.add_parser("generate", help="make fake labelled bases")
    g.add_argument("--count", type=int, default=2000)
    g.add_argument("--sprites", type=Path, default=SPRITES)
    g.add_argument("--backgrounds", type=Path, nargs="*", help="empty-lawn screenshots (default: the extract empty screenshot)")
    g.add_argument("--corners", type=Path, help="JSON corners for backgrounds whose grid isn't found automatically")
    g.add_argument("--out", type=Path, default=DATASET)
    g.add_argument("--val-share", type=float, default=0.1)
    g.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("preview", help="write one fake base with its boxes drawn")
    p.add_argument("--sprites", type=Path, default=SPRITES)
    p.add_argument("--backgrounds", type=Path, nargs="*")
    p.add_argument("--corners", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "preview.png")

    args = ap.parse_args()
    if args.cmd == "extract":
        corners = json.loads(args.corners.read_text()).get(args.empty.name) if args.corners else None
        n = extract(args.empty, args.placed, args.out, corners, append=args.append)
        print(f"cut out {n} buildings -> {args.out}\n"
              f"open {args.out}/numbered_*.png and fill in {args.out / 'names.txt'}")
        return

    if args.cmd == "background":
        corners = json.loads(args.corners.read_text()).get(args.image.name) if args.corners else None
        g = grid_for(load_image(args.image), corners)
        meta_path = args.sprites / "sprites.json"
        meta = json.loads(meta_path.read_text())
        bg = {"path": str(args.image), "corners": {k: [float(v) for v in getattr(g, k)] for k in ("top", "right", "bottom", "left")}}
        meta["backgrounds"] = [x for x in meta["backgrounds"] if x["path"] != bg["path"]] + [bg]
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{len(meta['backgrounds'])} backgrounds")
        return

    sprites = load_sprites(args.sprites)
    global WALL_PIECES
    WALL_PIECES = load_pieces(args.sprites / "walls")
    if not WALL_PIECES:
        print("no wall pieces yet (training/synth/walls.py extract): fake bases will have no walls")
    if args.backgrounds:
        backgrounds = _load_backgrounds(args.backgrounds, args.corners)
    else:  # every empty screenshot used for extraction, with the grid found back then
        backgrounds = [(load_image(b["path"]), grid_for(None, b["corners"]))
                       for b in json.loads((args.sprites / "sprites.json").read_text())["backgrounds"]]
    if args.cmd == "preview":
        preview(backgrounds, sprites, args.out)
        print(f"wrote {args.out}")
        return
    missing = [k for k in TH19_COUNTS if k not in sprites]
    if missing:
        print("no cut-out yet for: " + ", ".join(missing))
    n = generate(args.count, backgrounds, sprites, args.out, args.val_share, args.seed)
    print(f"wrote {args.count} fake bases with {n} labelled buildings to {args.out}")


if __name__ == "__main__":
    main()
