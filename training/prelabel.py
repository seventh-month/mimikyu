"""Pre-label real screenshots with the current model, so you only fix its mistakes.

    python training/prelabel.py guess shot1.png shot2.webp --model training/runs/detect/buildings_v5/weights/best.pt
    # open training/real/<name>_numbered.jpg (+ the _part*.jpg close-ups) and edit
    # training/real/<name>_names.txt: fix wrong names, write "skip" for boxes that
    # aren't a building (or duplicate another box)
    python training/prelabel.py finish

``guess`` keeps low-confidence boxes too, so most buildings the model wasn't sure
about still get a numbered box to name. Walls (hundreds per base) aren't numbered: the
model's confident wall boxes are kept as they are, drawn thin and grey on the pictures. ``finish`` turns the corrected lists into
YOLO labels in training/dataset/{images,labels}/val as ``real_<name>``, so
validation measures the model on real bases.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from basebot.catalogue import CATALOGUE, CLASS_NAMES  # noqa: E402
from basebot.frames import load_image  # noqa: E402

REAL = ROOT / "real"
DATASET = ROOT / "dataset"
WALL_CONF = 0.35  # wall boxes at least this confident are kept without hand-checking


def _colour(i: int) -> tuple[int, int, int]:
    hue = (i * 47) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_numbered(image: np.ndarray, boxes: list[dict]) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(0.45, w / 4000)
    for b in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in b["box"])
        c = _colour(b["n"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, max(1, int(w / 1500)))
        label = str(b["n"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cx, cy = (x1 + x2) // 2 - tw // 2, (y1 + y2) // 2 + th // 2
        cv2.rectangle(out, (cx - 2, cy - th - 3), (cx + tw + 2, cy + 3), (0, 0, 0), -1)
        cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def guess_text(boxes: list[dict]) -> str:
    """The names file exactly as guess writes it (so finish can tell an uncorrected one apart)."""
    lines = [
        "# Fix any wrong name (see training/classes.txt). Write skip for a box that isn't a",
        "# building or duplicates another. Low numbers = top of the screen. Number after # is the model's confidence.",
        "# Buildings with no box at all: add a line at the end like  missing builders_hut near 110",
    ]
    lines += [f"{b['n']} {b['guess']}  # {b['conf']:.2f}" for b in boxes]
    return "\n".join(lines) + "\n"


def guess(paths: list[str], model_path: str, conf: float) -> None:
    from ultralytics import YOLO

    REAL.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)
    for p in paths:
        stem = Path(p).stem
        image = load_image(p)
        cv2.imwrite(str(REAL / f"{stem}.png"), image)
        # agnostic_nms: one box per building, even if two classes both fire on it
        r = model.predict(image, conf=conf, max_det=800, agnostic_nms=True, verbose=False)[0]
        xyxy, cls, cf = r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()
        walls = [[round(float(v), 1) for v in b] for b, c, p in zip(xyxy, cls, cf)
                 if r.names[int(c)] == "wall" and p >= WALL_CONF]
        keep = [i for i, c in enumerate(cls) if r.names[int(c)] != "wall"]
        keep.sort(key=lambda i: (xyxy[i][1] + xyxy[i][3]) / 2 * 10000 + (xyxy[i][0] + xyxy[i][2]) / 2)
        boxes = [{"n": n, "box": [round(float(v), 1) for v in xyxy[i]], "guess": r.names[int(cls[i])],
                  "conf": round(float(cf[i]), 2)} for n, i in enumerate(keep, 1)]
        (REAL / f"{stem}_boxes.json").write_text(json.dumps(boxes, indent=1))
        (REAL / f"{stem}_walls.json").write_text(json.dumps(walls))
        (REAL / f"{stem}_names.txt").write_text(guess_text(boxes))

        shown = image.copy()
        for x1, y1, x2, y2 in walls:
            cv2.rectangle(shown, (int(x1), int(y1)), (int(x2), int(y2)), (150, 150, 150), 1)
        pic = draw_numbered(shown, boxes)
        cv2.imwrite(str(REAL / f"{stem}_numbered.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 90])
        # 2x2 close-ups of the base (not the scenery around it) so the numbers are readable
        h, w = image.shape[:2]
        big = draw_numbered(cv2.resize(shown, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC),
                            [{**b, "box": [v * 2 for v in b["box"]]} for b in boxes])
        if boxes:
            xy = np.array([b["box"] for b in boxes]) * 2
            X0, Y0 = max(0, int(xy[:, 0].min()) - 20), max(0, int(xy[:, 1].min()) - 20)
            X1, Y1 = min(w * 2, int(xy[:, 2].max()) + 20), min(h * 2, int(xy[:, 3].max()) + 20)
        else:
            X0, Y0, X1, Y1 = 0, 0, w * 2, h * 2
        bw, bh = X1 - X0, Y1 - Y0
        for k, (ry, rx) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)], 1):
            y0, x0 = Y0 + int(ry * bh * 0.45), X0 + int(rx * bw * 0.45)
            crop = big[y0 : y0 + int(bh * 0.55), x0 : x0 + int(bw * 0.55)]
            cv2.imwrite(str(REAL / f"{stem}_part{k}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{stem}: {len(boxes)} buildings to check, {len(walls)} walls -> {REAL / (stem + '_names.txt')}")


ALIASES = {"bob_hut": "bobs_hut", "bob_hut's": "bobs_hut", "builder_hut": "builders_hut", "xbow": "x_bow",
           "eagle": "eagle_artillery", "lab": "laboratory", "cc": "clan_castle", "th": "town_hall"}


def normalise_name(raw: str) -> str:
    """Forgive common spellings: 'Dark-Elixer Drill' -> 'dark_elixir_drill', 'bob_hut' -> 'bobs_hut'."""
    name = raw.lower().strip().replace("-", "_").replace(" ", "_").replace("elixer", "elixir").replace("defence", "defense")
    return ALIASES.get(name, name)


def read_corrections(path: Path) -> dict[int, str | None]:
    out: dict[int, str | None] = {}
    bad = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0].lower().rstrip(":") != "missing" and len(parts) > 1 and parts[1].lower() in ("near", "next"):
            parts = ["missing"] + parts  # "workshop near 61" without the word missing
        if parts[0].lower().rstrip(":") == "missing":
            print(f"{path.name}: no box yet for '{' '.join(parts[1:])}': "
                  f"run  prelabel.py draw {path.name[: -len('_names.txt')]}")
            continue
        if not parts[0].isdigit():
            bad.append(raw)
            continue
        name = normalise_name(parts[1]) if len(parts) > 1 else "skip"
        if name == "skip":
            out[int(parts[0])] = None
        elif name in CATALOGUE:
            out[int(parts[0])] = name
        else:
            bad.append(raw)
    if bad:
        raise SystemExit(f"{path.name}: unknown names (see training/classes.txt):\n  " + "\n  ".join(bad))
    return out


def missing_lines(path: Path) -> list[tuple[int, str, int | None]]:
    """[(line index, building name, near box number or None)] for the 'missing ...' lines."""
    out = []
    for i, raw in enumerate(path.read_text().splitlines()):
        parts = raw.split("#", 1)[0].split()
        if len(parts) > 1 and parts[0].lower().rstrip(":") != "missing" and parts[1].lower() in ("near", "next"):
            parts = ["missing"] + parts
        if len(parts) > 1 and parts[0].lower().rstrip(":") == "missing":
            near = next((int(p) for p in parts[2:] if p.isdigit()), None)
            out.append((i, normalise_name(parts[1]), near))
    return out


def draw(stem: str) -> None:
    """Draw a box for each 'missing' line of one base, in a zoomed close-up near the box it names.

    Drag a box around the building and press Enter (or Space) to save it; press c to skip it.
    Saved boxes become ordinary numbered boxes and their 'missing' lines are removed.
    """
    names_file = REAL / f"{stem}_names.txt"
    boxes_file = REAL / f"{stem}_boxes.json"
    image = cv2.imread(str(REAL / f"{stem}.png"))
    boxes = json.loads(boxes_file.read_text())
    by_n = {b["n"]: b for b in boxes}
    todo = missing_lines(names_file)
    if not todo:
        print(f"{stem}: no 'missing' lines to draw")
        return
    h, w = image.shape[:2]
    done_lines, new_lines = set(), []
    win = "draw the box, Enter = save, c = skip"
    for line_no, name, near in todo:
        if name not in CATALOGUE:
            print(f"skipping '{name}': not a known building name (see training/classes.txt)")
            continue
        # close-up around the named box (or the whole base), zoomed so a building is big
        if near in by_n:
            x1, y1, x2, y2 = by_n[near]["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        else:
            cx, cy = w / 2, h / 2
        half = 260 if near in by_n else max(w, h) // 2
        X0, Y0 = int(max(0, cx - half)), int(max(0, cy - half))
        X1, Y1 = int(min(w, cx + half)), int(min(h, cy + half))
        zoom = min(3.0, 900 / max(X1 - X0, Y1 - Y0))
        crop = image[Y0:Y1, X0:X1].copy()
        for b in boxes:  # existing boxes, thin, so you can see what's already labelled
            bx1, by1, bx2, by2 = (v for v in b["box"])
            cv2.rectangle(crop, (int(bx1 - X0), int(by1 - Y0)), (int(bx2 - X0), int(by2 - Y0)),
                          (0, 255, 255) if b["n"] == near else (120, 120, 120), 1)
        big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        label = f"{name}" + (f"  (near box {near}, yellow)" if near in by_n else "")
        cv2.rectangle(big, (0, 0), (big.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(big, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        print(f"draw: {label}")
        x, y, bw, bh = cv2.selectROI(win, big, showCrosshair=False)
        if bw < 3 or bh < 3:
            print("  skipped")
            continue
        box = [round(X0 + x / zoom, 1), round(Y0 + y / zoom, 1), round(X0 + (x + bw) / zoom, 1), round(Y0 + (y + bh) / zoom, 1)]
        n = max((b["n"] for b in boxes), default=0) + 1
        boxes.append({"n": n, "box": box, "guess": name, "conf": 1.0})
        by_n[n] = boxes[-1]
        done_lines.add(line_no)
        new_lines.append(f"{n} {name}  # drawn by hand")
        print(f"  saved as box {n}")
    cv2.destroyAllWindows()
    if new_lines:
        boxes_file.write_text(json.dumps(boxes, indent=1))
        kept = [l for i, l in enumerate(names_file.read_text().splitlines()) if i not in done_lines]
        names_file.write_text("\n".join(kept + new_lines) + "\n")  # written after boxes: counts as corrected
    print(f"{stem}: {len(new_lines)} boxes added, {len(todo) - len(new_lines)} left")


# ---------------------------------------------------------------------------
# walls: edit by tile, not by box
# ---------------------------------------------------------------------------


def base_grid(stem: str, walls: list | None = None, min_fit: float | None = None):
    """The base's grid, fitted to its labelled buildings and walls (see basebot/fitgrid.py).

    min_fit lowers the fit score accepted (normally 0.9 of 2); busy shots such as replays
    with troops on the base can fit the right grid with a lower score.
    """
    from basebot.fitgrid import MIN_SCORE, grid_from_boxes

    boxes = json.loads((REAL / f"{stem}_boxes.json").read_text())
    if walls is None:
        walls_file = REAL / f"{stem}_walls.json"
        walls = json.loads(walls_file.read_text()) if walls_file.exists() else []
    from basebot.grid import GridNotFound

    names = read_corrections(REAL / f"{stem}_names.txt") if (REAL / f"{stem}_names.txt").exists() else {}
    bld = [(names.get(b["n"], b["guess"]), tuple(b["box"]), 0.9) for b in boxes if names.get(b["n"], b["guess"])]
    wl = [("wall", tuple(w), 0.9) for w in walls]
    error = None
    for det in (bld + wl, wl, bld):  # old wall labels can be poor: fall back to one kind
        try:
            return grid_from_boxes(det, min_score=MIN_SCORE if min_fit is None else min_fit)
        except GridNotFound as e:
            error = e
    raise GridNotFound(f"{error}; if the shot is busy (a replay, troops on the base), try e.g. --min-fit 0.6 "
                       "and check the grid lines up with the tiles before clicking")


def wall_tile(grid, box) -> tuple[int, int]:
    """The tile a wall box stands on (its bottom-centre is the tile's bottom corner)."""
    x1, y1, x2, y2 = box
    gx, gy = grid.to_tile([((x1 + x2) / 2, y2)])[0]
    return int(round(gx)) - 1, int(round(gy)) - 1


def wall_box(grid, tile, height: float) -> list[float]:
    """Box for a wall on this tile, shaped like the wall labels the fake bases use."""
    tw = grid.tile_width_px
    bx, by = grid.to_px([(tile[0] + 1, tile[1] + 1)])[0]
    return [round(float(bx - 0.3 * tw), 1), round(float(by - height), 1), round(float(bx + 0.3 * tw), 1), round(float(by), 1)]


def shift_grid(grid, dx: int, dy: int):
    """The grid moved by whole tiles: its new tile (0, 0) is the old tile (dx, dy)."""
    from basebot.catalogue import GRID_SIZE
    from basebot.grid import VillageGrid

    c = grid.to_px([(dx, dy), (GRID_SIZE + dx, dy), (GRID_SIZE + dx, GRID_SIZE + dy), (dx, GRID_SIZE + dy)])
    return VillageGrid(*(tuple(map(float, p)) for p in c))


def walls_to_tiles(grid, walls: list) -> dict:
    """{tile: box}; keeps each wall's own box."""
    return {wall_tile(grid, w): w for w in walls}


def tiles_to_walls(grid, tiles: dict, height: float) -> list:
    """Boxes for the wall tiles: the model's box where there was one, a made-up one for added tiles."""
    return [box if box is not None else wall_box(grid, t, height) for t, box in sorted(tiles.items())]


def edit_walls(stem: str, refresh: str | None = None, conf: float = 0.3, min_fit: float | None = None) -> None:
    """Click tiles to add or remove walls. Drag to paint along a run.

    Keys: s = save and close, q / Esc = close without saving, r = reset to how it was.
    With --refresh MODEL, start from that model's walls (more of them right, less clicking).
    """
    image = cv2.imread(str(REAL / f"{stem}.png"))
    walls_file = REAL / f"{stem}_walls.json"
    walls = json.loads(walls_file.read_text()) if walls_file.exists() else []
    if refresh:
        from ultralytics import YOLO

        r = YOLO(refresh).predict(image, conf=conf, max_det=800, verbose=False)[0]
        walls = [[round(float(v), 1) for v in b] for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())
                 if r.names[int(c)] == "wall"]
        print(f"{stem}: started from {len(walls)} walls found by {refresh}")
    grid = base_grid(stem, walls, min_fit)
    heights = [w[3] - w[1] for w in walls]
    height = float(np.median(heights)) if heights else grid.tile_width_px * 1.1
    tiles = walls_to_tiles(grid, walls)
    start = dict(tiles)
    from basebot.catalogue import GRID_SIZE

    state = {"paint": None, "dirty": True, "grid": grid, "drag": None, "shift": (0, 0)}
    start_grid = grid

    def inside(t):
        return 0 <= t[0] < GRID_SIZE and 0 <= t[1] < GRID_SIZE

    def tile_at(x, y):
        gx, gy = state["grid"].to_tile([(x, y)])[0]
        return int(np.floor(gx)), int(np.floor(gy))

    def on_mouse(event, x, y, flags, _):
        g = state["grid"]
        # right-drag: move the red grid by whole tiles (the walls stay where they are on screen)
        if event == cv2.EVENT_RBUTTONDOWN:
            state["drag"] = g.to_tile([(x, y)])[0]
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"] is not None and flags & cv2.EVENT_FLAG_RBUTTON:
            d = g.to_tile([(x, y)])[0] - state["drag"]
            shift = (int(round(-d[0])), int(round(-d[1])))
            if shift != state["shift"]:
                state["shift"], state["dirty"] = shift, True
        elif event == cv2.EVENT_RBUTTONUP and state["drag"] is not None:
            if state["shift"] != (0, 0):
                state["grid"] = shift_grid(g, *state["shift"])
                moved = {(tx - state["shift"][0], ty - state["shift"][1]): b for (tx, ty), b in tiles.items()}
                tiles.clear()
                tiles.update(moved)
            state["drag"], state["shift"], state["dirty"] = None, (0, 0), True
            return
        if state["drag"] is not None:
            return
        t = tile_at(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["paint"] = t not in tiles  # first click decides: add or remove
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE) and state["paint"] is not None \
                and (event == cv2.EVENT_LBUTTONDOWN or flags & cv2.EVENT_FLAG_LBUTTON):
            if state["paint"] and t not in tiles and inside(t):  # walls can only be added on the grid
                tiles[t] = None
                state["dirty"] = True
            elif not state["paint"] and t in tiles:  # but removed anywhere
                del tiles[t]
                state["dirty"] = True
        if event == cv2.EVENT_LBUTTONUP:
            state["paint"] = None

    win = (f"{stem}: left-click/drag = add/remove walls | right-drag = move red grid | "
           "s = save, q = quit, r = reset")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(image.shape[1], 1600), int(min(image.shape[1], 1600) * image.shape[0] / image.shape[1]))
    cv2.setMouseCallback(win, on_mouse)
    saved = False
    while True:
        if state["dirty"]:
            g = state["grid"]
            vis = image.copy()
            sx, sy = state["shift"]  # preview while right-dragging
            outline = g.to_px([(sx, sy), (GRID_SIZE + sx, sy), (GRID_SIZE + sx, GRID_SIZE + sy), (sx, GRID_SIZE + sy)])
            cv2.polylines(vis, [outline.astype(np.int32)], True, (0, 0, 255), 2)
            for (tx, ty) in tiles:
                d = g.to_px([(tx, ty), (tx + 1, ty), (tx + 1, ty + 1), (tx, ty + 1)]).astype(np.int32)
                ok = inside((tx - sx, ty - sy))
                cv2.polylines(vis, [d], True, (255, 255, 0) if ok else (0, 0, 255), 1, cv2.LINE_AA)
            outside = sum(not inside((tx - sx, ty - sy)) for tx, ty in tiles)
            note = f"{len(tiles)} walls" + (f", {outside} outside the grid (red, not saved)" if outside else "")
            cv2.putText(vis, note, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imshow(win, vis)
            state["dirty"] = False
        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            saved = True
            break
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            tiles.clear()
            tiles.update(start)
            state["grid"], state["dirty"] = start_grid, True
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:  # window closed with X: ask nothing, don't save
            break
    cv2.destroyAllWindows()
    if saved:
        keep = {t: b for t, b in tiles.items() if inside(t)}
        walls_file.write_text(json.dumps(tiles_to_walls(state["grid"], keep, height)))
        (REAL / f"{stem}_walls_checked").write_text("walls corrected by hand\n")
        print(f"{stem}: saved {len(keep)} walls" + (f", dropped {len(tiles) - len(keep)} outside the grid"
                                                   if len(keep) < len(tiles) else ""))
    else:
        print(f"{stem}: not saved")


def _yolo(cls: int, box, w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def finish(val: list[str] | None = None, repeat: int | None = None) -> None:
    """Write YOLO labels for every corrected base.

    Bases named in ``val`` are kept apart to score the model; the rest go into training,
    copied ``repeat`` times so a few real bases count next to thousands of fake ones.
    The split is remembered in training/real/split.json. Without any split, all go to val.
    """
    split_file = REAL / "split.json"
    split = json.loads(split_file.read_text()) if split_file.exists() else None
    if val is not None:
        split = {"val": val, "repeat": repeat or 20}
        split_file.write_text(json.dumps(split, indent=1))
    elif split and repeat:
        split["repeat"] = repeat
        split_file.write_text(json.dumps(split, indent=1))
    for sub in ("train", "val"):
        (DATASET / "images" / sub).mkdir(parents=True, exist_ok=True)
        (DATASET / "labels" / sub).mkdir(parents=True, exist_ok=True)
        for old in list((DATASET / "images" / sub).glob("real_*")) + list((DATASET / "labels" / sub).glob("real_*")):
            old.unlink()  # a base must never end up in both train and val
    for names_file in sorted(REAL.glob("*_names.txt")):
        stem = names_file.name[: -len("_names.txt")]
        boxes = json.loads((REAL / f"{stem}_boxes.json").read_text())
        if names_file.read_text() == guess_text(boxes):
            print(f"{stem}: not corrected yet (names file exactly as guess wrote it), left out. "
                  "If every guess is right, add any line starting with # to include it")
            continue
        names = read_corrections(names_file)
        image = cv2.imread(str(REAL / f"{stem}.png"))
        h, w = image.shape[:2]
        lines = []
        for b in boxes:
            name = names.get(b["n"], b["guess"])
            if not name:
                continue
            lines.append(_yolo(CLASS_NAMES.index(name), b["box"], w, h))
        walls_file = REAL / f"{stem}_walls.json"
        walls = json.loads(walls_file.read_text()) if walls_file.exists() else []
        lines += [_yolo(CLASS_NAMES.index("wall"), box, w, h) for box in walls]
        text = "\n".join(lines) + "\n"
        if split is None or stem in split["val"]:
            where, copies = "val", [f"real_{stem}"]
        else:
            where, copies = "train", [f"real_{stem}_{k:02d}" for k in range(split["repeat"])]
        for name in copies:
            dst = DATASET / "images" / where / f"{name}.png"
            try:
                os.link(REAL / f"{stem}.png", dst)  # same file, no extra disk space
            except OSError:
                shutil.copy(REAL / f"{stem}.png", dst)
            (DATASET / "labels" / where / f"{name}.txt").write_text(text)
        extra = f" x{len(copies)}" if len(copies) > 1 else ""
        print(f"real_{stem} -> {where}{extra}: {len(lines) - len(walls)} labelled buildings, {len(walls)} walls")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guess")
    g.add_argument("images", nargs="+")
    g.add_argument("--model", default=str(ROOT / "runs/detect/buildings_v5/weights/best.pt"))
    g.add_argument("--conf", type=float, default=0.15)
    f = sub.add_parser("finish")
    f.add_argument("--val", nargs="+", help="bases to keep apart for scoring (the rest are trained on)")
    f.add_argument("--repeat", type=int, help="copies of each training base (default 20)")
    d = sub.add_parser("draw", help="draw boxes for the 'missing' lines of one base")
    d.add_argument("stem", help="base name, e.g. IMG_2349")
    wl = sub.add_parser("walls", help="click tiles to correct the walls of one base")
    wl.add_argument("stem", help="base name, e.g. IMG_2349")
    wl.add_argument("--refresh", metavar="MODEL", help="start from this model's walls instead of the saved ones")
    wl.add_argument("--conf", type=float, default=0.3, help="confidence for --refresh")
    wl.add_argument("--min-fit", type=float, help="accept a looser grid fit (default 0.9 of 2), e.g. 0.6 for replays")
    a = p.parse_args()
    if a.cmd == "guess":
        guess(a.images, a.model, a.conf)
    elif a.cmd == "draw":
        draw(a.stem)
    elif a.cmd == "walls":
        edit_walls(a.stem, a.refresh, a.conf, a.min_fit)
    else:
        finish(a.val, a.repeat)


if __name__ == "__main__":
    main()
