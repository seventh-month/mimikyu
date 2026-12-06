"""Wall pieces for the fake bases.

A wall is one tile, but how it looks depends on its neighbours: a post, plus a bar
joining it to each wall next to it. From an edit-mode screenshot of a lone wall
and straight runs in both directions, each wall tile is cut into a piece
(post + half of each bar). A fake wall with any set of neighbours is then drawn
by stacking the piece for its ↘ neighbours and the piece for its ↙ neighbours.

    python training/synth/walls.py extract empty.png placed.png --like cyber_empty.webp
    # -> training/synth/sprites/walls/*.png + walls.json, and walls_tiles.jpg to check

Grid directions: +x goes down-right on screen (↘), +y goes down-left (↙).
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from basebot.catalogue import GRID_SIZE  # noqa: E402
from basebot.frames import load_image  # noqa: E402
from basebot.grid import VillageGrid  # noqa: E402

WALLS = HERE / "sprites" / "walls"


def without_ghosts(a: np.ndarray, b: np.ndarray, changed: np.ndarray, threshold: int) -> np.ndarray:
    """Drop the blue ghost squares (building outlines from a copied layout) from a change mask.

    The ghost is a colour tint over the ground: placed ~ empty @ C + d. Fit that map to the
    changed pixels (most of them are ghost), then keep only pixels the tint doesn't explain.
    """
    a, b = a.astype(np.float32), b.astype(np.float32)
    sel = changed.copy()
    flat = np.c_[a.reshape(-1, 3), np.ones(a.shape[0] * a.shape[1], np.float32)]
    for _ in range(5):
        coef = np.linalg.lstsq(np.c_[a[sel], np.ones(int(sel.sum()))], b[sel], rcond=None)[0]
        res = np.abs((flat @ coef).reshape(b.shape) - b).max(axis=2)
        sel = changed & (res < np.percentile(res[changed], 60))
    return changed & (res > threshold + 7)


def wall_tiles(empty: np.ndarray, placed: np.ndarray, grid: VillageGrid, threshold: int = 28, ghosts: bool = False):
    """Tiles whose centre changed between the shots (a wall post stands on the tile centre)."""
    a = cv2.GaussianBlur(empty, (3, 3), 0).astype(np.int16)
    b = cv2.GaussianBlur(placed, (3, 3), 0).astype(np.int16)
    changed = np.abs(a - b).max(axis=2) > threshold
    if ghosts:
        changed = without_ghosts(a, b, changed, threshold)
    mask = (changed * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5) if ghosts else (3, 3), np.uint8))
    # ghost-square edges leave thin lines behind; posts and bars are thick, so test a thinned mask
    probe = cv2.erode(mask, np.ones((5, 5), np.uint8)) if ghosts else mask
    tiles = set()
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            cx, cy = grid.to_px([(x + 0.5, y + 0.5)])[0]
            if probe[int(cy) - 2 : int(cy) + 1, int(cx) - 1 : int(cx) + 2].mean() > 128:
                tiles.add((x, y))
    return tiles, mask


def tiles_from_model(placed: np.ndarray, grid: VillageGrid, model_path: str, conf: float = 0.4) -> dict:
    """Wall tiles found by a trained detector, {tile: top y of its box}: a wall box's bottom-centre is
    its tile's bottom corner. Use this when the screenshot diff misses walls (wall colour close to
    the floor, moving dust); the box top also trims floor that changed above the wall."""
    from basebot.detect import YoloDetector

    tiles: dict = {}
    for k, (x1, y1, x2, y2), c in YoloDetector(model_path, conf=conf).boxes(placed):
        if k == "wall":
            gx, gy = grid.to_tile([((x1 + x2) / 2, y2)])[0]
            tx, ty = int(round(gx)) - 1, int(round(gy)) - 1
            if 0 <= tx < GRID_SIZE and 0 <= ty < GRID_SIZE:
                tiles[(tx, ty)] = min(y1, tiles.get((tx, ty), y1))
    return tiles


def connections(tiles: set, x: int, y: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    cx = tuple(d for d in (-1, 1) if (x + d, y) in tiles)
    cy = tuple(d for d in (-1, 1) if (x, y + d) in tiles)
    return cx, cy


def _level(placed: np.ndarray, mask: np.ndarray, grid: VillageGrid, x: int, y: int) -> str:
    """'gold' or 'plain' from the post's colour (two wall levels look clearly different)."""
    cx, cy = grid.to_px([(x + 0.5, y + 0.5)])[0]
    tw = grid.tile_width_px
    x1, x2, y1, y2 = int(cx - tw * 0.2), int(cx + tw * 0.2), int(cy - tw * 0.7), int(cy)
    hsv = cv2.cvtColor(placed[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    sel = mask[y1:y2, x1:x2] > 0
    if not sel.any():
        return "plain"
    h, s = hsv[..., 0][sel], hsv[..., 1][sel]
    gold = ((h >= 15) & (h <= 35) & (s > 110)).mean()
    return "gold" if gold > 0.25 else "plain"


def extract(empty: np.ndarray, placed: np.ndarray, grid: VillageGrid, out: Path = WALLS, source: str = "walls",
            threshold: int = 28, ghosts: bool = False, ignore: tuple[int, int, int, int] | None = None,
            model_tiles: set | None = None) -> list[dict]:
    """Cut the walls of one screenshot into pieces, replacing earlier pieces from the same source.

    ghosts: the placed shot shows blue ghost squares (opened layout link); ignore: tile box
    (x1, y1, x2, y2) to leave out, e.g. where a building stood in the empty shot.
    """
    tiles = set(model_tiles) if model_tiles is not None else wall_tiles(empty, placed, grid, threshold, ghosts)[0]
    _, mask = wall_tiles(empty, placed, grid, ghosts=ghosts)  # cut with the normal threshold so dark bar parts aren't lost
    if ignore:
        x1, y1, x2, y2 = ignore
        tiles = {(x, y) for x, y in tiles if not (x1 <= x <= x2 and y1 <= y <= y2)}
    tw = grid.tile_width_px
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "walls.json"
    pieces = [p for p in (json.loads(meta_path.read_text()) if meta_path.exists() else []) if p.get("source") != source]
    for old in out.glob(f"{source}_*.png"):
        old.unlink()
    first = len(pieces)
    vis = placed.copy()
    junctions = [t for t in tiles if all(connections(tiles, *t))]
    for x, y in sorted(tiles):
        cx_conn, cy_conn = connections(tiles, x, y)
        diag = any((x + dx, y + dy) in tiles for dx in (-1, 1) for dy in (-1, 1))
        diag |= any(max(abs(x - jx), abs(y - jy)) <= 2 for jx, jy in junctions)  # the other arm is close
        cx, cy = grid.to_px([(x + 0.5, y + 0.5)])[0]
        if diag or (cx_conn and cy_conn):
            cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)  # junction / staircase: not cut
            continue
        axis = "x" if cx_conn else "y" if cy_conn else None
        conn = cx_conn or cy_conn
        # Neighbours along a run are tw/2 apart horizontally, so a vertical slice of +-tw/4 holds
        # this tile's post and half of each bar.
        x1, x2 = int(round(cx - tw / 4)), int(round(cx + tw / 4))
        if not conn:
            x1, x2 = int(round(cx - tw / 2)), int(round(cx + tw / 2))
        y1, y2 = int(cy - 1.6 * tw), int(cy + 0.45 * tw)
        m = mask[y1:y2, x1:x2].copy()
        if model_tiles is not None:  # nothing of this wall is above its detection box
            m[: max(0, int(model_tiles[(x, y)]) - 2 - y1)] = 0
        if ghosts:
            # strip leftover cyan ghost edges, fill holes where the wall looked like tinted ground
            hsv = cv2.cvtColor(placed[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            m[(hsv[..., 0] >= 80) & (hsv[..., 0] <= 105) & (hsv[..., 1] > 100) & (hsv[..., 2] > 120)] = 0
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:  # keep the part standing on this tile (the biggest), drop stray bits
            m = ((lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) * 255).astype(np.uint8)
        from_top = int(cy) - y1
        core = m[max(0, from_top - int(0.5 * tw)) : from_top + int(0.1 * tw)]
        if not conn:  # a lone post is narrower than its slice: judge only the middle
            mid = m.shape[1] // 2
            core = core[:, max(0, mid - int(0.15 * tw)) : mid + int(0.15 * tw) + 1]
        if core.size == 0 or (core > 0).mean() < 0.6:  # most of the post / bar is missing: wrong tile
            cv2.circle(vis, (int(cx), int(cy)), 4, (255, 0, 255), -1)
            continue
        if ghosts:
            outside = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            cv2.floodFill(outside, None, (0, 0), 255)
            m |= cv2.bitwise_not(outside)[1:-1, 1:-1]  # holes: background not reachable from outside
        if conn:  # keep sharp cuts where the bar continues into the next piece
            alpha = cv2.GaussianBlur(m, (3, 1), 0)
        else:
            alpha = cv2.GaussianBlur(m, (3, 3), 0)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        if not conn:
            # A "lone" wall with a run carrying on one tile further along the same line is a run's end
            # whose neighbour was missed: its bar would be cut off. Posts standing one tile beside a run
            # (or next to other posts) are real lone posts.
            if any(connections(tiles, x + dx, y)[0] for dx in (-2, 2) if (x + dx, y) in tiles) or \
                    any(connections(tiles, x, y + dy)[1] for dy in (-2, 2) if (x, y + dy) in tiles):
                continue
        ty1 = ys.min()
        rgba = np.dstack([placed[y1:y2, x1:x2], alpha])[ty1:]
        name = f"{source}_{len(pieces) - first + 1:03d}.png"
        cv2.imwrite(str(out / name), rgba)
        bx, by = grid.to_px([(x + 1, y + 1)])[0]  # bottom corner of the tile
        pieces.append({
            "file": name, "tile": [x, y], "axis": axis, "conn": list(conn),
            "level": f"{source}:{_level(placed, mask, grid, x, y)}", "source": source, "tile_width": float(tw),
            "offset": [float((x1 - bx) / tw), float((y1 + ty1 - by) / tw)],
        })
        cv2.rectangle(vis, (x1, y1 + int(ty1)), (x2, y2), (0, 255, 0), 1)
    meta_path.write_text(json.dumps(pieces, indent=1))
    cv2.imwrite(str(out / f"tiles_{source}.jpg"), vis)
    return pieces[first:]


# ---------------------------------------------------------------------------
# use in the generator
# ---------------------------------------------------------------------------


@dataclass
class Piece:
    rgba: np.ndarray
    tile_width: float
    offset: tuple[float, float]


def load_pieces(path: Path = WALLS) -> dict | None:
    """{level: {(axis, conn): [Piece, ...]}} or None if no walls were extracted."""
    meta_path = path / "walls.json"
    if not meta_path.exists():
        return None
    out: dict = {}
    for m in json.loads(meta_path.read_text()):
        rgba = cv2.imread(str(path / m["file"]), cv2.IMREAD_UNCHANGED)
        out.setdefault(m["level"], {}).setdefault((m["axis"], tuple(m["conn"])), []).append(
            Piece(rgba, m["tile_width"], tuple(m["offset"])))
    return out


def pieces_for(level_pieces: dict, cx_conn: tuple, cy_conn: tuple, rng: random.Random) -> list[Piece] | None:
    """Pieces to stack for a wall with these neighbours, or None if this level can't draw it."""
    if not cx_conn and not cy_conn:
        opts = level_pieces.get((None, ()))
        return [rng.choice(opts)] if opts else None
    out = []
    for axis, conn in (("x", cx_conn), ("y", cy_conn)):
        if conn:
            opts = level_pieces.get((axis, conn))
            if not opts:
                return None
            out.append(rng.choice(opts))
    return out


def wall_layout(rng: random.Random, margin: int) -> set[tuple[int, int]]:
    """Walled compounds like real bases: an outer ring split into compartments, with a few gaps."""
    size = rng.randint(26, min(38, GRID_SIZE - 2 * margin))
    x0 = rng.randint(margin, GRID_SIZE - margin - size)
    y0 = rng.randint(margin, GRID_SIZE - margin - size)
    walls: set[tuple[int, int]] = set()

    def ring(ax, ay, bx, by):
        for x in range(ax, bx + 1):
            walls.update({(x, ay), (x, by)})
        for y in range(ay, by + 1):
            walls.update({(ax, y), (bx, y)})

    ring(x0, y0, x0 + size - 1, y0 + size - 1)
    # split into compartments (binary space partition), compartments at least 4 tiles wide
    boxes = [(x0, y0, x0 + size - 1, y0 + size - 1)]
    for _ in range(rng.randint(7, 16)):
        ax, ay, bx, by = boxes.pop(rng.randrange(len(boxes)))
        if bx - ax >= by - ay and bx - ax >= 9:
            s = rng.randint(ax + 4, bx - 4)
            walls.update((s, y) for y in range(ay, by + 1))
            boxes += [(ax, ay, s, by), (s, ay, bx, by)]
        elif by - ay >= 9:
            s = rng.randint(ay + 4, by - 4)
            walls.update((x, s) for x in range(ax, bx + 1))
            boxes += [(ax, ay, bx, s), (ax, s, bx, by)]
        else:
            boxes.append((ax, ay, bx, by))
    # a few short spurs and loose walls outside, and some gaps
    for _ in range(rng.randint(0, 4)):
        x, y = rng.randint(margin, GRID_SIZE - margin - 1), rng.randint(margin, GRID_SIZE - margin - 1)
        dx, dy = rng.choice([(1, 0), (0, 1)])
        walls.update((x + dx * i, y + dy * i) for i in range(rng.randint(1, 6))
                     if x + dx * i < GRID_SIZE and y + dy * i < GRID_SIZE)
    for w in list(walls):
        if rng.random() < 0.02:
            walls.discard(w)
    # single walls dotted around, as real TH19 bases use them (inside compartments and outside)
    for _ in range(rng.choice([0, rng.randint(5, 15), rng.randint(15, 40)])):
        x, y = rng.randint(margin, GRID_SIZE - margin - 1), rng.randint(margin, GRID_SIZE - margin - 1)
        if not any((x + dx, y + dy) in walls for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            walls.add((x, y))
    return walls


def main() -> None:
    sys.path.insert(0, str(HERE))
    from synth import _moved_grid, align, grid_for

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("empty", type=Path)
    e.add_argument("placed", type=Path)
    e.add_argument("--like", type=Path, help="earlier screenshot of the same scenery with known corners (corners.json)")
    e.add_argument("--corners", type=Path, default=HERE / "input" / "corners.json")
    e.add_argument("--threshold", type=int, default=28,
                   help="colour change that counts as wall; raise it (e.g. 60) if wall shadows get picked up")
    e.add_argument("--ghosts", action="store_true", help="the walls shot shows blue ghost squares of buildings")
    e.add_argument("--model", help="pick wall tiles with this detector instead of the screenshot diff")
    e.add_argument("--ignore", help="tile box x1,y1,x2,y2 to leave out (a building that's only in the empty shot)")
    a = ap.parse_args()
    corners = json.loads(a.corners.read_text())
    empty, placed = load_image(a.empty), load_image(a.placed)
    if a.empty.name in corners:
        grid = grid_for(empty, corners[a.empty.name])
    elif a.like:
        ref = load_image(HERE / "input" / a.like.name if not a.like.exists() else a.like)
        grid = _moved_grid(grid_for(ref, corners[a.like.name]), align(ref, empty))
    else:
        grid = grid_for(empty)
    ignore = tuple(int(v) for v in a.ignore.split(",")) if a.ignore else None
    model_tiles = tiles_from_model(placed, grid, a.model) if a.model else None
    if model_tiles is not None:
        # the model rarely sees lone posts yet: add isolated tiles the screenshot diff finds
        diff_tiles, _ = wall_tiles(empty, placed, grid, max(a.threshold, 60))
        for x, y in diff_tiles:
            if not any(max(abs(x - ox), abs(y - oy)) <= 2 for ox, oy in diff_tiles | set(model_tiles) if (ox, oy) != (x, y)):
                model_tiles[(x, y)] = 0  # no box top known: don't trim
    pieces = extract(empty, placed, grid, source=a.placed.stem, threshold=a.threshold, ghosts=a.ghosts, ignore=ignore,
                     model_tiles=model_tiles)
    kinds: dict = {}
    for p in pieces:
        k = f"{p['level']} {p['axis'] or 'lone'} {p['conn']}"
        kinds[k] = kinds.get(k, 0) + 1
    print(f"{len(pieces)} wall pieces -> {WALLS}")
    for k, v in sorted(kinds.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
