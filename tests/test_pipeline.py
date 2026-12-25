from pathlib import Path

import numpy as np
import pytest

from basebot.catalogue import GRID_SIZE
from basebot.detect import GhostWallDetector, snap_box
from basebot.frames import load_image
from basebot.grid import GridNotFound, detect_grid
from basebot.layout import Building, Layout
from basebot.pipeline import Scanner
from basebot.placement import Candidate, place
from basebot.render import render_layout

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def edit_mode():
    return load_image(FIX / "edit_mode.webp")


@pytest.fixture(scope="module")
def grid(edit_mode):
    return detect_grid(edit_mode)


def test_grid_corners_match_lawn(grid):
    # Hand-measured corners of the lawn in the fixture screenshot (1500x1250).
    expected = {"top": (808, 8), "left": (133, 512), "right": (1485, 512)}
    for name, (ex, ey) in expected.items():
        x, y = getattr(grid, name)
        assert abs(x - ex) < 12 and abs(y - ey) < 12, f"{name} corner off: {(x, y)} vs {(ex, ey)}"


def test_grid_round_trip(grid):
    tiles = np.array([[0, 0], [10.5, 3.25], [44, 44], [22, 22]])
    back = grid.to_tile(grid.to_px(tiles))
    assert np.allclose(back, tiles, atol=1e-2)


def test_ghost_walls(edit_mode, grid):
    walls = GhostWallDetector().detect(edit_mode, grid)
    assert 320 <= len(walls) <= 360
    cells = {(w.x, w.y) for w in walls}
    # Staircase walls must stay one tile wide: no 2x2 solid blocks of walls.
    blocks = [(x, y) for x, y in cells if {(x + 1, y), (x, y + 1), (x + 1, y + 1)} <= cells]
    assert len(blocks) <= 2


def test_snap_box_bottom_corner(grid):
    # A 3x3 building at tile (10, 20): bottom corner of its footprint is tile (13, 23).
    bx, by = grid.to_px([(13, 23)])[0]
    w = grid.tile_width_px * 3
    assert snap_box(grid, (bx - w / 2, by - 80, bx + w / 2, by), "x_bow") == (10, 20)


def test_scanner_end_to_end(tmp_path):
    result = Scanner.default().scan(FIX / "edit_mode.webp", title="test")
    assert result.layout.buildings
    assert result.overlay_png()[:4] == b"\x89PNG"


def test_layout_json_round_trip():
    lay = Layout([Building("town_hall", 20, 20, 17), Building("wall", 0, 0)], title="t")
    again = Layout.from_json(lay.to_json())
    assert again.to_dict() == lay.to_dict()
    occ = again.occupancy()
    assert occ.shape == (GRID_SIZE, GRID_SIZE) and np.count_nonzero(occ) == 16 + 1


def test_render_has_expected_size():
    img = render_layout(Layout([Building("town_hall", 20, 20, 17)]), cell=10, margin=10)
    assert img.size == (GRID_SIZE * 10 + 20, GRID_SIZE * 10 + 20 + 40)


def _hue_shift(img, deg):
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    hsv[..., 0] = (hsv[..., 0] + deg // 2) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize(
    "variant,scale",
    [("original", 1.0), ("sand", 1.0), ("zoom_out", 0.7), ("zoom_in", 1.25)],
)
def test_line_grid_without_colour_assumptions(edit_mode, variant, scale):
    """The colour-free detector must not depend on the classic green lawn or on zoom."""
    import cv2

    from basebot.grid import line_grid

    img = edit_mode
    if variant == "sand":
        img = _hue_shift(img, 60)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = line_grid(img)
    expected = np.array([(808, 7), (1485, 512), (810, 1017), (132, 512)]) * scale
    got = np.array([g.top, g.right, g.bottom, g.left])
    assert np.abs(got - expected).max() < 8 * scale


# ---- corner labels / corner model plumbing ---------------------------------

SCN = FIX / "sceneries"


def test_scenery_corner_labels_are_consistent():
    """All 13 sceneries show the same base, so labels must be the same rhombus up to zoom/pan."""
    import json

    from basebot.corners import KEYPOINTS

    labels = json.loads((SCN / "corners.json").read_text())
    assert len(labels) == 13
    for name, c in labels.items():
        assert (SCN / name).exists(), name
        t, r, b, l = (np.array(c[k]) for k in KEYPOINTS)
        assert np.allclose(t + b, l + r, atol=2), f"{name}: not a parallelogram"
        width, height = r[0] - l[0], b[1] - t[1]
        assert abs(height / width - 0.751) < 0.01, f"{name}: wrong isometric aspect"


def test_grid_from_keypoints_rebuilds_hidden_corner():
    from basebot.corners import grid_from_keypoints

    kp = np.array([[500, 100, 0.9], [900, 400, 0.9], [500, 700, 0.05], [100, 400, 0.9]])
    g = grid_from_keypoints(kp)
    assert np.allclose(g.bottom, (500, 700))
    kp[1, 2] = 0.05
    with pytest.raises(Exception):
        grid_from_keypoints(kp)


def test_corner_dataset_label_line():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "corners"))
    from export_dataset import label_line

    line = label_line({"top": [500, 100], "right": [900, 400], "bottom": [500, 700], "left": [100, 400]}, 1000, 800, pad=0)
    vals = line.split()
    assert vals[0] == "0" and len(vals) == 1 + 4 + 4 * 3
    assert [float(v) for v in vals[1:5]] == pytest.approx([0.5, 0.5, 0.8, 0.75])
    assert [float(v) for v in vals[5:8]] == pytest.approx([0.5, 0.125, 2])


def test_scanner_falls_back_to_corner_model():
    """The corner model is the last resort: used when the lawn detector and the lattice fit can't work."""
    from basebot.grid import VillageGrid

    class FakeCorners:
        def predict(self, image):
            return VillageGrid((808, 7), (1485, 512), (810, 1017), (132, 512))

    s = Scanner([GhostWallDetector()], corner_model=FakeCorners())
    r = s.scan_frame(np.full((1100, 1600, 3), 40, np.uint8))  # no lawn, no detections
    assert r.grid.top == (808, 7)
    # on the classic lawn the lawn detector wins over the (rougher) corner model
    r = s.scan(FIX / "edit_mode.webp")
    assert r.grid.top != (808, 7) and len(r.layout.buildings) > 300


def test_second_base_label():
    """Held-out base (different base, different scenery) used to check the corner model generalises."""
    import json

    labels = json.loads((FIX / "bases" / "corners.json").read_text())
    c = labels["ruins_base2.webp"]
    width = c["right"][0] - c["left"][0]
    height = c["bottom"][1] - c["top"][1]
    assert abs(height / width - 0.751) < 0.01
    assert (FIX / "bases" / "ruins_base2.webp").exists()


def test_bot_scan_attachment_returns_blueprint_layout():
    """What /scan does with an uploaded file: scan it and render a blueprint."""
    import asyncio

    from basebot.bot import scan_attachment
    from basebot.render import render_png_bytes

    class Att:  # stands in for a discord.Attachment
        filename = "edit_mode.webp"
        size = (FIX / "edit_mode.webp").stat().st_size

        async def read(self):
            return (FIX / "edit_mode.webp").read_bytes()

    result = asyncio.run(scan_attachment(Scanner.default(), Att(), "test"))
    assert len(result.layout.buildings) > 300
    assert render_png_bytes(result.layout)[1:4] == b"PNG"

    class Bad(Att):
        filename = "notes.txt"

    with pytest.raises(ValueError, match="can.t read"):
        asyncio.run(scan_attachment(Scanner.default(), Bad(), ""))



def _base(seed=0):
    """A made-up base's candidates: some buildings and a ring of walls."""
    from basebot.placement import Candidate

    rng = np.random.default_rng(seed)
    out = [Candidate("wall", float(x), float(y), confidence=0.9)
           for x in range(8, 36) for y in (8, 35)] + \
          [Candidate("wall", float(x), float(y), confidence=0.9) for y in range(9, 35) for x in (8, 35)]
    for t in ("cannon", "archer_tower", "mortar", "air_defense", "x_bow", "gold_mine"):
        for _ in range(3):
            out.append(Candidate(t, float(rng.integers(10, 32)), float(rng.integers(10, 32)), confidence=0.8))
    return out


def test_align_finds_the_shift_and_the_fraction():
    from basebot.multiscan import align, shifted

    ref = _base()
    # another screenshot: part of the base, its grid 3 tiles right, 2 up and 0.3 of a tile off
    other = shifted([c for c in ref if c.fx < 25], -3.3, 2.2)
    a = align(ref, other, 0.35)
    assert (a.dx, a.dy) == (3, -2)
    assert abs(a.sx - 3.3) < 1e-6 and abs(a.sy + 2.2) < 1e-6
    assert align(ref, _base(seed=5)[60:], 0.35) is None  # another base: no clear match
    assert align(ref, other[:2], 0.35) is None  # too little in view to tell


def test_centring_and_moved_grid_place_split_screenshots(grid):
    from basebot.multiscan import shifted
    from basebot.pipeline import centring_shift, moved_grid

    base = _base()  # spans tiles 8..35, centred: no shift needed
    assert centring_shift(base, 0.35) == (0, 0)
    # A top half alone, centred in its own room, sits off; the halves together don't.
    top = [c for c in base if c.fy < 22]
    assert centring_shift(top, 0.35) != (0, 0)
    assert centring_shift(shifted(base, 4, -3), 0.35) == (-4, 3)
    # Two buildings read past the edge don't pull along a base as wide as the village.
    wide = [Candidate("x_bow", float(x), float(y), confidence=0.9)
            for i in range(0, 42, 3) for x, y in ((i, 0), (i, 41), (0, i), (41, i))]
    for c in [c for c in wide if c.fx == 41][3:5]:
        c.fx += 1.4
    assert centring_shift(wide, 0.35) == (0, 0)
    # Moving the grid by (ox, oy) keeps a shifted candidate on the same pixel.
    moved = moved_grid(grid, 4, -3)
    px = grid.to_px([(10, 12)])
    assert np.allclose(moved.to_px([(14, 9)]), px, atol=0.5)


def test_merge_keeps_the_reference_and_only_fills_its_gaps():
    from basebot.multiscan import merge
    from basebot.placement import Candidate

    ref = [Candidate("cannon", 10.1, 10.0, confidence=0.4), Candidate("wall", 20.0, 20.0, confidence=0.9)]
    a = [Candidate("archer_tower", 10.0, 10.2, confidence=0.95),  # where the reference saw a cannon: ignored
         Candidate("mortar", 30.0, 30.0, confidence=0.5),  # a gap: added
         Candidate("wall", 44.0, 3.0, confidence=0.9)]  # off the grid: ignored
    b = [Candidate("mortar", 30.3, 29.9, confidence=0.7),  # the same mortar again: one, at the higher confidence
         Candidate("wall", 21.0, 20.0, confidence=0.2)]  # a gap: added
    out, added = merge([ref, a, b])
    assert out[:2] == ref and added == 2
    mortar = next(c for c in out if c.type == "mortar")
    assert mortar.confidence == 0.7 and 30.0 < mortar.fx < 30.3
    assert {(c.type, round(c.fx), round(c.fy)) for c in out[2:]} == {("mortar", 30, 30), ("wall", 21, 20)}
    assert merge([ref]) == (ref, 0)


def test_scan_frames_reads_screenshots_together(edit_mode):
    s = Scanner([GhostWallDetector()])
    one = s.scan_frame(edit_mode)
    noise = np.random.default_rng(1).integers(0, 255, edit_mode.shape, np.uint8)
    both = s.scan_frames([edit_mode, edit_mode.copy(), noise])
    assert {(b.type, b.x, b.y) for b in both.layout.buildings} == {(b.type, b.x, b.y) for b in one.layout.buildings}
    assert both.notes[0].startswith("Read 2 screenshots together") and "added 0 things" in both.notes[0]
    assert any(n.startswith("Screenshot 3 left out") for n in both.notes)
    with pytest.raises(GridNotFound):  # nothing to place a close-up on
        s.scan_frames([noise, noise.copy()])


def test_bot_scans_several_attachments_together():
    import asyncio

    from basebot.bot import scan_attachment

    calls = []

    class FakeScanner:
        def scan(self, path, title):
            calls.append(("one", path.suffix))

        def scan_paths(self, paths, title):
            calls.append(("several", [p.suffix for p in paths]))

    class Att:
        def __init__(self, name):
            self.filename, self.size = name, 10

        async def read(self):
            return b"x"

    asyncio.run(scan_attachment(FakeScanner(), Att("a.png"), ""))
    asyncio.run(scan_attachment(FakeScanner(), [Att("a.png"), Att("b.jpg")], ""))
    assert calls == [("one", ".png"), ("several", [".png", ".jpg"])]
    with pytest.raises(ValueError, match="can.t read"):
        asyncio.run(scan_attachment(FakeScanner(), [Att("a.png"), Att("b.txt")], ""))


def test_classic_lawn_in_normal_view():
    """Normal (non-edit) view has no tile lines: the grid comes from the lawn diamond's edge."""
    from basebot.grid import lawn_rhombus

    img = load_image(FIX / "bases" / "classic_normal.webp")
    g = lawn_rhombus(img)
    expected = {"top": (585.6, 75.8), "right": (1010.4, 394.8), "bottom": (585.9, 712.3), "left": (161.2, 393.3)}
    tile = (expected["right"][0] - expected["left"][0]) / 44
    for name, ex in expected.items():
        assert np.linalg.norm(np.array(getattr(g, name)) - ex) < tile, name
    assert detect_grid(img).top == pytest.approx(g.top)


# ---- fake-base generator (training/synth) ----------------------------------


def _draw_building(img, grid, x, y, size, colour):
    """A crude 'building': its footprint diamond plus a block rising above it."""
    import cv2

    t, r, b, l = grid.to_px([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])
    rise = grid.tile_width_px * size * 0.6
    cv2.fillPoly(img, [np.int32([t, r, b, l])], colour)
    cv2.fillPoly(img, [np.int32([l, l - (0, rise), r - (0, rise), r, b])], tuple(int(c * 0.7) for c in colour))
    return None


def test_synth_extract_and_generate(tmp_path):
    import sys

    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "synth"))
    import synth

    empty = load_image(FIX / "edit_mode.webp")
    grid = detect_grid(empty)
    placed = empty.copy()
    spots = [(10, 12, 4, (40, 40, 200)), (25, 10, 3, (200, 60, 30)), (15, 28, 2, (30, 180, 220))]
    for x, y, s, c in spots:
        _draw_building(placed, grid, x, y, s, c)
    cv2.imwrite(str(tmp_path / "empty.png"), empty)
    cv2.imwrite(str(tmp_path / "placed.png"), placed)

    sprites_dir = tmp_path / "sprites"
    n = synth.extract(tmp_path / "empty.png", [tmp_path / "placed.png"], sprites_dir)
    assert n == 3
    assert (sprites_dir / "numbered_placed.png").exists()

    # Cut-outs are numbered top to bottom: town hall (y=12), cannon (y=10)... sort by blob bottom.
    (sprites_dir / "names.txt").write_text("1 cannon\n2 town_hall (note)\n3 inferno_tower\n")
    sprites = synth.load_sprites(sprites_dir)
    assert set(sprites) == {"cannon", "town_hall", "inferno_tower"}

    out = tmp_path / "dataset"
    boxes = synth.generate(4, [(empty, grid)], sprites, out, val_share=0.0)
    assert boxes > 4
    labels = sorted((out / "labels" / "train").glob("synth_*.txt"))
    assert len(labels) == 4
    for f in labels:
        for line in f.read_text().split("\n"):
            if line:
                cls, *xywh = line.split()
                from basebot.catalogue import CLASS_NAMES

                assert CLASS_NAMES[int(cls)] in sprites
                assert all(0 <= float(v) <= 1 for v in xywh)


def test_synth_pasted_building_snaps_to_its_tile():
    """A cut-out pasted at tile (x, y) must be read back by snap_box at the same tile."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "synth"))
    import random

    import synth

    empty = load_image(FIX / "edit_mode.webp")
    grid = detect_grid(empty)
    placed = empty.copy()
    _draw_building(placed, grid, 20, 20, 3, (40, 40, 200))
    blob = synth.find_blobs(empty, placed, grid)[0]
    rgba, (ox, oy) = synth.cut_sprite(placed, blob)
    x1, y1, x2, y2, _ = blob
    gx, gy = grid.to_tile([((x1 + x2) / 2, y2)])[0]
    cx, cy = grid.to_px([(round(gx), round(gy))])[0]
    sp = synth.Sprite("cannon", rgba, grid.tile_width_px, ((ox - cx) / grid.tile_width_px, (oy - cy) / grid.tile_width_px))
    _, boxes = synth.render_base(empty, grid, [("cannon", 7, 30)], {"cannon": [sp]}, random.Random(0))
    _, bx1, by1, bx2, by2 = boxes[0]
    assert snap_box(grid, (bx1, by1, bx2, by2), "cannon") == (7, 30)


def test_place_keeps_most_confident_up_to_th19_count():
    cs = [Candidate("x_bow", 4 * i, 0, confidence=c) for i, c in enumerate([0.5, 0.9, 0.4, 0.8, 0.7, 0.3])]
    cs += [Candidate("cannon", 0, 5, confidence=0.99)]
    cs += [Candidate("wall", i, 9) for i in range(10)]
    kept = place(cs, sure_conf=0.35).buildings
    xbows = sorted(b.confidence for b in kept if b.type == "x_bow")
    assert xbows == [0.5, 0.7, 0.8, 0.9]
    assert not any(b.type == "cannon" for b in kept)
    assert sum(b.type == "wall" for b in kept) == 10


def test_place_never_overlaps():
    rng = np.random.default_rng(0)
    types = ["x_bow", "air_defense", "gold_mine", "hidden_tesla", "town_hall", "army_camp", "wall"]
    cs = [Candidate(str(rng.choice(types)), *rng.uniform(0, 40, 2), confidence=float(rng.uniform(0.05, 1)))
          for _ in range(400)]
    layout = Layout(buildings=place(cs, sure_conf=0.35).buildings)
    assert layout.buildings and not layout.overlaps()


def test_place_nudges_confident_building_one_tile():
    # Second x_bow snapped onto the first's last column; it was really one tile further right.
    cs = [Candidate("x_bow", 10, 10, confidence=0.9), Candidate("x_bow", 12.4, 10, confidence=0.8)]
    r = place(cs, sure_conf=0.35)
    assert sorted((b.x, b.y) for b in r.buildings) == [(10, 10), (13, 10)]
    assert r.nudged == 1 and r.dropped_overlap == 0


def test_place_low_confidence_only_fills_empty_slots():
    cs = [Candidate("town_hall", 20, 20, confidence=0.9),
          Candidate("town_hall", 5, 5, confidence=0.1),   # TH slot already taken
          Candidate("air_defense", 20.5, 21, confidence=0.1),  # sits on the TH, not moved
          Candidate("air_defense", 30, 30, confidence=0.1)]  # fills an empty slot
    r = place(cs, sure_conf=0.35)
    assert sorted((b.type, b.x, b.y) for b in r.buildings) == [("air_defense", 30, 30), ("town_hall", 20, 20)]
    assert r.filled == 1 and r.nudged == 0
    assert r.missing["air_defense"] == 4 and "town_hall" not in r.missing


def test_place_removes_walls_only_when_building_cannot_move():
    # Wall in the middle of the TH: no one-tile move clears it, so the wall goes.
    cs = [Candidate("wall", 21, 21), Candidate("wall", 30, 30), Candidate("town_hall", 20, 20, confidence=0.5)]
    r = place(cs, sure_conf=0.35)
    assert sorted((b.type, b.x, b.y) for b in r.buildings) == [("town_hall", 20, 20), ("wall", 30, 30)]
    assert r.walls_removed == 1


def test_place_moves_building_off_wall_line():
    # x_bow snapped one tile too far right, onto a wall line along its edge: the walls stay.
    cs = [Candidate("wall", 13, y, confidence=0.5) for y in (10, 11, 12)]
    cs += [Candidate("x_bow", 10.6, 10, confidence=0.9)]
    r = place(cs, sure_conf=0.35)
    assert ("x_bow", 10, 10) in {(b.type, b.x, b.y) for b in r.buildings}
    assert sum(b.type == "wall" for b in r.buildings) == 3
    assert r.nudged == 1 and r.walls_removed == 0


def test_place_a_doubtful_wall_does_not_push_a_building_onto_the_next():
    # Scan 602f66b2fece475b: a bit of the tower read as a wall moved the tower a tile, onto the
    # gold storage's spot, and the storage was dropped.
    cs = [Candidate("wall", x, 20, confidence=0.7) for x in range(11, 18)]  # the wall line above them
    cs += [Candidate("wall", 17.1, 23.06, confidence=0.547), Candidate("wall", 17.06, 24.01, confidence=0.791),
           Candidate("firecracker_tower", 15.096, 20.747, confidence=0.954),
           Candidate("gold_storage", 12.279, 20.803, confidence=0.883)]
    r = place(cs, sure_conf=0.35)
    assert [(b.type, b.x, b.y) for b in r.buildings if b.type != "wall"] == [
        ("firecracker_tower", 15, 21), ("gold_storage", 12, 21)]
    assert {(b.x, b.y) for b in r.buildings if b.type == "wall"} == {(x, 20) for x in range(11, 18)} | {(17, 24)}
    assert r.walls_removed == 1 and r.nudged == 0 and r.dropped_overlap == 0


@pytest.mark.parametrize("wall_conf, fx, n_walls", [
    (0.8, 10.0, 1),  # a wall seen about as surely as the building
    (0.4, 9.6, 1),  # a building read between two tiles
    (0.4, 10.0, 2),  # two walls: a line, not a stray reading
])
def test_place_otherwise_moves_the_building_and_keeps_the_wall(wall_conf, fx, n_walls):
    cs = [Candidate("wall", 12, 10 + i, confidence=wall_conf) for i in range(n_walls)]
    r = place(cs + [Candidate("x_bow", fx, 10, confidence=0.9)], sure_conf=0.35)
    assert ("x_bow", 9, 10) in {(b.type, b.x, b.y) for b in r.buildings}
    assert sum(b.type == "wall" for b in r.buildings) == n_walls
    assert r.nudged == 1 and r.walls_removed == 0


def test_place_leaves_out_what_is_read_outside_the_village():
    """Two walls read in the scenery were put on the village's edge, which moved the Laboratory there."""
    seen = [Candidate("laboratory", 14.9, -0.1, confidence=0.95),
            Candidate("wall", 15.0, -4.0, confidence=0.5), Candidate("wall", 16.0, -4.0, confidence=0.4)]
    assert [(b.type, b.x, b.y) for b in place(seen, sure_conf=0.35).buildings] == [("laboratory", 15, 0)]


def test_place_closes_short_wall_gaps_only():
    line = [Candidate("wall", x, 10, confidence=0.8) for x in (0, 1, 2, 6, 7)]  # gap at 3..5
    weak = [Candidate("wall", x, 10, confidence=0.1) for x in (3, 4, 5)]
    lone = [Candidate("wall", 20, 20, confidence=0.1)]  # nothing to connect to
    r = place(line + weak + lone, sure_conf=0.35)
    walls = {(b.x, b.y) for b in r.buildings if b.type == "wall"}
    assert walls == {(x, 10) for x in range(8)}
    assert r.walls_filled == 3 and r.missing["wall"] == 350 - 8


def test_place_gap_fill_keeps_walls_one_tile_wide():
    # (5, 6) sits between two walls, but filling it would make a 2x2 block with the row above.
    sure = [Candidate("wall", x, y, confidence=0.9) for x, y in ((4, 6), (6, 6), (4, 5), (5, 5))]
    r = place(sure + [Candidate("wall", 5, 6, confidence=0.1)], sure_conf=0.35)
    assert (5, 6) not in {(b.x, b.y) for b in r.buildings}
    assert r.walls_filled == 0


def test_place_caps_walls():
    cs = [Candidate("wall", i % 44, i // 44 * 2, confidence=0.9) for i in range(400)]
    assert sum(b.type == "wall" for b in place(cs, sure_conf=0.35).buildings) == 350


def mortars(cs):
    r = place(cs, sure_conf=0.35)
    return sorted((b.type, b.x, b.y) for b in r.buildings), r


def test_place_a_fourth_mortar_is_the_multi_mortar():
    # The model reads a Multi Mortar as a Mortar: four confident ones used to lose the weakest.
    four = [Candidate("mortar", 10 * i, 5, confidence=c) for i, c in enumerate([0.95, 0.94, 0.93, 0.92])]
    got, r = mortars(four)  # nothing says which: the least sure
    assert got == [("mortar", 0, 5), ("mortar", 10, 5), ("mortar", 20, 5), ("multi_mortar", 30, 5)]
    assert "mortar" not in r.missing and "multi_mortar" not in r.missing
    four[1].multi = 0.03  # a faint Multi Mortar box on the same spot does
    assert mortars(four)[0] == [("mortar", 0, 5), ("mortar", 20, 5), ("mortar", 30, 5), ("multi_mortar", 10, 5)]
    # a fifth has no slot left
    assert mortars(four + [Candidate("mortar", 0, 20, confidence=0.9)])[0] == mortars(four)[0]


def test_place_a_seen_multi_mortar_keeps_its_slot():
    four = [Candidate("mortar", 10 * i, 5, confidence=c) for i, c in enumerate([0.95, 0.94, 0.93, 0.92])]
    seen = Candidate("multi_mortar", 0, 20, confidence=0.6)  # less sure than the fourth mortar, but sure
    assert mortars(four + [seen])[0] == [("mortar", 0, 5), ("mortar", 10, 5), ("mortar", 20, 5), ("multi_mortar", 0, 20)]
    # a weak fourth mortar isn't enough to say it's one
    four[3].confidence = 0.2
    assert mortars(four)[0] == [("mortar", 0, 5), ("mortar", 10, 5), ("mortar", 20, 5)]


def stub_yolo(boxes):
    from basebot.detect import YoloDetector

    det = YoloDetector.__new__(YoloDetector)
    det.conf, det.fill_conf = 0.35, 0.05
    det.boxes = lambda image, conf=None: [b for b in boxes if b[2] >= (det.conf if conf is None else conf)]
    return det


def test_faint_multi_mortar_boxes_only_name_a_mortar(grid):
    def box(x, y):
        bx, by = grid.to_px([(x + 3, y + 3)])[0]
        return (bx - 30, by - 50, bx + 30, by)

    det = stub_yolo([("mortar", box(5, 5), 0.9), ("multi_mortar", box(5, 5), 0.02), ("multi_mortar", box(20, 20), 0.03)])
    [c] = det.candidates(None, grid)  # neither faint box is a building of its own
    assert (c.type, round(c.fx), round(c.fy), c.multi) == ("mortar", 5, 5, 0.02)


def full_width_scan(monkeypatch):
    """The scan of a replay on 2026-12-25 whose base touches all four edges of the village, from
    what the model (buildings_v10) and the lawn reader said."""
    import json

    from basebot import pipeline
    from basebot.grid import VillageGrid

    seen = json.loads((FIX / "full_width_boxes.json").read_text())
    lawn = VillageGrid(**{k: tuple(v) for k, v in seen["lawn"].items()})
    monkeypatch.setattr(pipeline, "detect_grid", lambda image: lawn)
    boxes = [(k, tuple(b), c) for k, b, c in seen["boxes"]]
    return Scanner([stub_yolo(boxes), GhostWallDetector()]).scan_frame(np.zeros((1200, 1600, 3), np.uint8))


def test_scan_of_a_base_as_wide_as_the_village(monkeypatch):
    """The lawn reader misread the scenery and moved the grid a tile, which lost the elixir collector
    at (0, 34) under its neighbour; and the Multi Mortar was read as a fourth Mortar, which lost the
    mortar at (41, 24)."""
    r = full_width_scan(monkeypatch)
    at = {(b.type, b.x, b.y) for b in r.layout.buildings}
    assert {(x, y) for t, x, y in at if t == "elixir_collector"} == {(0, 6), (0, 31), (0, 34), (9, 35), (14, 0), (30, 0), (37, 29)}
    assert {(x, y) for t, x, y in at if t == "mortar"} == {(11, 40), (30, 40), (41, 24)}
    assert {(x, y) for t, x, y in at if t == "multi_mortar"} == {(0, 23)}
    assert not r.layout.overlaps()
    # all that's left to find is what no screenshot shows, and the odd wall
    assert [n for n in r.notes if n.startswith("Not found")] == ["Not found (vs a maxed TH19): 4\N{MULTIPLICATION SIGN} hidden_tesla."]
    assert sum(b.type == "wall" for b in r.layout.buildings) >= 345


def test_scan_takes_out_what_a_type_is_always_read_off_by(monkeypatch):
    """These were read a tile off, or pushed there by a wall: a type's picture isn't centred on its
    footprint, so it's always read a bit to the same side (detect.LEAN), up to half a tile."""
    at = {(b.type, b.x, b.y) for b in full_width_scan(monkeypatch).layout.buildings}
    assert {("town_hall", 20, 33), ("x_bow", 10, 18), ("x_bow", 12, 31), ("dark_elixir_drill", 33, 36),
            ("army_camp", 36, 35), ("gold_mine", 32, 30), ("giga_bomb", 8, 18)} <= at


def test_prelabel_finish_writes_corrected_labels(tmp_path, monkeypatch):
    import importlib.util
    import json

    import cv2

    spec = importlib.util.spec_from_file_location("prelabel", Path(__file__).parents[1] / "training" / "prelabel.py")
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    real, ds = tmp_path / "real", tmp_path / "dataset"
    real.mkdir()
    monkeypatch.setattr(pl, "REAL", real)
    monkeypatch.setattr(pl, "DATASET", ds)
    cv2.imwrite(str(real / "a.png"), np.zeros((100, 200, 3), np.uint8))
    boxes = [{"n": 1, "box": [0, 0, 20, 10], "guess": "x_bow", "conf": 0.9},
             {"n": 2, "box": [50, 50, 70, 60], "guess": "gold_mine", "conf": 0.3},
             {"n": 3, "box": [100, 0, 120, 10], "guess": "cannon", "conf": 0.2}]
    (real / "a_boxes.json").write_text(json.dumps(boxes))
    (real / "a_names.txt").write_text("# comment\n1 x_bow  # 0.90\n2 Elixer-Collector # 0.30\n3 skip\nmissing town_hall near 2\n")
    # an uncorrected names file (exactly what guess wrote) is left out
    cv2.imwrite(str(real / "u.png"), np.zeros((100, 200, 3), np.uint8))
    (real / "u_boxes.json").write_text(json.dumps(boxes))
    (real / "u_names.txt").write_text(pl.guess_text(boxes))
    (real / "a_walls.json").write_text(json.dumps([[10, 20, 14, 30]]))
    pl.finish()
    lines = (ds / "labels" / "val" / "real_a.txt").read_text().split("\n")
    from basebot.catalogue import CLASS_NAMES
    assert lines[0].startswith(f"{CLASS_NAMES.index('x_bow')} 0.050000 0.050000 0.100000 0.100000")
    assert lines[1].startswith(f"{CLASS_NAMES.index('elixir_collector')} ")
    assert lines[2].startswith(f"{CLASS_NAMES.index('wall')} 0.060000 0.250000 ")
    assert lines[3] == ""
    assert (ds / "images" / "val" / "real_a.png").exists()
    assert not (ds / "images" / "val" / "real_u.png").exists()  # untouched guess list left out
    (real / "u_names.txt").unlink()

    # with a split: "a" is trained on (3 copies), "b" is kept apart, and nothing is left in both
    cv2.imwrite(str(real / "b.png"), np.zeros((100, 200, 3), np.uint8))
    (real / "b_boxes.json").write_text(json.dumps(boxes[:1]))
    (real / "b_names.txt").write_text("1 x_bow\n")
    pl.finish(val=["b"], repeat=3)
    assert sorted(p.name for p in (ds / "images" / "train").glob("real_*")) == [
        "real_a_00.png", "real_a_01.png", "real_a_02.png"]
    assert [p.name for p in (ds / "images" / "val").glob("real_*")] == ["real_b.png"]
    assert (ds / "labels" / "train" / "real_a_01.txt").read_text().count("\n") == 3
    pl.finish()  # the split is remembered
    assert [p.name for p in (ds / "images" / "val").glob("real_*")] == ["real_b.png"]


def test_wall_pieces_compose_by_neighbours():
    import random
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "training" / "synth"))
    from walls import Piece, connections, pieces_for, wall_layout

    p = lambda: Piece(np.zeros((4, 4, 4), np.uint8), 30.0, (0.0, 0.0))  # noqa: E731
    level = {("x", (-1, 1)): [p()], ("y", (1,)): [p()], (None, ()): [p()]}
    rng = random.Random(0)
    assert len(pieces_for(level, (-1, 1), (1,), rng)) == 2  # T-junction: one piece per direction
    assert len(pieces_for(level, (), (), rng)) == 1
    assert pieces_for(level, (1,), (), rng) is None  # this level has no end piece facing +x
    walls = wall_layout(random.Random(1), margin=3)
    assert 100 < len(walls) < 400
    assert all(0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE for x, y in walls)
    assert connections({(5, 5), (6, 5), (5, 6)}, 5, 5) == ((1,), (1,))


def test_grid_from_boxes_recovers_known_grid():
    import random

    from basebot.fitgrid import grid_from_boxes
    from basebot.grid import ISO_ASPECT, VillageGrid

    tw = 30.0
    top = (1000.0, 100.0)
    h = tw * ISO_ASPECT
    true = VillageGrid(top, (top[0] + 22 * tw, top[1] + 22 * h), (top[0], top[1] + 44 * h), (top[0] - 22 * tw, top[1] + 22 * h))
    rng = random.Random(1)
    boxes = []
    # a base filling tiles 2..42 (centred): a wall ring plus 3x3 buildings inside, a few pixels of noise
    ring = [(i, j) for i in range(2, 42) for j in (2, 41)] + [(j, i) for i in range(3, 41) for j in (2, 41)]
    for x, y in ring:
        bx, by = true.to_px([(x + 1, y + 1)])[0]
        bx += rng.uniform(-2, 2)
        boxes.append(("wall", (bx - 0.3 * tw, by - tw, bx + 0.3 * tw, by + rng.uniform(-2, 2)), 0.9))
    for _ in range(40):
        x, y = rng.randint(2, 39), rng.randint(2, 39)
        bx, by = true.to_px([(x + 3, y + 3)])[0]
        boxes.append(("x_bow", (bx - 1.5 * tw, by - 3 * tw, bx + 1.5 * tw, by + rng.uniform(-3, 3)), 0.8))
    boxes.append(("wall", (bx, by, bx + 10, by + 10), 0.9))  # a stray detection
    g = grid_from_boxes(boxes)
    assert abs(g.tile_width_px - tw) < 0.3
    err = true.to_tile([g.top, g.right, g.bottom, g.left]) - np.array([[0, 0], [44, 0], [44, 44], [0, 44]])
    assert np.abs(err).max() < 0.5
    # a rough hint at the wrong scale (the lawn reader misreading another scenery) is ignored, and
    # one near enough to be believed doesn't keep the fit from the right size
    for s in (0.5, 0.71):
        wrong = VillageGrid(*((top[0] + (p[0] - top[0]) * s, top[1] + (p[1] - top[1]) * s) for p in (true.top, true.right, true.bottom, true.left)))
        g = grid_from_boxes(boxes, hint=wrong)
        assert abs(g.tile_width_px - tw) < 0.3


@pytest.mark.parametrize("off,misread", [((1, 0), 0), ((0, -6), 0), ((-7, 4), 0), ((49, 18), 0), (None, 2), ((1, 1), 2)])
def test_a_misread_lawn_or_building_cannot_move_a_base_off_the_village(off, misread):
    """A base touching all four edges leaves one place for the grid. A few pixels of noise make it
    look a fraction of a tile too wide, and the misread lawn's place was then taken as it was; and
    two buildings read a tile past the edge pulled everything else a tile over."""
    import random

    from basebot.detect import LEAN
    from basebot.fitgrid import grid_from_boxes
    from basebot.grid import ISO_ASPECT, VillageGrid

    tw, top = 30.0, (1000.0, 100.0)
    h = tw * ISO_ASPECT

    def village(x, y):  # the grid with its top corner on tile (x, y)
        a, b = top[0] + (x - y) * tw / 2, top[1] + (x + y) * h / 2
        return VillageGrid((a, b), (a + 22 * tw, b + 22 * h), (a, b + 44 * h), (a - 22 * tw, b + 22 * h))

    true, rng, boxes = village(0, 0), random.Random(2), []
    lx, ly = LEAN["x_bow"]
    for i in range(0, 42, 3):  # 3x3s all along the four edges
        for x, y in ((i, 0), (i, 41), (0, i), (41, i)):
            past = 1.8 if x == 41 and 9 <= y < 9 + 3 * misread else 0
            bx, by = true.to_px([(x + 3 + lx + past, y + 3 + ly)])[0]
            bx, by = bx + rng.uniform(-4, 4), by + rng.uniform(-4, 4)
            boxes.append(("x_bow", (bx - 1.5 * tw, by - 3 * tw, bx + 1.5 * tw, by), 0.9))
    g = grid_from_boxes(boxes, hint=off and village(*off))
    assert np.abs(true.to_tile([g.top])[0]).max() < 0.3


def test_wall_editor_tiles_and_boxes_round_trip():
    import importlib.util

    from basebot.grid import ISO_ASPECT, VillageGrid

    spec = importlib.util.spec_from_file_location("prelabel", Path(__file__).parents[1] / "training" / "prelabel.py")
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    tw, top = 30.0, (1000.0, 100.0)
    h = tw * ISO_ASPECT
    g = VillageGrid(top, (top[0] + 22 * tw, top[1] + 22 * h), (top[0], top[1] + 44 * h), (top[0] - 22 * tw, top[1] + 22 * h))
    tiles = {(5, 7): None, (6, 7): None, (20, 30): None}
    boxes = pl.tiles_to_walls(g, tiles, height=33)
    assert set(pl.walls_to_tiles(g, boxes)) == set(tiles)
    kept = {(5, 7): [1.0, 2.0, 3.0, 4.0]}  # an existing (model) box is kept as it is
    assert pl.tiles_to_walls(g, kept, 33) == [[1.0, 2.0, 3.0, 4.0]]


def test_blueprint_reads_back():
    from basebot.render import read_blueprint

    layout = Layout(buildings=[
        Building("town_hall", 20, 20), Building("x_bow", 3, 4), Building("hidden_tesla", 30, 30),
        *[Building("wall", x, 10) for x in range(10, 25)], Building("wall", 0, 0), Building("wall", 43, 43),
    ])
    tiles = read_blueprint(render_layout(layout))
    walls = {c for c, cat in tiles.items() if cat == "wall"}
    assert walls == {(b.x, b.y) for b in layout.buildings if b.type == "wall"}
    assert all(tiles[(20 + i, 20 + j)] == "townhall" for i in range(4) for j in range(4))
    assert tiles[(3, 4)] == tiles[(5, 6)] == "defense"
    assert len(tiles) == len(walls) + 16 + 9 + 4
