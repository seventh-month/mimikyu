"""The second look at a finished build: scanned again and compared with what the build reported."""

import json

import cv2
import numpy as np
import pytest

import basebot.recheck as recheckmod
from basebot import looks
from basebot.autobuild import BuildReport, StepResult, read_build_log
from basebot.catalogue import get_type
from basebot.grid import VillageGrid
from basebot.layout import Building, Layout
from basebot.recheck import LEAN, recheck, way
from basebot.remote_build import BuildOutcome, BuildService, summarise
from basebot.tray import IconLibrary

from test_autobuild import LABELS, FakeEditor, make_library  # noqa: F401
from test_autobuild import blank_editor, edit_mode, grid  # noqa: F401

GRID = VillageGrid((800, 60), (1460, 555), (800, 1050), (140, 555))  # 30 px a tile
LAWN = (60, 160, 90)
# Enough buildings on their spots to line the picture up with the plan.
ROWS = [("gold_mine", 6 + 4 * i, 6) for i in range(8)] + [("mortar", 6 + 4 * i, 30) for i in range(8)]


def lawn():
    return np.full((1100, 1600, 3), LAWN, np.uint8)


def tile_box(kind, x, y, conf=0.9, g=GRID):
    """The model's box for a building that stands at (x, y)."""
    size = get_type(kind).size
    lx, ly = LEAN.get(kind, (0, 0))
    px, py = g.to_px([(x + size + lx, y + size + ly)])[0]
    return kind, (px - 40, py - 80, px + 40, py), conf


def draw(img, kind, x, y, g=GRID, size=None):
    size = size or get_type(kind).size
    pts = g.to_px([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])
    cv2.fillPoly(img, [np.rint(pts).astype(np.int32)], (40, 40, 60))


def look(extra_steps, stands, boxes=None, filled=(), g=GRID):
    """Recheck ROWS (all as planned) plus ``extra_steps``; ``stands``: what's really there."""
    steps = [StepResult(k, x, y, "placed") for k, x, y in ROWS] + list(extra_steps)
    final = lawn()
    for k, x, y in [*ROWS, *stands]:
        draw(final, k, x, y, g)
    seen = [tile_box(k, x, y, g=g) for k, x, y in [*ROWS, *(stands if boxes is None else boxes)]]
    return recheck(steps, filled, seen, final, GRID, lawn(), GRID)


def test_a_doubt_is_cleared_when_the_piece_is_there():
    bow, wall = StepResult("x_bow", 20, 18, "misplaced", (21, 18), "probably"), StepResult("wall", 10, 20, "failed")
    found = look([bow, wall], [("x_bow", 20, 18), ("wall", 10, 20)])
    assert bow.status == wall.status == "placed" and bow.landed is None and bow.sure
    assert found.cleared == [bow, wall] and not found.caught


def test_a_piece_a_tile_off_is_caught_with_the_way_to_move_it():
    mine = StepResult("gold_mine", 0, 20, "placed", (0, 20))  # the village's left edge: it often lands one in
    found = look([mine], [("gold_mine", 1, 20)])
    assert (mine.status, mine.landed, mine.note) == ("misplaced", (1, 20), "move it 1 tile up-left")
    assert found.caught == [mine]


def test_bare_lawn_means_nothing_is_there():
    wall, bow = StepResult("wall", 12, 20, "placed"), StepResult("x_bow", 24, 18, "placed")
    tower = StepResult("wizard_tower", 34, 18, "misplaced", (35, 18))
    found = look([wall, bow, tower], [])
    assert [s.status for s in (wall, bow, tower)] == ["failed"] * 3 and wall.note == "nothing is there"
    assert found.caught == [bow, wall]  # the tower was in doubt already


def test_not_seen_is_no_evidence_when_something_is_there():
    castle, wall = StepResult("clan_castle", 20, 18, "placed"), StepResult("wall", 10, 20, "placed")
    doubt = StepResult("spell_tower", 26, 20, "misplaced", (27, 20), "probably")
    found = look([castle, wall, doubt], [("clan_castle", 20, 18), ("wall", 10, 20), ("spell_tower", 26, 20)], boxes=[])
    assert not found.changes and doubt.status == "misplaced" and doubt.note == "probably" and not doubt.sure


def test_a_building_is_never_put_where_another_piece_stands():
    storage = StepResult("elixir_storage", 20, 18, "placed")  # a wall in front stretches its box down
    walls = [StepResult("wall", 23, y, "placed") for y in range(18, 22)]
    stands = [("elixir_storage", 20, 18), *[("wall", 23, y) for y in range(18, 22)]]
    found = look([storage, *walls], stands, boxes=[("elixir_storage", 20.8, 18.1), *stands[1:]])
    assert not found.changes and storage.status == "placed"
    alone = StepResult("elixir_storage", 20, 18, "placed")
    look([alone], [("elixir_storage", 21, 18)], boxes=[("elixir_storage", 20.8, 18.1)])
    assert alone.status == "misplaced"  # the same reading with nothing in the way


def test_a_small_reading_error_is_left_alone():
    tower = StepResult("firecracker_tower", 20, 18, "placed")
    assert not look([tower], [("firecracker_tower", 20, 18)], boxes=[("firecracker_tower", 20.25, 18.63)]).changes


def test_a_building_that_fills_little_of_its_spot_isnt_missing():
    steps = [StepResult(k, x, y, "placed") for k, x, y in ROWS] + [StepResult("air_defense", 20, 18, "placed")]
    final = lawn()
    for k, x, y in ROWS:
        draw(final, k, x, y)
    draw(final, "air_defense", 21, 19, size=1)  # a low-level one: bare all round
    assert not recheck(steps, [], [tile_box(*r) for r in ROWS], final, GRID, lawn(), GRID).changes


def test_what_the_fill_put_down_isnt_taken_for_the_piece_that_failed():
    bow = StepResult("x_bow", 20, 18, "failed", note="refused")
    down = [StepResult("x_bow", 22, 18, "placed")]
    assert not look([bow], [("x_bow", 22, 18)], filled=down).changes
    look([bow], [("x_bow", 22, 18)])  # nothing filled in: it's the piece itself, two tiles off
    assert bow.status == "misplaced" and bow.landed == (22, 18)


def test_a_view_that_moved_for_the_last_picture_is_followed():
    moved = VillageGrid(*(tuple(p) for p in GRID.to_px([(1.5, 0), (45.5, 0), (45.5, 44), (1.5, 44)])))
    wall, gone = StepResult("wall", 12, 20, "failed"), StepResult("wall", 14, 22, "placed")
    look([wall, gone], [("wall", 12, 20)], g=moved)
    assert wall.status == "placed" and gone.status == "failed"


def test_a_picture_that_doesnt_match_the_plan_isnt_judged():
    steps = [StepResult(k, x, y, "placed") for k, x, y in ROWS]
    assert recheck(steps, [], [tile_box(*r) for r in ROWS[:5]], lawn(), GRID, lawn(), GRID) is None
    assert all(s.status == "placed" for s in steps)


def test_a_multi_mortar_is_the_mortar_the_build_put_down():
    mortar = StepResult("mortar", 20, 18, "misplaced", (21, 18))
    look([mortar], [("multi_mortar", 20, 18)])
    assert mortar.status == "placed"


@pytest.mark.parametrize("move, text", [((-1, 0), "1 tile up-left"), ((0, -2), "2 tiles up-right"), ((1, 1), "1 tile down"),
                                        ((-1, 2), "1 tile up-left and 2 tiles down-left")])
def test_the_way_to_move_a_piece(move, text):
    assert way(*move) == text


def test_directions_match_the_screen():
    here = GRID.to_px([(20, 20)])[0]
    for (dx, dy), name in recheckmod.WAYS.items():
        x, y = GRID.to_px([(20 + dx, 20 + dy)])[0] - here
        assert ("right" in name, "left" in name, "down" in name, "up" in name) == (x > 1, x < -1, y > 1, y < -1), name


def test_the_build_log_is_corrected_for_resume():
    mine, wall = StepResult("gold_mine", 0, 20, "placed", (0, 20)), StepResult("wall", 12, 20, "placed")
    ok = StepResult("wall", 14, 20, "failed")
    found = look([mine, wall, ok], [("gold_mine", 1, 20), ("wall", 14, 20)])
    text = ("[1/3] gold_mine -> (0, 20): placed\n[2/3] wall -> (12, 20): placed\n[3/3] wall -> (14, 20): failed\n"
            + "\n".join(found.log_lines()))
    assert sorted(read_build_log(text)) == [("gold_mine", 0, 20, (1, 20)), ("wall", 14, 20, (14, 20))]


def test_the_summary_and_the_cards_say_what_was_found(tmp_path):
    mine, wall = StepResult("gold_mine", 0, 20, "placed"), StepResult("wall", 12, 20, "placed")
    bow = StepResult("x_bow", 20, 18, "misplaced", (21, 18))
    found = look([mine, wall, bow], [("gold_mine", 1, 20), ("x_bow", 20, 18)])
    steps = [mine, wall, bow]
    text, left = summarise(Layout([Building("town_hall", 5, 5)]), BuildReport(steps), IconLibrary(tmp_path), 12.0,
                           rechecked=found)
    assert left == ["Gold Mine at (0, 20): move it 1 tile up-left", "Wall at (12, 20): nothing is there"]
    assert "2 the build had wrong and 1 in doubt that are on their spot" in text and "possibly a tile off" not in text
    e = looks.targets_embed(steps, "t.jpg", rechecked=True)
    assert "**2** missed their spot" in e.description and "scanned the finished base again" in e.description
    card = looks.result_embed("Base", BuildOutcome(BuildReport(steps), text, tmp_path, b"", b"", 12.0, left))
    fields = {f.name.split(" ", 1)[1]: f.value for f in card.fields}
    assert "move it 1 tile up-left" in fields["Place by hand (2)"] and not any("Worth a look" in n for n in fields)
    doubt = [StepResult("x_bow", 20, 18, "misplaced", (21, 18))]
    assert "may have missed" in looks.targets_embed(doubt, "t.jpg").description


def test_a_finished_build_is_checked_again(tmp_path, monkeypatch, edit_mode, grid, blank_editor):  # noqa: F811
    blank, tray = blank_editor
    lib = make_library(tmp_path / "icons", edit_mode, LABELS)
    layout = Layout([Building("x_bow", 14, 12), Building("wall", 10, 30), Building("cannon", 30, 30)])

    def build(see):
        editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                            drop=(-1.4, -0.9))
        svc = BuildService(icons_dir=tmp_path / "icons", out_root=tmp_path / "builds", device_factory=lambda: editor,
                           fill=False)
        svc.see = see
        return svc.build(layout, prepared=(editor, lib, grid, blank))

    def saved(outcome):
        return [s["status"] for s in json.loads((outcome.out_dir / "report.json").read_text())["steps"]]

    def judge(steps, *a):
        s = next(s for s in steps if s.type == "x_bow")
        s.status, s.landed, s.note, s.sure = "misplaced", (15, 12), "move it 1 tile up-left", True
        return recheckmod.Recheck([(s, "placed")])

    pictures = []
    monkeypatch.setattr("basebot.remote_build.recheck", judge)
    done = build(lambda frame: pictures.append(frame.shape) or [])
    assert pictures == [blank.shape] and len(done.rechecked.caught) == 1
    assert "1 of 3 on target" in done.summary and "X-Bow at (14, 12): move it 1 tile up-left" in done.left_by_hand
    assert "misplaced" in saved(done) and json.loads((done.out_dir / "recheck.json").read_text())[0]["was"] == "placed"
    assert ("x_bow", 14, 12, (15, 12)) in read_build_log((done.out_dir / "build.log").read_text())

    def half_way(steps, *a):  # goes wrong after it has changed something
        judge(steps)
        raise ValueError("no")

    monkeypatch.setattr("basebot.remote_build.recheck", half_way)
    for see in (lambda frame: [], None):  # it fails; or there's no model: the build's own word
        done = build(see)
        assert done.rechecked is None and "2 of 3 on target" in done.summary and "misplaced" not in saved(done)
        assert not (done.out_dir / "recheck.json").exists()
