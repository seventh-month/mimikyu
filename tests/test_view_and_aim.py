"""What wrecked the build of 2026-12-25 03:07: a line of walls miscounted, an aim learnt from
misreadings, and a village that moved on screen without the builder following it."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from basebot import autobuild
from basebot.autobuild import DROP_OFFSET, AutoBuilder, ViewLost
from basebot.grid import VillageGrid
from basebot.wallruns import ArrowAim
from test_autobuild import LABELS, LAYOUT, FakeEditor, blank_editor, edit_mode, grid, make_library  # noqa: F401

FIX = Path(__file__).parent / "fixtures"


def level1_line():
    corners = json.loads((FIX / "level1_line_grid.json").read_text())
    return (VillageGrid(**{k: tuple(v) for k, v in corners.items()}),
            *(cv2.imread(str(FIX / f"level1_line_{t}.png")) for t in ("before", "after")))


def test_a_whole_line_of_level_1_walls_is_counted():
    g, before, after = level1_line()  # 25 walls, (39, 7) to (39, 31), three of them faint
    b = AutoBuilder(None, None, g, log=lambda m: None)
    b.walls[39, 7] = True
    assert b.count_run(before, after, (39, 7), "+y", before.shape[0]) == 24
    assert b.count_run(before, before, (39, 7), "+y", before.shape[0]) == 0
    assert b.count_run(before, after, (38, 7), "+y", before.shape[0]) == 0  # the grass beside it


def test_a_faint_wall_counts_only_inside_a_line(monkeypatch):
    b = AutoBuilder(None, None, level1_line()[0], log=lambda m: None)
    change = {}
    monkeypatch.setattr(b, "wall_change", lambda before, after, t, top: change.get(t[0], 14))
    change.update({11: 80, 12: 80, 13: 45, 14: 50, 15: 80})
    assert b.count_run(None, None, (10, 10), "+x", 0) == 5
    change[15] = 45  # nothing clear past them: a line's end, with something faint beyond
    assert b.count_run(None, None, (10, 10), "+x", 0) == 2
    change.update({13: 14, 15: 80})  # bare grass between: a line of its own
    assert b.count_run(None, None, (10, 10), "+x", 0) == 2


def test_a_miscounted_line_doesnt_change_the_arrows_aim():
    aim = ArrowAim()
    before = aim.finger("+y", 16)
    aim.learn("+y", aim.finger("+y", 24), 8)
    assert aim.finger("+y", 16) == before


def test_a_misread_landing_doesnt_change_the_aim():
    b = AutoBuilder(None, None, level1_line()[0], log=lambda m: None)
    for wrong in ((4, 2), (-4, -4), (0, -3), (2, 0)):
        for size in (1, 2, 3, 4):
            b.learn_drop(size, b.prior_for(size) + wrong)
    assert all(np.allclose(b.drop(s), DROP_OFFSET[s if s in DROP_OFFSET else 0]) for s in (1, 2, 3, 4))


class MovingEditor(FakeEditor):
    """FakeEditor whose village moves on screen by ``by`` pixels after ``after`` drops."""

    by, after, lose = (-91, 19), 3, False

    def _drop_done(self):
        if len(self.placed) == self.after and not getattr(self, "moved", False):
            self.moved = True
            h, w = self.base.shape[:2]
            top = self.tray.top
            view = self.base.copy()
            if self.lose:
                view[:top] = np.random.default_rng(1).integers(0, 255, view[:top].shape, np.uint8)
            else:
                M = np.float32([[1, 0, self.by[0]], [0, 1, self.by[1]]])
                view[:top] = cv2.warpAffine(self.base[:top], M, (w, top), borderMode=cv2.BORDER_REFLECT)
                self.grid = autobuild.shifted(self.grid, *self.by)
            self.base = view

    def drag_path(self, points, step=0.15):
        self.starts = getattr(self, "starts", []) + [points[0]]
        super().drag_path(points, step)
        self._drop_done()


def moving_build(tmp_path, edit_mode, grid, blank_editor, drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, **kw):  # noqa: F811
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = MovingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))}, drop=drop)
    for k, v in kw.items():
        setattr(editor, k, v)
    log = []
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=log.append).build(LAYOUT)
    return editor, report, log


@pytest.mark.parametrize("by", [(-91, 19), (-45, 94), (12, -8)])
def test_the_village_is_followed_however_far_it_moves(tmp_path, edit_mode, grid, blank_editor, by):  # noqa: F811
    editor, report, log = moving_build(tmp_path, edit_mode, grid, blank_editor, by=by)
    assert editor.moved and any("following it" in line for line in log)
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in LAYOUT.buildings), report.to_json()


def test_a_lost_village_stops_the_build(tmp_path, edit_mode, grid, blank_editor, monkeypatch):  # noqa: F811
    monkeypatch.setattr(autobuild, "VIEW_LOOKS", 2)
    with pytest.raises(ViewLost):
        moving_build(tmp_path, edit_mode, grid, blank_editor, lose=True)
    assert not issubclass(ViewLost, RuntimeError)  # the bot would say the build never started


def test_a_placed_piece_is_never_dragged(tmp_path, edit_mode, grid, blank_editor):  # noqa: F811
    """Where Remove finds nothing there's nothing to drag: it would pan the village."""
    editor, report, _ = moving_build(tmp_path, edit_mode, grid, blank_editor, drop=(-0.6, -1.9), after=-1)
    assert any(s.status == "misplaced" for s in report.steps)
    assert all(y >= editor.tray.y0 for _, y in editor.starts)
