"""After the game was closed: is the unsaved build still on the map? (basebot/slotcheck.py)"""

import asyncio
import shutil

import cv2
import numpy as np
import pytest

from basebot import share
from basebot.layout import Building, Layout
from basebot.remote_build import SLOT_GONE, BuildPool, BuildService, SlotGone, SlotUnsure
from basebot.slotcheck import still_there
from test_autobuild import LABELS, blank_editor, edit_mode, grid, make_library  # noqa: F401  (fixtures)
from test_remote_build import HangingEditor

LAYOUT = Layout(title="Mine", buildings=[Building("town_hall", 20, 20), Building("x_bow", 14, 12),
                                         Building("x_bow", 28, 16), Building("wall", 10, 30), Building("wall", 11, 30)])
LINK = "https://link.clashofclans.com/x"


@pytest.fixture(scope="module")
def stopped(tmp_path_factory, edit_mode, grid, blank_editor):  # noqa: F811
    """A build that stopped after 4 of 5 pieces: (its folder, how to open the game as it was then)."""
    root = tmp_path_factory.mktemp("stopped")
    blank, tray = blank_editor
    lib = make_library(root / "icons", edit_mode, LABELS)

    def game(hang_after=0):
        return HangingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                             drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, hang_after=hang_after)
    editor = game(hang_after=4)
    svc = BuildService(icons_dir=root / "icons", out_root=root / "builds", fill=False)
    with pytest.raises(Exception):
        svc.build(LAYOUT, prepared=(editor, lib, grid, blank))
    assert (svc.last_run_dir / "stopped.png").exists() and len(svc.last_stopped().done) == 4

    def reopened():
        again = game()
        again.placed = [list(p) for p in editor.placed]
        return again
    return root, reopened


@pytest.fixture
def closed(tmp_path, stopped):
    """That build, on a game that was closed and opened again: (service, editor). ``editor.placed``
    is what the game shows now."""
    root, reopened = stopped
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    editor = reopened()
    svc = BuildService(icons_dir=tmp_path / "icons", out_root=tmp_path / "builds", device_factory=lambda: editor,
                       fill=False, issues_dir=tmp_path / "issues")
    svc.doubt_slot("the game was closed")
    return svc, editor


def test_the_build_carries_on_if_the_game_kept_it(closed):
    svc, editor = closed
    stopped = svc.last_stopped()
    outcome = svc.build(stopped.layout, resume=stopped)
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)
    assert not svc.slot()["check"] and svc.holds(outcome.out_dir.name)
    assert not (outcome.out_dir / "stopped.png").exists()  # it finished: final.png is its last picture


@pytest.mark.parametrize("now", ["empty", "another base", "a piece short", "a piece moved"])
def test_the_build_is_refused_if_the_game_didnt_keep_it(closed, now):
    svc, editor = closed
    if now == "empty":
        editor.placed.clear()
    elif now == "another base":  # what was saved in slot 3 before
        editor.placed[:] = [["x_bow", x, y] for x in (4, 12, 20, 28) for y in (5, 25, 34)]
    elif now == "a piece short":
        editor.placed.pop()  # the last one: the likeliest to be lost
    else:
        editor.placed[-1][1:] = [34, 34]
    before = [list(p) for p in editor.placed]
    with pytest.raises(SlotGone):
        svc.preflight_resume(svc.last_stopped())
    assert editor.placed == before  # nothing was touched
    assert svc.last_stopped().gone == SLOT_GONE and svc.issue is None  # and /resume says so from now on


def test_without_a_picture_the_log_is_enough(closed):
    svc, editor = closed
    (svc.out_root / svc.newest_run() / "stopped.png").unlink()  # the bot itself was stopped mid-build
    svc.check_slot(editor)
    assert not svc.slot()["check"]
    svc.doubt_slot("the game was closed")
    editor.placed.pop()
    with pytest.raises(SlotGone):
        svc.check_slot(editor)


def test_the_view_may_have_moved_a_little(closed):
    svc, editor = closed
    shot = editor.screenshot
    h, w = shot().shape[:2]
    editor.screenshot = lambda: cv2.warpAffine(shot(), np.float32([[1, 0, 2], [0, 1, 2]]), (w, h),
                                               borderMode=cv2.BORDER_REPLICATE)
    svc.check_slot(editor)
    assert not svc.slot()["check"]


def test_if_it_cant_be_told_nothing_changes(closed):
    svc, editor = closed
    editor.hung = True  # a black screen
    with pytest.raises(SlotUnsure) as e:
        svc.check_slot(editor)
    assert not isinstance(e.value, SlotGone) and svc.slot()["check"]
    editor.hung = False  # it can be tried again
    svc.check_slot(editor)
    assert not svc.slot()["check"]


def test_save_and_share_looks_first(closed, monkeypatch):
    from basebot.bot import NOT_IN_SLOT, BaseBot, share_layout
    from test_build_edge_cases import ALICE, Said, ask

    svc, editor = closed
    saved = []
    monkeypatch.setattr(share, "save_layout", lambda device, log=print: saved.append(len(editor.placed)))
    monkeypatch.setattr(share, "share_link", lambda device, slot=3, log=print: LINK)
    run = svc.newest_run()
    bot = BaseBot(None, None, BuildPool([svc]), frozenset({ALICE}))

    def press():
        said = Said()
        ok = asyncio.run(share_layout(bot, ask(ALICE, said), save=True, service=svc, title="Mine", run=run))
        return ok, said.last

    kept = list(editor.placed)
    editor.placed.clear()
    editor.hung = True
    ok, said = press()
    assert not ok and "couldn't tell" in said and not saved and svc.issue is None
    editor.hung = False
    ok, said = press()
    assert not ok and said == NOT_IN_SLOT and not saved and svc.issue is None  # the account stays in use
    assert press() == (False, NOT_IN_SLOT)

    editor.placed[:] = kept
    svc._set_slot(run)
    svc.doubt_slot("the game was closed")
    assert press()[0] and saved == [4] and svc.slot()["saved"]


def test_a_little_noise_is_allowed_but_no_missing_piece():
    done = [("x_bow", x, y, (x, y)) for x in range(3, 40, 6) for y in range(3, 40, 6)]
    before = np.zeros((44, 44), bool)
    for _, x, y, _ in done:
        before[x: x + 3, y: y + 3] = True
    noisy = before.copy()
    noisy[0, :15] = True  # something else changed: about one piece's worth
    noisy[3:5, 3] = False
    assert still_there(noisy, before, done)
    assert not still_there(np.zeros_like(before), before, done) and not still_there(np.ones_like(before), before, done)
    short = before.copy()
    short[3:6, 3:6] = False
    assert not still_there(short, before, done)
    fill = before.copy()
    fill[30:43, 42:44] = True  # pieces the fill put down, not in the log
    assert still_there(fill, fill, done) and not still_there(before, fill, done)
