"""Finding cards in the tray: quick slides that must never pass a card unseen, and stopping at
the last piece instead of sliding through the decorations."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from basebot import autobuild
from basebot.autobuild import AutoBuilder, shows_last_piece
from basebot.frames import load_image
from basebot.grid import detect_grid
from basebot.tray import IGNORE, Card, IconLibrary, Tray, find_tray

FIX = Path(__file__).parent / "fixtures"
ICONS = Path(__file__).parents[1] / "data" / "tray_icons"
# As the game orders them: walls, buildings, traps, Tornado Trap, Giga Bomb, decorations.
PIECES = ["wall", "town_hall", "clan_castle", "wizard_tower", "air_defense", "mortar", "x_bow", "inferno_tower",
          "army_camp", "barracks", "laboratory", "gold_storage", "elixir_storage", "dark_elixir_storage",
          "workshop", "bomb", "spring_trap", "giant_bomb", "air_bomb", "seeking_air_mine", "skeleton_trap",
          "tornado_trap", "giga_bomb"]


@pytest.fixture(scope="module")
def scene():
    frame = load_image(FIX / "edit_mode.webp")
    return frame, detect_grid(frame), IconLibrary(ICONS)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(autobuild.time, "sleep", lambda s: None)


BLUE = (226, 160, 40)  # a card's background


class SlidingTray:
    """A tray of ``names`` that slides as far as the finger does, ``fling`` times as far for quick
    slides, with the quick slides numbered in ``ignored`` doing nothing."""

    def __init__(self, frame, names, at=0.0, fling=1.0, ignored=()):
        self.frame, self.fling, self.ignored = frame, fling, set(ignored)
        t = find_tray(frame)
        self.y0, self.y1 = t.y0, t.y1
        c, d = t.cards[0], t.cards[1]
        pitch = d.x0 - c.x0
        pad = (pitch - (c.x1 - c.x0)) // 2
        gap = frame[t.y0: t.y1 + 1, c.x1: c.x1 + 1]
        decorations = sorted((ICONS / IGNORE).glob("*.png"))
        cards, seen = [], {}
        for n in names:
            pics = decorations if n == IGNORE else sorted((ICONS / n).glob("*.png"))
            pic = cv2.imread(str(pics[seen.get(n, 0) % len(pics)]))
            seen[n] = seen.get(n, 0) + 1
            card = np.repeat(gap, pitch, axis=1).copy()
            card[:, pad: pad + c.x1 - c.x0] = BLUE
            whole = Card(pad, pad + c.x1 - c.x0, 0, t.y1 - t.y0)
            view = whole.icon(card)  # the part of a card its picture is cut from (a view of it)
            view[:] = cv2.resize(pic, view.shape[1::-1], interpolation=cv2.INTER_AREA)
            cards.append(card)
        self.strip = np.hstack(cards)
        self.far = max(0, self.strip.shape[1] - frame.shape[1])
        self.at = round(at * self.far)
        self.slow = self.quick = 0

    def screenshot(self):
        out = self.frame.copy()
        out[self.y0: self.y1 + 1] = self.strip[:, self.at: self.at + out.shape[1]]
        return out

    def _move(self, dx):
        self.at = int(np.clip(round(self.at - dx), 0, self.far))

    def tap(self, x, y):
        pass

    def drag(self, x1, y1, x2, y2, ms=700):
        self.slow += 1
        self._move(x2 - x1)

    def slide(self, x1, y1, x2, y2):
        self.quick += 1
        if self.quick not in self.ignored:
            self._move((x2 - x1) * self.fling)
        return True


def sweep(scene, screen):
    frame, grid, lib = scene
    b = AutoBuilder(screen, lib, grid, wall_runs=False, log=lambda m: None)
    b.quick_slides = True
    assert b.find_card(set()) is None  # nothing wanted: a look at the whole tray
    return b


def test_the_pictures_here_are_named_right(scene):
    frame, _, lib = scene
    s = SlidingTray(frame, PIECES + [IGNORE] * 4)
    names = []
    for at in range(0, s.far + 1, max(1, s.far // 6)):
        s.at = at
        f = s.screenshot()
        names += [c.label for c in lib.label_tray(f, find_tray(f)).cards]
    assert set(PIECES) | {IGNORE} <= set(names)


@pytest.mark.parametrize("at", [0.0, 0.3, 1.0])
def test_a_sweep_sees_every_piece_and_stops_at_the_decorations(scene, at):
    s = SlidingTray(scene[0], PIECES + [IGNORE] * 40, at=at)
    b = sweep(scene, s)
    assert set(PIECES) <= b.tray_labels
    assert s.quick + s.slow <= 12  # it was up to 28 slow ones


def test_decorations_are_not_slid_through(scene):
    names = ["bomb", "spring_trap", "tornado_trap"] + [IGNORE] * 60
    s = SlidingTray(scene[0], names)
    sweep(scene, s)
    assert s.quick + s.slow <= 2  # only to find that this is the left end


@pytest.mark.parametrize("fling", [1.3, 1.6, 2.0, 3.0])
def test_a_flung_slide_never_loses_a_card(scene, fling):
    for at in (0.0, 0.5, 1.0):
        s = SlidingTray(scene[0], PIECES + [IGNORE] * 12, at=at, fling=fling)
        b = sweep(scene, s)
        assert set(PIECES) <= b.tray_labels, (at, set(PIECES) - b.tray_labels)
        if fling >= 1.6:
            assert not b.quick_slides  # caught passing a card: slow ones from then on


@pytest.mark.parametrize("ignored", [{1}, {2}, {1, 2}, set(range(1, 50))])
def test_an_ignored_slide_is_not_the_end_of_the_tray(scene, ignored):
    s = SlidingTray(scene[0], PIECES + [IGNORE] * 12, ignored=ignored)
    b = sweep(scene, s)
    assert set(PIECES) <= b.tray_labels, set(PIECES) - b.tray_labels


def test_any_tray_is_seen_whole(scene):
    rng = np.random.default_rng(3)
    for _ in range(12):
        names = [p for p in PIECES if rng.random() < 0.7] + [IGNORE] * int(rng.integers(0, 15))
        if len(names) < 10:
            continue
        s = SlidingTray(scene[0], names, at=rng.random(), fling=rng.choice([0.9, 1.0, 1.1, 1.8]),
                        ignored={int(rng.integers(1, 6))} if rng.random() < 0.5 else ())
        b = sweep(scene, s)
        assert set(names) - {IGNORE} <= b.tray_labels, (names, set(names) - b.tray_labels)


def test_walls_are_looked_for_at_the_front(scene):
    s = SlidingTray(scene[0], PIECES[1:] + [IGNORE] * 20)  # none left
    frame, grid, lib = scene
    b = AutoBuilder(s, lib, grid, wall_runs=False, log=lambda m: None)
    b.quick_slides, b.tray_dir = True, 1
    assert b.find_card({"wall"}) is None
    assert s.quick + s.slow <= 2


def test_without_the_library_slides_are_as_before(scene):
    s = SlidingTray(scene[0], PIECES + [IGNORE] * 5)
    s.slide = lambda *a: False
    b = sweep(scene, s)
    assert set(PIECES) <= b.tray_labels and s.quick == 0 and s.slow > 0


def test_quick_slides_can_be_turned_off(monkeypatch):
    from basebot.pace import quick_slides

    monkeypatch.delenv("BUILD_PACE", raising=False)
    for value, on in (("", True), ("1", True), ("0", False)):
        monkeypatch.setenv("BUILD_QUICK_SLIDES", value)
        assert quick_slides() is on
    monkeypatch.setenv("BUILD_QUICK_SLIDES", "1")
    monkeypatch.setenv("BUILD_PACE", "safe")
    assert not quick_slides()


def test_the_game_gets_its_rest_before_the_next_piece(scene, monkeypatch):
    """The picture work got quick; the pause it used to give the game must not go with it."""
    now = [100.0]
    clock = type("Clock", (), {"perf_counter": staticmethod(lambda: now[0]),
                               "sleep": staticmethod(lambda s: now.__setitem__(0, now[0] + s))})
    monkeypatch.setattr(autobuild, "time", clock)
    s = SlidingTray(scene[0], PIECES)
    s.settle = 0.22  # a real device: it has pauses of its own
    screen = autobuild.TimedScreen(s)
    shots = []
    shoot = s.screenshot
    s.screenshot = lambda: shots.append(now[0]) or shoot()
    screen.tap(5, 5)
    prev = screen.screenshot()
    autobuild.still_frame(screen, prev=prev)
    assert shots[-1] - 100.0 >= autobuild.REST - 1e-9
    assert screen.rest_left(autobuild.REST) == 0
    s.settle = 0  # a pretend one hasn't
    screen.tap(5, 5)
    assert screen.rest_left(autobuild.REST) == 0


def test_the_view_is_worked_out_again_when_it_moves(scene):
    frame, grid, lib = scene
    b = AutoBuilder(None, lib, grid, wall_runs=False, log=lambda m: None)
    top = find_tray(frame).top
    b.track_camera(frame, top)
    b.track_camera(frame, top)
    for dx, dy in ((0.0, 0.0), (0.5, 0.0), (0.0, 1.0), (6.0, -4.0), (0.0, 0.0)):
        moved = cv2.warpAffine(frame, np.float32([[1, 0, dx], [0, 1, dy]]), frame.shape[1::-1])
        b.track_camera(moved, top)
        assert np.hypot(b.grid.top[0] - grid.top[0] - dx, b.grid.top[1] - grid.top[1] - dy) < 0.35, (dx, dy)


def tray_of(*names):
    return Tray(0, 10, [Card(i * 10, i * 10 + 9, 0, 10, n) for i, n in enumerate(names)])


def test_where_the_pieces_end():
    assert shows_last_piece(tray_of("skeleton_trap", "tornado_trap", "giga_bomb"))
    assert shows_last_piece(tray_of("skeleton_trap", "tornado_trap", None))  # not Giga Bomb: there's none
    assert not shows_last_piece(tray_of("skeleton_trap", "tornado_trap"))  # Giga Bomb may be next
    assert shows_last_piece(tray_of("bomb", IGNORE, IGNORE))
    assert not shows_last_piece(tray_of("bomb", "workshop", IGNORE))  # one alone may be misread
    assert not shows_last_piece(tray_of("wall", IGNORE, IGNORE, "bomb"))  # misread: a piece comes after
    assert not shows_last_piece(tray_of("wall", "giga_bomb", "x_bow"))
    assert not shows_last_piece(tray_of("wall", None, None))
