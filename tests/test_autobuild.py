"""Auto-builder tests against a simulated layout editor (no device needed)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from basebot.autobuild import AutoBuilder, build_order
from basebot.catalogue import GRID_SIZE, get_type
from basebot.frames import load_image
from basebot.grid import detect_grid
from basebot.layout import Building, Layout
from basebot.tray import IconLibrary, find_tray, tray_dimmed

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def edit_mode():
    return load_image(FIX / "edit_mode.webp")


@pytest.fixture(scope="module")
def grid(edit_mode):
    return detect_grid(edit_mode)


@pytest.mark.parametrize("name,expected", [
    ("edit_mode.webp", 8),
    ("../../training/synth/input/cyber_placed4_edit.webp", 8),
])
def test_tray_cards(name, expected):
    path = FIX / name
    if not path.exists():
        pytest.skip("fixture missing")
    frame = load_image(path)
    tray = find_tray(frame)
    assert len(tray.cards) == expected
    widths = [c.x1 - c.x0 for c in tray.cards]
    assert max(widths) - min(widths) <= 2
    assert tray.y0 > frame.shape[0] * 0.75


def make_library(tmp_path: Path, frame: np.ndarray, labels: dict[int, str]) -> IconLibrary:
    tray = find_tray(frame)
    for i, key in labels.items():
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"card_{i:03d}.png"), tray.cards[i].icon(frame))
    return IconLibrary(tmp_path)


def test_icons_recognised(tmp_path, edit_mode):
    lib = make_library(tmp_path, edit_mode, {0: "wall", 3: "town_hall", 5: "x_bow"})
    tray = lib.label_tray(edit_mode, find_tray(edit_mode))
    # Labelled cards match themselves; the others (different buildings) match nothing.
    assert [c.label for c in tray.cards] == ["wall", None, None, "town_hall", None, "x_bow", None, None]
    # A small, shifted, brightened copy of an icon still matches.
    icon = tray.cards[3].icon(edit_mode)
    icon = cv2.convertScaleAbs(cv2.resize(icon, None, fx=0.8, fy=0.8), alpha=1.1, beta=5)
    assert lib.classify(icon)[0] == "town_hall"


class FakeEditor:
    """Pretends to be the layout editor, as measured in the real game:

    * a building dragged from the tray lands with its footprint centre ``drop`` tiles from
      where the finger let go, snapped to whole tiles;
    * every building, walls too, sits on a grass patch a tile wider than its footprint;
    * dragging a placed building only counts if the finger goes ~2.5 tiles from the start;
    * a drop onto another building's footprint is refused;
    * with ``counts``, a card holds that many and its picture changes as they go (gone at 0).
    """

    def __init__(self, frame, grid, tray, labels, drop=(-1.4, -0.9), counts=None):
        self.base = frame
        self.grid = grid
        self.tray = tray
        self.labels = labels
        # drop offset per size parity (1 odd, 0 even), or one for all sizes
        self.drop = {k: np.array(v) for k, v in drop.items()} if isinstance(drop, dict) else {0: np.array(drop), 1: np.array(drop)}
        self.placed: list[list] = []  # [type, x, y]
        self.counts = dict(counts or {})
        self.used: dict[int, int] = {}  # drops taken per card: the "xN" count on its picture changes
        self.last_card: int | None = None

    def _land(self, px, size, offset=(0.0, 0.0)):
        c = self.grid.to_tile([px])[0] + offset
        return int(np.floor(c[0] - size / 2 + 0.5)), int(np.floor(c[1] - size / 2 + 0.5))

    def screenshot(self):
        out = self.base.copy()
        # Grass patches first and all alike: where two overlap, nothing changes on screen.
        for key, x, y in self.placed:
            s = get_type(key).size
            patch = self.grid.to_px([(x - 1, y - 1), (x + s + 1, y - 1), (x + s + 1, y + s + 1), (x - 1, y + s + 1)])
            cv2.fillConvexPoly(out, patch.astype(np.int32), (120, 220, 160))
        for key, x, y in sorted(self.placed, key=lambda b: b[1] + b[2]):  # back to front
            s = get_type(key).size
            pts = self.grid.to_px([(x, y), (x + s, y), (x + s, y + s), (x, y + s)]).astype(np.int32)
            cv2.fillConvexPoly(out, pts, (180, 40, 200))
            left, right = pts[:, 0].min(), pts[:, 0].max()
            top = pts[:, 1].min()
            cv2.rectangle(out, (int(left + 4), int(top - s * 10)), (int(right - 4), int(top + 4)), (40, 40, 220), -1)
        for i, n in self.counts.items():
            c = self.tray.cards[i]
            if n <= 0:  # used up: nothing left to take (a blank card, so the tray still reads as cards)
                out[c.y0: c.y1, c.x0: c.x1] = out[c.y0 + 6, c.x0 + 6]
            else:  # the "xN" count
                # like the game's "xN" text: a different picture for every count (not one growing
                # bar, which would run off the card for big counts)
                cv2.rectangle(out, (c.x0 + 10, c.y0 + 4), (c.x0 + 10 + 24 * (1 + n % 6), c.y0 + 28), (255, 255, 255), -1)
        for i, u in self.used.items():  # cards without a set count: still show the count going down
            if i not in self.counts:
                c = self.tray.cards[i]
                w = 24 * (1 + u % 6)  # about as many pixels as the game's "x12" -> "x11" changes
                cv2.rectangle(out, (c.x0 + 10, c.y0 + 4), (c.x0 + 10 + w, c.y0 + 28), (255, 255, 255), -1)
        return out

    def _free(self, key, x, y):
        s = get_type(key).size
        for k, bx, by in self.placed:
            t = get_type(k).size
            if x < bx + t and bx < x + s and y < by + t and by < y + s:
                return False
        return 0 <= x <= 44 - s and 0 <= y <= 44 - s

    def tap(self, x, y):
        pass

    def drag(self, x1, y1, x2, y2, ms=700):
        self.drag_path([(x1, y1), (x2, y2)])

    def drag_path(self, points, step=0.15):
        (x1, y1), (x2, y2) = points[0], points[-1]
        for i, c in enumerate(self.tray.cards):
            if c.x0 <= x1 <= c.x1 and c.y0 <= y1 <= c.y1:
                if abs(y2 - y1) < 20:  # horizontal: tray scroll, nothing to scroll here
                    return
                key = self.labels[i]
                if self.counts.get(i, 1) <= 0:
                    return
                size = get_type(key).size
                spot = self._land((x2, y2), size, self.drop[size % 2])
                if not self._free(key, *spot):
                    return  # the game refuses a drop onto another building
                self.placed.append([key, *spot])
                self.used[i] = self.used.get(i, 0) + 1
                self.last_card = i
                if i in self.counts:
                    self.counts[i] -= 1
                return
        reach = max(np.hypot(px - x1, py - y1) for px, py in points)
        if reach < 2.5 * self.grid.tile_width_px:
            return
        for b in self.placed:
            s = get_type(b[0]).size
            cx, cy = self.grid.to_px([(b[1] + s / 2, b[2] + s / 2)])[0]
            if np.hypot(cx - x1, cy - y1) < 0.6 * s * self.grid.tile_width_px:
                b[1], b[2] = self._land((x2, y2), s)
                return


@pytest.fixture(scope="module")
def blank_editor(edit_mode):
    """The edit-mode fixture with its cyan wall outlines painted out: an empty lawn."""
    tray = find_tray(edit_mode)
    blank = edit_mode.copy()
    hsv = cv2.cvtColor(blank, cv2.COLOR_BGR2HSV)
    cyan = cv2.dilate(cv2.inRange(hsv, (78, 60, 140), (102, 255, 255)), np.ones((5, 5), np.uint8))
    cyan[tray.y0 - 10:] = 0
    return cv2.inpaint(blank, cyan, 3, cv2.INPAINT_TELEA), tray


LAYOUT = Layout(buildings=[
    Building("x_bow", 14, 12), Building("town_hall", 20, 20), Building("wall", 10, 30),
    Building("wall", 11, 30), Building("wall", 12, 30), Building("x_bow", 28, 16),
    Building("wall", 34, 8), Building("wall", 35, 8),
    # right next to the first x_bow and the town hall: their grass patches overlap
    Building("x_bow", 17, 12), Building("x_bow", 16, 20), Building("x_bow", 21, 16), Building("wall", 13, 30),
])
LABELS = {0: "wall", 3: "town_hall", 5: "x_bow"}


def run_fake_build(tmp_path, edit_mode, grid, blank_editor, drop):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))}, drop=drop)
    report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(LAYOUT)
    return editor, report


def test_builds_layout_in_fake_editor(tmp_path, edit_mode, grid, blank_editor):
    # The game behaves as measured: every drop lands first time, and each is located right.
    editor, report = run_fake_build(tmp_path, edit_mode, grid, blank_editor, drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    got = sorted(tuple(b) for b in editor.placed)
    want = sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)
    assert got == want, report.to_json()
    assert all(s.status == "placed" for s in report.steps), report.to_json()


def test_learns_a_different_drop_offset(tmp_path, edit_mode, grid, blank_editor):
    # A device that lifts buildings a tile differently: the first drops miss, are moved onto
    # their tile (the hold-and-come-back drag), then the builder adapts and the rest land right.
    editor, report = run_fake_build(tmp_path, edit_mode, grid, blank_editor, drop=(-0.6, -1.9))
    real = {i: tuple(b[1:]) for i, b in enumerate(editor.placed)}
    for i, s in enumerate(report.steps):
        if s.status == "corrected":
            assert real[i] == (s.x, s.y), report.to_json()  # moved onto its tile
        else:
            assert s.landed == real[i], report.to_json()  # located correctly, hit or miss
    statuses = [s.status for s in report.steps]
    assert statuses[0] == "corrected"
    assert statuses[-4:] == ["placed"] * 4, report.to_json()
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)


def test_multi_mortar_goes_down_from_a_mortar_card(tmp_path, edit_mode, grid, blank_editor):
    # The game has no Multi Mortar card: it's a Mortar until its mode is set on the layout.
    blank, tray = blank_editor
    labels = {0: "wall", 5: "mortar"}
    lib = make_library(tmp_path, edit_mode, labels)
    editor = FakeEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                        drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    layout = Layout(buildings=[Building("mortar", 14, 12), Building("multi_mortar", 28, 16)])
    report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(layout)
    assert sorted(tuple(b) for b in editor.placed) == [("mortar", 14, 12), ("mortar", 28, 16)], report.to_json()
    assert all(s.status == "placed" for s in report.steps), report.to_json()


def test_build_order_puts_walls_last():
    layout = Layout(buildings=[Building("wall", 0, 0), Building("cannon", 5, 5), Building("town_hall", 10, 10)])
    assert [b.type for b in build_order(layout)] == ["town_hall", "cannon", "wall"]


def test_resume_skips_what_was_placed(tmp_path, edit_mode, grid, blank_editor):
    from basebot.autobuild import read_build_log

    log = """[1/9] town_hall -> (20, 20): placed
[2/9] x_bow -> (14, 12): misplaced (landed (14, 11)) move it by hand
[3/9] x_bow -> (17, 12): failed nothing appeared"""
    done = read_build_log(log)
    assert done == [("town_hall", 20, 20, (20, 20)), ("x_bow", 14, 12, (14, 11))]
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))}, drop=(-1.4, -0.9))
    editor.placed = [["town_hall", 20, 20], ["x_bow", 14, 11]]
    builder = AutoBuilder(editor, lib, grid, log=lambda m: None)
    builder.resume(done)
    report = builder.build(LAYOUT)
    assert len(report.steps) == len(LAYOUT.buildings) - 2
    assert ("x_bow", 17, 12) in {(s.type, s.x, s.y) for s in report.steps}


def test_tray_dimmed(edit_mode):
    assert not tray_dimmed(edit_mode)
    assert tray_dimmed(edit_mode // 2)  # what the game does behind a popup
    assert not tray_dimmed(np.zeros_like(edit_mode))


class PopupEditor(FakeEditor):
    """Putting down a ``popup_for`` building opens a popup (like the hero banner's hero
    picker) that dims the screen until something outside the village is tapped."""

    def __init__(self, *args, popup_for=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.popup_for = set(popup_for)
        self.popup = False
        self.popups = 0

    def screenshot(self):
        out = super().screenshot()
        return out // 2 if self.popup else out

    def tap(self, x, y):
        diamond = np.float32([self.grid.top, self.grid.right, self.grid.bottom, self.grid.left])
        if self.popup and cv2.pointPolygonTest(diamond, (float(x), float(y)), False) < 0:
            self.popup = False

    def drag_path(self, points, step=0.15):
        before = len(self.placed)
        super().drag_path(points, step)
        if len(self.placed) > before and self.placed[-1][0] in self.popup_for:
            self.popup, self.popups = True, self.popups + 1


def test_closes_popups_that_dim_the_screen(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = PopupEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                         drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, popup_for={"town_hall"})
    report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(LAYOUT)
    assert editor.popups == 1 and not editor.popup
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)
    assert all(s.status == "placed" for s in report.steps), report.to_json()


class RefusingEditor(FakeEditor):
    """Drops onto ``refuse`` tiles come to nothing (the building goes back to the tray);
    ``refuse_once`` tiles only refuse the first drop."""

    def __init__(self, *args, refuse=(), refuse_once=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.refuse, self.refuse_once = set(refuse), set(refuse_once)

    def drag_path(self, points, step=0.15):
        n = len(self.placed)
        super().drag_path(points, step)
        if len(self.placed) > n:
            spot = tuple(self.placed[-1][1:])
            if spot in self.refuse or spot in self.refuse_once:
                self.refuse_once.discard(spot)
                self.placed.pop()
                self.used[self.last_card] -= 1  # it went back: the count is as it was
                if self.last_card in self.counts:
                    self.counts[self.last_card] += 1


def test_keeps_going_after_failures_of_a_type_that_has_gone_down(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    walls = [Building("wall", x, 30) for x in range(10, 18)]  # build order: left to right
    editor = RefusingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                            drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)},
                            refuse={(12, 30), (13, 30), (14, 30)}, refuse_once={(16, 30)})
    report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(Layout(buildings=walls))
    got = {(s.x, s.y): s.status for s in report.steps}
    assert len(report.steps) == len(walls)  # one result per wall, retries included
    assert [got[(x, 30)] for x in (12, 13, 14)] == ["failed"] * 3
    assert all(got[(x, 30)] == "placed" for x in (10, 11, 15, 16, 17)), report.to_json()
    assert sorted(b[1] for b in editor.placed) == [10, 11, 15, 16, 17]


def test_checks_only_some_walls_but_still_catches_refusals(tmp_path, edit_mode, grid, blank_editor):
    from basebot.autobuild import REFUSED, UNCHECKED

    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    walls = [Building("wall", x, 30) for x in range(8, 24)]  # first 5 checked; then 13-15 unchecked, 16 checked...
    labels = {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))}
    for refuse_once, refuse in (({(14, 30)}, set()), (set(), {(14, 30)})):
        editor = RefusingEditor(blank, grid, tray, labels, drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)},
                                refuse=refuse, refuse_once=refuse_once)
        lines = []
        builder = AutoBuilder(editor, lib, grid, log=lines.append, wall_check_every=4)
        report = builder.build(Layout(buildings=walls))
        got = {(s.x, s.y): s for s in report.steps}
        assert len(report.steps) == len(walls), report.to_json()  # one result per wall, retries included
        assert any(s.note == UNCHECKED for s in report.steps)
        assert "[recheck] wall -> (14, 30): failed " + REFUSED in lines  # seen on the next screenshot
        if refuse_once:  # the retry went down
            assert sorted(b[1] for b in editor.placed) == list(range(8, 24))
            assert all(s.status == "placed" for s in report.steps), report.to_json()
        else:
            assert got[(14, 30)].status == "failed" and got[(14, 30)].note == REFUSED
            assert sorted(b[1] for b in editor.placed) == [x for x in range(8, 24) if x != 14]
            assert ("wall", 14, 30) not in builder.pieces


def test_skips_the_first_drop_onto_a_taken_tile(tmp_path, edit_mode, grid, blank_editor):
    from basebot.autobuild import REFUSED

    class CountingEditor(FakeEditor):
        drops = 0

        def drag_path(self, points, step=0.15):
            self.drops += 1
            super().drag_path(points, step)

    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = CountingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                            drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    editor.placed = [["x_bow", 14, 12]]
    builder = AutoBuilder(editor, lib, grid, log=lambda m: None)
    builder.resume([("x_bow", 14, 12, (14, 12))])
    report = builder.build(Layout(buildings=[Building("x_bow", 14, 12), Building("wall", 15, 13)]))
    assert [(s.status, s.note) for s in report.steps] == [("failed", REFUSED)]
    assert editor.drops == 1  # only the retry tried it


def test_game_display_finds_the_games_window():
    from basebot.device import game_display

    other_window = (
        "Display #2 (activities from top to bottom):\nDisplay #0 (activities from top to bottom):\n"
        "Display #3 (activities from top to bottom):\n"
        "  ResumedActivity: ActivityRecord{1 u0 com.supercell.clashofclans/com.supercell.titan.GameApp t18}\n")
    main = ("Display #0 (activities from top to bottom):\n"
            "  ResumedActivity: ActivityRecord{2 u0 com.supercell.clashofclans/com.supercell.titan.GameApp t9}\n")
    assert game_display(other_window) == 3
    assert game_display(main) == 0
    assert game_display("Display #0 (activities from top to bottom):\n") is None


def test_raw_screencap_decodes_like_png():
    import struct

    from basebot.device import decode_raw_screencap

    bgr = np.random.default_rng(0).integers(0, 256, (6, 5, 3), np.uint8)
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA).tobytes()
    for header in (struct.pack("<III", 5, 6, 1), struct.pack("<IIII", 5, 6, 1, 0)):  # old and new Android
        assert np.array_equal(decode_raw_screencap(header + rgba), bgr)
    assert decode_raw_screencap(struct.pack("<III", 5, 6, 5) + rgba) is None  # another pixel format
    assert decode_raw_screencap(b"\x89PNG....") is None


def test_timed_screen_keeps_the_last_screenshot_until_an_input():
    from basebot.autobuild import TimedScreen

    class Screen:
        def screenshot(self):
            return np.zeros((2, 2, 3), np.uint8)

        def tap(self, x, y):
            pass

    s = TimedScreen(Screen())
    assert s.last is None
    shot = s.screenshot()
    assert s.last is shot
    s.tap(1, 2)
    assert s.last is None and s.calls == {"screenshot": 1, "tap": 1}
    try:
        s.drag_tap
        raise AssertionError("drag_tap should be missing")
    except AttributeError:
        pass


def test_tray_labels_are_cached_for_identical_pictures(tmp_path, edit_mode):
    lib = make_library(tmp_path, edit_mode, LABELS)
    want = [c.label for c in lib.label_tray(edit_mode, find_tray(edit_mode)).cards]
    calls = []
    real = lib.classify
    lib.classify = lambda icon: calls.append(1) or real(icon)
    again = [c.label for c in lib.label_tray(edit_mode.copy(), find_tray(edit_mode)).cards]
    assert again == want and not calls  # same pictures: nothing compared again
    changed = edit_mode.copy()
    c = find_tray(edit_mode).cards[0]
    changed[c.y0 + 60: c.y0 + 70, c.x0 + 40: c.x0 + 50] = 0
    lib.label_tray(changed, find_tray(edit_mode))
    assert len(calls) == 1  # only the card whose picture changed


def test_drop_and_deselect_is_one_command_when_the_device_can(grid, tmp_path, edit_mode):
    did = []

    class Plain:
        def drag_path(self, points, step=0.15):
            did.append("drag_path")

        def tap(self, x, y):
            did.append("tap")

    class Combined(Plain):
        def drag_tap(self, points, step, tap):
            did.append("drag_tap")

    lib = make_library(tmp_path, edit_mode, LABELS)
    for screen, want in ((Plain(), ["drag_path", "tap"]), (Combined(), ["drag_tap"])):
        did.clear()
        AutoBuilder(screen, lib, grid, log=lambda m: None).drop_and_deselect([(0, 0), (5, 5)], (1, 1))
        assert did == want


def test_fill_spots_avoid_refused_tiles_while_there_is_room(grid, tmp_path, edit_mode):
    lib = make_library(tmp_path, edit_mode, LABELS)
    b = AutoBuilder(None, lib, grid, log=lambda m: None)
    first = b.free_spot(3, [], set(), spread=False)
    b.bad_tiles[first[0]: first[0] + 3, first[1]: first[1] + 3] = True
    second = b.free_spot(3, [], set(), spread=False)
    assert second is not None and not b.bad_tiles[second[0]: second[0] + 3, second[1]: second[1] + 3].any()
    b.occupied[:] = True  # no room at all except under the refused spot
    b.occupied[first[0]: first[0] + 3, first[1]: first[1] + 3] = False
    assert b.free_spot(3, [], set(), spread=False) == first  # then it's tried again rather than nothing


def test_build_log_has_timings(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                        drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    lines = []
    AutoBuilder(editor, lib, grid, log=lines.append).build(Layout(buildings=[Building("x_bow", 14, 12)]))
    assert lines[0].startswith("[1/1] x_bow -> (14, 12): placed [") and lines[0].endswith("s]")
    assert lines[-1].startswith("--- timing (build): ") and "screenshot" in lines[-1]


def test_resume_forgets_walls_that_didnt_go_down():
    from basebot.autobuild import read_build_log

    log = """[1/3] wall -> (1, 1): placed (not checked)
[2/3] wall -> (2, 1): placed (not checked)
[recheck] wall -> (2, 1): failed refused: the spot is taken
[3/3] wall -> (3, 1): placed"""
    assert read_build_log(log) == [("wall", 1, 1, (1, 1)), ("wall", 3, 1, (3, 1))]


def test_gives_up_on_a_type_that_never_goes_down(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    walls = [Building("wall", x, 30) for x in range(10, 16)]
    editor = RefusingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                            refuse={(x, 30) for x in range(10, 16)})
    report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(Layout(buildings=walls))
    notes = [s.note for s in report.steps]
    assert len(report.steps) == len(walls) and "none left in the tray" in notes  # stopped trying


def test_grid_ignores_a_covered_corner():
    # Empty layout, not fully zoomed out: the "Drag buildings from the inventory" hint covers
    # the lawn's bottom corner. The grid must still be the true diamond (it once came out
    # skewed by a tile at the bottom, putting builds half a tile off).
    from basebot.grid import checker_grid

    img = load_image(FIX / "edit_mode_hint.webp")
    g = checker_grid(img, find_tray(img).top)
    assert abs(g.top[0] - g.bottom[0]) < 2 and abs(g.left[1] - g.right[1]) < 2
    assert abs(g.bottom[1] - (2 * g.left[1] - g.top[1])) < 2
    assert abs(g.bottom[1] - 954) < 4


def test_fit_diamond_rebuilds_the_odd_corner_out():
    from basebot.grid import _fit_diamond

    true = [(800, 200), (1300, 575), (800, 950), (300, 575)]
    assert np.allclose(_fit_diamond(*true), true)
    for k in range(4):
        bad = list(true)
        bad[k] = (bad[k][0] + 23, bad[k][1] - 17)
        assert np.allclose(_fit_diamond(*bad), true, atol=0.5), k


def test_fill_puts_leftovers_inside_the_walls(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    labels = {0: "wall", 3: "town_hall", 6: "bomb", 7: "giant_bomb"}
    lib = make_library(tmp_path, edit_mode, labels)
    # a 10x10 ring of walls with the town hall inside
    ring = [(x, y) for x in range(12, 22) for y in (12, 21)] + [(x, y) for y in range(13, 21) for x in (12, 21)]
    editor = FakeEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                        drop=(-1.4, -0.9), counts={0: len(ring), 3: 1, 6: 3, 7: 1})
    layout = Layout(buildings=[Building("town_hall", 15, 15)] + [Building("wall", x, y) for x, y in ring])
    builder = AutoBuilder(editor, lib, grid, log=lambda m: None)
    builder.build(layout)
    filled = builder.fill()
    traps = [b for b in editor.placed if b[0] in ("bomb", "giant_bomb")]
    assert sorted(b[0] for b in traps) == ["bomb", "bomb", "bomb", "giant_bomb"], [r.__dict__ for r in filled]
    # every trap went down (a refused spot is fine: it tries the next one)
    assert [r.status for r in filled].count("placed") == 4, [r.__dict__ for r in filled]
    assert len(filled) <= 6
    for key, x, y in traps:  # inside the ring, clear of the town hall
        s = get_type(key).size
        assert 12 < x and x + s <= 21 and 12 < y and y + s <= 21, (key, x, y)
        assert not (x < 19 and 15 < x + s and y < 19 and 15 < y + s)


def test_fill_spots_used_up_cards_without_sweeping_for_each(tmp_path, edit_mode, grid, blank_editor):
    # A card leaves the tray when its last piece goes down. The fill used to sweep the whole tray
    # (40-100 s in the game) each time a size ran out, to be sure; now it notes the card going
    # and checks them all in one sweep at the end.
    blank, tray = blank_editor
    labels = {0: "wall", 3: "town_hall", 6: "bomb", 7: "giant_bomb"}
    lib = make_library(tmp_path, edit_mode, labels)

    class Counting(FakeEditor):
        sweeps = 0

        def drag(self, x1, y1, x2, y2, ms=700):
            if abs(y2 - y1) < 20 and y1 > self.tray.y0:  # sliding the tray
                self.sweeps += 1
                return
            super().drag(x1, y1, x2, y2, ms)

    editor = Counting(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                      counts={0: 0, 3: 0, 6: 3, 7: 2})
    builder = AutoBuilder(editor, lib, grid, log=lambda m: None)
    filled = builder.fill()
    assert sorted(b[0] for b in editor.placed) == ["bomb"] * 3 + ["giant_bomb"] * 2, [r.__dict__ for r in filled]
    # the opening look at the whole tray and the closing check: one sweep (both ways) each.
    # Before: another for every size that ran out.
    assert editor.sweeps <= 4, editor.sweeps


def test_missed_pieces_free_their_tiles_for_the_fill():
    """A 3x3 that never went down used to keep its spot reserved, so a leftover mortar found
    "no room" with gaps on the lawn."""
    from basebot.autobuild import REFUSED, AutoBuilder, BuildReport, StepResult

    layout = Layout(buildings=[Building("mortar", 10, 10), Building("mortar", 20, 20), Building("wall", 5, 5)])
    report = BuildReport([StepResult("mortar", 10, 10, "placed"),
                          StepResult("mortar", 20, 20, "failed", note="nothing appeared"),
                          StepResult("wall", 5, 5, "failed", note=REFUSED)])
    b = AutoBuilder.__new__(AutoBuilder)
    b.planned = np.ones((44, 44), bool)
    b.planned_walls = np.zeros((44, 44), bool)
    b.release_missed(layout, report)
    assert b.planned[10:13, 10:13].all()  # placed: still kept
    assert not b.planned[20:23, 20:23].any() and not b.planned[5, 5]  # missed: free again
    assert b.planned.sum() == 9
    assert [(m.type, m.x, m.y) for m in b.missed] == [("mortar", 20, 20)]  # its own spot first in the fill
    assert b.refused_spots == {(5, 5)}  # the game said that spot's taken: not retried


class RemovingEditor(FakeEditor):
    """FakeEditor where tapping a building selects it and shows the game's Remove button;
    pressing Remove puts it back in the tray (its card's count goes back up)."""

    BUTTON = (60, 120)  # top-left of the drawn Remove button

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from basebot.share import UI_DIR
        self.button = cv2.imread(str(UI_DIR / "remove_button.png"))
        k = self.base.shape[1] / 1600  # the game's UI scales with the screen, like the bot expects
        self.button = cv2.resize(self.button, None, fx=k, fy=k)
        self.selected = None
        self.removed = []

    def screenshot(self):
        out = super().screenshot()
        if self.selected is not None:
            x, y = self.BUTTON
            out[y: y + self.button.shape[0], x: x + self.button.shape[1]] = self.button
        return out

    def tap(self, x, y):
        bx, by = self.BUTTON
        if self.selected is not None and bx <= x <= bx + self.button.shape[1] and by <= y <= by + self.button.shape[0]:
            self.placed.remove(self.selected)
            self.removed.append(tuple(self.selected))
            i = next(i for i, k in self.labels.items() if k == self.selected[0])
            self.used[i] -= 1
            self.selected = None
            return
        self.selected = None
        tile = self.grid.to_tile([(x, y)])[0]
        for b in self.placed:
            s = get_type(b[0]).size
            if b[1] <= tile[0] < b[1] + s and b[2] <= tile[1] < b[2] + s:
                self.selected = b
                return


def test_removes_misplaced_pieces_and_drops_them_again(tmp_path, edit_mode, grid, blank_editor):
    # The aim starts off: the first drops land wrong, are taken back to the tray with Remove and
    # dropped again; the builder adapts and the layout ends up exact.
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = RemovingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                            drop=(-0.6, -1.9))
    report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(LAYOUT)
    assert editor.removed, "expected at least one piece to be removed and re-dropped"
    assert all(s.status in ("placed", "misplaced") for s in report.steps), report.to_json()
    assert len(report.steps) == len(LAYOUT.buildings)
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)


def test_remove_trusts_the_tray_over_the_lawn(tmp_path, edit_mode, grid, blank_editor):
    # 2026-12-07: Remove took a wall standing behind an Inferno Tower. The wall's tiles showed no
    # change (the tower's sprite covers them) but the tower's did, so the builder decided the
    # tower had gone, queued it again and looked for its card for a minute. The wall's card
    # count going up in the tray says what really went.
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = RemovingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))})
    editor.placed = [["x_bow", 20, 20], ["wall", 19, 18]]
    editor.used = {0: 2, 5: 1}
    b = AutoBuilder(editor, lib, grid, log=lambda m: None)
    b.mark_patch("x_bow", 20, 20)
    b.mark_patch("wall", 19, 18)
    before = editor.screenshot()
    misread = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    misread[20:23, 20:23] = True  # the lawn says: the x_bow's tiles emptied, the wall's didn't
    b.changed_tiles = lambda *a: misread
    removed = b.remove_piece("wall", (19, 18), before, find_tray(before), (5.0, 5.0))
    assert editor.removed == [("wall", 19, 18)]
    assert removed == ("wall", 19, 18)
    assert ("x_bow", 20, 20) in b.pieces and not b.requeue


def test_returned_types_reads_the_card_that_went_up(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))})
    editor.used = {0: 2, 5: 1}
    b = AutoBuilder(editor, lib, grid, log=lambda m: None)
    before = editor.screenshot()
    assert b.returned_types(before, before) is None  # nothing changed: can't say
    editor.used[5] = 0
    assert b.returned_types(before, editor.screenshot()) == {"x_bow"}
    editor.used[0] = 1  # two cards changed at once: too much to read
    assert b.returned_types(before, editor.screenshot()) is None


def test_forest_scenery_lawn_and_tray():
    """The forest scenery (account 2): its lake is card-blue right above the tray, the grass
    round the lawn is green too, and it doesn't zoom out far enough to show the top corner."""
    from basebot.grid import checker_grid

    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "forest_empty_edit.webp"))
    tray = find_tray(img)
    assert tray.y0 > 980 and len(tray.cards) == 8  # not the lake
    g = checker_grid(img, tray.top)
    for got, want in zip((g.top, g.right, g.bottom, g.left), ((905, 0), (1505, 451), (905, 903), (304, 452))):
        assert np.hypot(got[0] - want[0], got[1] - want[1]) < 8, (got, want)


def test_fill_reports_and_saves_cards_it_cant_name(tmp_path, edit_mode, grid, blank_editor):
    # 2026-12-09: the Skeleton Trap card no longer matched its labelled picture, so the fill
    # never looked for it and four traps stayed in the tray without a word. Now the cards it
    # can't name are counted and their pictures saved for labelling (once each).
    blank, tray = blank_editor
    labels = {0: "wall", 6: "bomb"}
    lib = make_library(tmp_path, edit_mode, labels)
    editor = FakeEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                        counts={6: 2})
    unnamed = sum(1 for c in tray.cards if lib.classify(c.icon(blank))[0] is None)
    assert unnamed, "the fixture's tray should have cards with no label"
    builder = AutoBuilder(editor, lib, grid, log=lambda m: None)
    builder.fill()
    assert builder.unrecognised_count >= 1
    saved = sorted((tmp_path / "_unlabelled").glob("card_*.png"))
    assert saved and len(saved) == len(builder.unrecognised)
    again = AutoBuilder(editor, IconLibrary(tmp_path), grid, log=lambda m: None)
    again.fill()
    assert again.unrecognised_count == builder.unrecognised_count  # still reported...
    assert again.unrecognised == [] and sorted((tmp_path / "_unlabelled").glob("card_*.png")) == saved  # ...saved once


def test_game_in_its_own_window_is_reopened_on_the_main_screen(monkeypatch):
    from types import SimpleNamespace

    import basebot.device as dev

    monkeypatch.setattr(dev.time, "sleep", lambda s: None)
    app = "com.supercell.clashofclans/com.supercell.titan.GameApp"

    def activities(display):
        return (f"Display #0 (activities from top to bottom):\nDisplay #{display} (activities from top to bottom):\n"
                f"  ResumedActivity: ActivityRecord{{1 u0 {app} t18}}\n")

    class FakeDevice:
        def __init__(self, moves=True):
            self.display, self.moves, self.calls = 4, moves, []

        def _run(self, *args, check=True, timeout=30):
            self.calls.append(args)
            out = ""
            if args[:3] == ("shell", "dumpsys", "activity"):
                out = activities(self.display)
            elif args[:3] == ("shell", "am", "start"):
                self.display = 0 if self.moves else self.display + 1  # MuMu keep-alive: yet another window
            elif args[:3] == ("shell", "dumpsys", "SurfaceFlinger"):
                out = "Display 4619827259835644672 (HWC display 0)\n"
            return SimpleNamespace(stdout=out.encode())

    d = FakeDevice()
    assert dev.main_display_id(d) == "4619827259835644672"
    assert ("shell", "am", "force-stop", dev.GAME_PACKAGE) in d.calls
    assert ("shell", "am", "start", "--display", "0", "-n", app) in d.calls

    stuck = FakeDevice(moves=False)  # MuMu reopens it in a new window: give up at once, say what to change
    import pytest
    with pytest.raises(dev.DeviceError, match="keep apps alive"):
        dev.main_display_id(stuck)
    assert sum(c[:3] == ("shell", "am", "start") for c in stuck.calls) == 1
