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

    subtle_patches = False  # grass patches as faint as the game's (a ~30 change), not a solid colour

    def screenshot(self):
        out = self.base.copy()
        # Grass patches first and all alike: where two overlap, nothing changes on screen.
        mask = np.zeros(out.shape[:2], np.uint8)
        for key, x, y in self.placed:
            s = get_type(key).size
            patch = self.grid.to_px([(x - 1, y - 1), (x + s + 1, y - 1), (x + s + 1, y + s + 1), (x - 1, y + s + 1)])
            cv2.fillConvexPoly(out if not self.subtle_patches else mask, patch.astype(np.int32),
                               (120, 220, 160) if not self.subtle_patches else 255)
        if self.subtle_patches:
            out[mask > 0] = np.clip(out[mask > 0].astype(int) + 30, 0, 255).astype(np.uint8)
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
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(LAYOUT)
    return editor, report


def test_builds_layout_in_fake_editor(tmp_path, edit_mode, grid, blank_editor):
    # The game behaves as measured: every drop lands first time, and each is located right.
    editor, report = run_fake_build(tmp_path, edit_mode, grid, blank_editor, drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    got = sorted(tuple(b) for b in editor.placed)
    want = sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)
    assert got == want, report.to_json()
    assert all(s.status == "placed" for s in report.steps), report.to_json()


def test_learns_a_different_drop_offset(tmp_path, edit_mode, grid, blank_editor):
    # A device that lifts buildings a tile differently: the first drops miss and are taken back
    # off, then the builder adapts and they all land right.
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = RemovingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                            drop=(-0.6, -1.9))
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(LAYOUT)
    assert editor.removed, report.to_json()
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in LAYOUT.buildings)


def test_edge_buildings_land_when_the_grid_reads_a_little_out(tmp_path, edit_mode, grid, blank_editor):
    # As fitted from the builds up to 2026-12-24: 3x3s land 1.15 tiles from the finger in x, give or
    # take 0.05 (1.1 here), and the grid the builder reads is up to 0.15 of a tile inside the real
    # one at the village's edges. Aimed with the walls' offset (-1.5), these land on x = 1, not 0.
    from basebot.grid import VillageGrid

    blank, tray = blank_editor
    labels = {0: "wall", 5: "cannon"}
    lib = make_library(tmp_path, edit_mode, labels)
    e = 0.15
    real = VillageGrid(*(tuple(map(float, p)) for p in
                         grid.to_px([(-e, -e), (44 + e, -e), (44 + e, 44 + e), (-e, 44 + e)])))
    edges = [("cannon", x, y) for x, y in ((0, 10), (0, 24), (12, 0), (30, 0), (41, 12), (41, 28), (20, 20))]
    walls = [("wall", x, y) for x, y in ((10, 16), (16, 30), (28, 12), (32, 32))]  # down first, as in a build
    for walls_drop in (-1.5, -1.4):
        editor = FakeEditor(blank, real, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))})
        land = editor._land
        editor._land = lambda px, size, offset=(0.0, 0.0): land(  # noqa: B023
            px, size, offset if not np.any(offset) else (walls_drop if size == 1 else -1.1, -1.0))
        layout = Layout(buildings=[Building(*p) for p in walls + edges])
        report = AutoBuilder(editor, lib, grid, log=lambda m: None).build(layout)
        assert sorted(tuple(p) for p in editor.placed) == sorted(walls + edges), report.to_json()
        assert all(s.status == "placed" for s in report.steps), report.to_json()


def test_multi_mortar_goes_down_from_a_mortar_card(tmp_path, edit_mode, grid, blank_editor):
    # The game has no Multi Mortar card: it's a Mortar until its mode is set on the layout.
    blank, tray = blank_editor
    labels = {0: "wall", 5: "mortar"}
    lib = make_library(tmp_path, edit_mode, labels)
    editor = FakeEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                        drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    layout = Layout(buildings=[Building("mortar", 14, 12), Building("multi_mortar", 28, 16)])
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(layout)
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
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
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
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(LAYOUT)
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
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(Layout(buildings=walls))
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
        builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lines.append, wall_check_every=4)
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
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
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
        AutoBuilder(screen, lib, grid, wall_runs=False, log=lambda m: None).drop_and_deselect([(0, 0), (5, 5)], (1, 1))
        assert did == want


def test_fill_spots_avoid_refused_tiles_while_there_is_room(grid, tmp_path, edit_mode):
    lib = make_library(tmp_path, edit_mode, LABELS)
    b = AutoBuilder(None, lib, grid, wall_runs=False, log=lambda m: None)
    first = b.free_spot(3, [], set(), spread=False)
    b.bad_tiles[first[0]: first[0] + 3, first[1]: first[1] + 3] = True
    second = b.free_spot(3, [], set(), spread=False)
    assert second is not None and not b.bad_tiles[second[0]: second[0] + 3, second[1]: second[1] + 3].any()
    b.occupied[:] = True  # no room at all except under the refused spot
    b.occupied[first[0]: first[0] + 3, first[1]: first[1] + 3] = False
    assert b.free_spot(3, [], set(), spread=False) == first  # then it's tried again rather than nothing


def test_build_log_has_timings(tmp_path, edit_mode, grid, blank_editor, monkeypatch):
    from basebot import pace

    for k in pace.SAFE:  # a pause on trial in this machine's own .env adds a line to the log
        monkeypatch.delenv(pace.MAIN_VAR + k.upper(), raising=False)
        monkeypatch.setitem(pace.PACE, k, pace.usual()[k])
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                        drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    lines = []
    AutoBuilder(editor, lib, grid, wall_runs=False, log=lines.append).build(Layout(buildings=[Building("x_bow", 14, 12)]))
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
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(Layout(buildings=walls))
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
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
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
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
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
    report = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None).build(LAYOUT)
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
    b = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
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
    b = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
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
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
    builder.fill()
    assert builder.unrecognised_count >= 1
    saved = sorted((tmp_path / "_unlabelled").glob("card_*.png"))
    assert saved and len(saved) == len(builder.unrecognised)
    again = AutoBuilder(editor, IconLibrary(tmp_path), grid, wall_runs=False, log=lambda m: None)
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


# ---- walls in straight runs (the editor's wall arrows) --------------------------


def test_plan_legs_chains_runs_round_corners():
    from basebot.wallruns import Leg, plan_legs

    # An L: one drop and a drag along the top, then a drag down from its end.
    walls = {(x, 0) for x in range(6)} | {(5, y) for y in range(1, 4)}
    assert plan_legs(walls) == ([Leg(None, "+x", [(x, 0) for x in range(6)]),
                                 Leg((5, 0), "+y", [(5, 1), (5, 2), (5, 3)])], [])
    # The other L: the top is started from its far end, so the chain can turn at the near one.
    walls = {(x, 0) for x in range(6)} | {(0, y) for y in range(1, 4)}
    assert plan_legs(walls) == ([Leg(None, "-x", [(x, 0) for x in range(5, -1, -1)]),
                                 Leg((0, 0), "+y", [(0, 1), (0, 2), (0, 3)])], [])
    # A ring: the long sides take the corners, so the chain turns by taking a corner first
    # (the right side's drag just goes one further) and goes on round.
    ring = {(x, y) for x in range(10, 21) for y in (10, 18)} | {(x, y) for x in (10, 20) for y in range(11, 18)}
    legs, singles = plan_legs(ring)
    assert [(g.anchor, g.direction, len(g.tiles)) for g in legs] == [
        (None, "+x", 11), ((20, 10), "+y", 8), ((20, 18), "-x", 10), ((10, 18), "-y", 7)]
    assert singles == []
    # Too short to be worth a drop and a drag, and touching nothing: one by one.
    assert plan_legs({(0, 0), (1, 0), (5, 5)}) == ([], [(0, 0), (1, 0), (5, 5)])


def test_plan_legs_covers_every_wall_once():
    import random

    from basebot.generate import ring_walls
    from basebot.wallruns import AXES, plan_legs

    walls = ring_walls(random.Random(3))
    legs, singles = plan_legs(walls)
    laid = [t for g in legs for t in g.tiles] + singles
    assert sorted(laid) == sorted(walls)
    assert len(legs) < len(walls) / 4  # far fewer drags than walls
    for i, g in enumerate(legs):
        # each leg goes on from the last wall of the one before (the only one with the big
        # arrows), or starts with a drop, and runs straight along its direction
        assert g.anchor is None or g.anchor == legs[i - 1].tiles[-1]
        dx, dy = AXES[g.direction]
        start = g.anchor if g.anchor is not None else (g.tiles[0][0] - dx, g.tiles[0][1] - dy)
        assert g.tiles == [(start[0] + k * dx, start[1] + k * dy) for k in range(1, len(g.tiles) + 1)]


def test_arrow_aim_learns_how_far_short_runs_stop():
    from basebot.wallruns import ArrowAim

    aim = ArrowAim({"+x": 0.0, "-x": 2.0, "+y": 0.5, "-y": 1.0})
    assert aim.finger("+x", 5) == 5.0
    for _ in range(3):  # runs keep stopping a tile short of where the finger is
        aim.learn("+x", 5.0, 4)
    assert aim.bias("+x") == 1.0 and aim.finger("+x", 3) == 4.0
    assert aim.finger("-x", 3) == 5.0  # other directions keep their own


class ArrowEditor(RemovingEditor):
    """RemovingEditor with the game's wall arrows, as measured on 2026-12-21.

    A selected wall whose card (its level) has more than LOW_STOCK walls left in the tray shows a
    big arrow along
    each grid direction with two tiles free or more (none towards a neighbour or into a one-tile
    gap), ARROW_GRAB tiles out. Dragging one (at least ~2 tiles along it, or it doesn't count)
    lays a line of walls from that card towards where the finger lets go, ending ``bias`` tiles
    short of it (per direction) or at anything in the way (it goes on past a wall), or when the
    card runs out; the line's last wall is left selected. A drag that goes out and comes back
    ends ``short_extra`` tiles further short (per direction). A wall whose card is down to
    LOW_STOCK shows small arrows a tile out instead, and dragging one moves the wall
    (``moved``). A piece dropped from the tray is selected."""

    subtle_patches = True

    def __init__(self, *args, bias=None, short_extra=None, hidden=(), **kwargs):
        from basebot.wallruns import ARROW_BIAS

        super().__init__(*args, **kwargs)
        self.bias = dict(ARROW_BIAS if bias is None else bias)
        self.short_extra = short_extra or {}
        self.hidden = set(hidden)  # big arrows that are there but don't show (behind walls in front)
        self.arrow_drags = 0
        self.drops = 0
        self.card_of = {}  # wall tile -> the card it came from
        self.moved = []

    def stock(self, card):
        return self.counts.get(card, 1) > 0

    def big_arrows(self, card):
        from basebot.wallruns import LOW_STOCK

        return self.counts.get(card, LOW_STOCK + 1) > LOW_STOCK

    def arrows(self, big=True):
        """Where the selected wall's arrows are drawn."""
        from basebot.wallruns import ARROW_GRAB, AXES

        sel = self.selected
        if sel is None or sel[0] != "wall":
            return {}
        _, wx, wy = sel
        if self.big_arrows(self.card_of.get((wx, wy))) != big:
            return {}
        k = ARROW_GRAB if big else 1.0
        return {d: self.grid.to_px([(wx + 0.5 + k * dx, wy + 0.5 + k * dy)])[0]
                for d, (dx, dy) in AXES.items()
                if not big or (self._free("wall", wx + dx, wy + dy) and self._free("wall", wx + 2 * dx, wy + 2 * dy))}

    def screenshot(self):
        out = super().screenshot()
        tw = self.grid.tile_width_px
        for d, p in self.arrows().items():  # big: a long pale arrow out to ~2.5 tiles
            if d in self.hidden:
                continue
            c = self.grid.to_px([(self.selected[1] + 0.5, self.selected[2] + 0.5)])[0]
            q = c + (p - c) * 1.6
            cv2.line(out, (int(c[0]), int(c[1])), (int(q[0]), int(q[1])), (235, 245, 240), int(0.5 * tw))
        for p in self.arrows(big=False).values():  # small: a green chevron a tile out
            cv2.circle(out, (int(p[0]), int(p[1])), int(0.2 * tw), (60, 220, 60), -1)
        return out

    def drag_path(self, points, step=0.15):
        from basebot.wallruns import AXES

        x0, y0 = points[0]
        tw = self.grid.tile_width_px
        if any(np.hypot(p[0] - x0, p[1] - y0) < 0.4 * tw for p in self.arrows(big=False).values()):
            self.moved.append(tuple(self.selected))  # a small arrow: the wall moves
            self.selected[1], self.selected[2] = self._land(points[-1], 1)
            return
        d = next((d for d, p in self.arrows().items() if np.hypot(p[0] - x0, p[1] - y0) < 0.4 * tw), None)
        if d is None:
            n = len(self.placed)
            super().drag_path(points, step)
            if len(self.placed) > n:
                self.drops += 1
                self.selected = self.placed[-1]
                if self.selected[0] == "wall":
                    self.card_of[(self.selected[1], self.selected[2])] = self.last_card
            return
        step_px = float(np.hypot(*(self.grid.to_px([(1, 0)])[0] - self.grid.to_px([(0, 0)])[0])))
        if max(np.hypot(px - x0, py - y0) for px, py in points) < 2.0 * step_px:
            return  # too short (2 tiles along the arrow; 2.45 is seen to count): the game ignores it
        self.arrow_drags += 1
        _, wx, wy = self.selected
        dx, dy = AXES[d]
        along = [float(np.dot(t - (wx + 0.5, wy + 0.5), (dx, dy))) for t in self.grid.to_tile(points)]
        f = along[-1]
        bias = self.bias[d] + (self.short_extra.get(d, 0.0) if max(along) > f + 1 else 0.0)
        card = self.card_of[(wx, wy)]
        for k in range(1, int(np.floor(f + 0.5 - bias)) + 1):
            t = (wx + k * dx, wy + k * dy)
            if any(b[0] == "wall" and (b[1], b[2]) == t for b in self.placed):
                continue  # the line goes on past a wall already down
            if not self._free("wall", *t) or not self.stock(card):
                break
            self.placed.append(["wall", *t])
            self.card_of[t] = card
            self.used[card] = self.used.get(card, 0) + 1
            if card in self.counts:
                self.counts[card] -= 1
            self.selected = self.placed[-1]


def run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout, editor_cls=None, **editor_kwargs):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = (editor_cls or ArrowEditor)(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                                         drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, **editor_kwargs)
    lines = []
    builder = AutoBuilder(editor, lib, grid, log=lines.append, wall_runs=True)
    builder.select_pause = 0
    report = builder.build(layout)
    return editor, report, "\n".join(lines)


def test_wall_runs_lay_a_ring_in_one_chain(tmp_path, edit_mode, grid, blank_editor):
    ring = [(x, y) for x in range(10, 21) for y in (10, 18)] + [(x, y) for x in (10, 20) for y in range(11, 18)]
    layout = Layout(buildings=[Building("town_hall", 13, 13), Building("x_bow", 24, 24)]
                    + [Building("wall", x, y) for x, y in ring])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout)
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert len(report.steps) == len(layout.buildings)
    assert editor.drops == 1 + 2 and editor.arrow_drags == 4, log  # one wall dropped, then round the ring
    assert [s.type for s in report.steps][:len(ring)] == ["wall"] * len(ring)  # walls first
    assert not editor.moved


def test_wall_runs_correct_short_and_long_runs(tmp_path, edit_mode, grid, blank_editor):
    # The arrows don't stop where the builder first thinks: +x runs end a tile shorter (it drags
    # on from the end, then aims further), and +y runs a tile longer (the extra wall goes back
    # to the tray; the chain then starts again with a drop). The layout ends up exact.
    top = [(x, 10) for x in range(8, 20)]
    side = [(19, y) for y in range(11, 16)]
    other = [(x, 25) for x in range(8, 14)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in top + side + other])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        bias={"+x": 1.0, "-x": 2.0, "+y": -0.5, "-y": 1.0})
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert len(report.steps) == len(layout.buildings)
    assert editor.removed == [("wall", 19, 16)], log  # the side's extra wall
    assert "took it back off" in log and not editor.moved


def test_wall_runs_never_drag_without_the_big_arrow_showing(tmp_path, edit_mode, grid, blank_editor):
    # A tap that doesn't select the wall leaves no arrow to grab: dragging anyway would pan the
    # camera (a trial build on 2026-12-21 lost the view that way). The builder looks first,
    # taps again, and a long run still goes down whole.
    class FlakySelect(ArrowEditor):
        def tap(self, x, y):
            tile = tuple(int(v) for v in np.floor(self.grid.to_tile([(x, y)])[0]))
            missed = self.__dict__.setdefault("missed", set())
            if any(b[0] == "wall" and (b[1], b[2]) == tile for b in self.placed) and tile not in missed:
                missed.add(tile)  # the first tap on each wall does nothing
                return
            super().tap(x, y)

    layout = Layout(buildings=[Building("wall", 6, y) for y in range(10, 33)])  # 23 in a row, like the trial's
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout, editor_cls=FlakySelect)
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert "didn't show its +y arrow" in log
    assert editor.drops == 1 and editor.arrow_drags == 1 and not editor.moved, log


def test_wall_runs_start_afresh_when_a_level_runs_out(tmp_path, edit_mode, grid, blank_editor):
    # A wall whose level has run out in the tray only shows the small arrows that move it, so the
    # chain can't go on from it: the next line starts with a drop from another wall card, and
    # nothing is ever dragged by its small arrows.
    top = [(x, 10) for x in range(8, 20)]
    side = [(19, y) for y in range(11, 16)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in top + side])
    blank, tray = blank_editor
    labels = {0: "wall", 1: "wall", 3: "town_hall", 5: "x_bow"}  # two levels of wall
    lib = make_library(tmp_path, edit_mode, labels)
    editor = ArrowEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                         drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, counts={0: 12})  # just enough for the top
    lines = []
    builder = AutoBuilder(editor, lib, grid, log=lines.append, wall_runs=True)
    builder.select_pause = 0
    report = builder.build(layout)
    log = "\n".join(lines)
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert not editor.moved, log
    assert editor.drops == 2 and "didn't show its +y arrow" in log, log  # the side started again with a drop


def test_wall_runs_leave_a_card_alone_once_its_arrows_stop_showing(tmp_path, edit_mode, grid, blank_editor):
    # The trial build of 2026-12-21: the first wall card (25 walls) laid a 23-wall line, then its
    # arrows stopped showing with 2 left. Every later chain dropped its first wall from that same
    # card and failed too, until it was empty. Now the next chain starts from another card.
    line = [(6, y) for y in range(10, 33)]  # 23 in a row
    turn = [(7, 32), (7, 33), (7, 34)]  # on round the corner: needs card 0's arrows
    other = [(x, 25) for x in range(12, 22)]  # a chain of its own
    layout = Layout(buildings=[Building("wall", x, y) for x, y in line + turn + other])
    blank, tray = blank_editor
    labels = {0: "wall", 1: "wall", 3: "town_hall", 5: "x_bow"}  # two levels of wall
    lib = make_library(tmp_path, edit_mode, labels)
    editor = ArrowEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                         drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, counts={0: 25})
    lines = []
    builder = AutoBuilder(editor, lib, grid, log=lines.append, wall_runs=True)
    builder.select_pause = 0
    report = builder.build(layout)
    log = "\n".join(lines)
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert not editor.moved, log
    assert log.count("didn't show") == 2 and "nearly out in the tray" in log, log  # two taps on one wall
    assert editor.card_of[other[0]] == 1, log  # the other chain came from the other card
    assert sum(1 for t in other if editor.card_of[t] == 1) == len(other)
    assert editor.drops == 1 + 1 + len(turn), log  # the line, the other chain, the turn one by one


def test_wall_runs_push_further_when_a_short_drag_lays_nothing(tmp_path, edit_mode, grid, blank_editor):
    # Seen on -y turns of one wall: out and back to the usual aim took the wall back up. The
    # builder aims a tile further, then remembers it for the next short drag that way.
    a = [(x, 20) for x in range(6, 16)] + [(x, 19) for x in range(15, 20)]  # +x, -y one, +x
    b = [(x, 30) for x in range(6, 16)] + [(x, 29) for x in range(15, 20)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in a + b])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        short_extra={"-y": 1.0})
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert log.count("laid nothing") == 1, log  # only the first -y turn
    assert editor.drops == 2 and not editor.moved, log


def test_wall_runs_keep_an_overshoot_onto_a_wall_the_layout_wants(tmp_path, edit_mode, grid, blank_editor):
    # +y runs go a tile long: the side's extra wall lands on the bottom line, which wants a wall
    # there anyway. It stays (taking it back could take its neighbour instead), and the bottom
    # line goes on past it.
    top = [(x, 10) for x in range(8, 20)]
    side = [(19, y) for y in range(11, 16)]
    bottom = [(x, 16) for x in range(14, 25)]  # through (19, 16)
    layout = Layout(buildings=[Building("wall", x, y) for x, y in top + side + bottom])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        bias={"+x": 0.0, "-x": 2.0, "+y": -0.5, "-y": 1.0})
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert len(report.steps) == len(layout.buildings)
    assert editor.removed == [] and "took it back off" not in log, log
    assert not editor.moved, log


def test_wall_runs_notice_when_a_take_back_removes_the_wrong_wall(tmp_path, edit_mode, grid, blank_editor):
    # Remove on a run's extra wall took the wall behind it on a trial build (2026-12-21). The
    # builder looks again: the wall that went is dropped again, the extra is left to you.
    class WrongRemove(ArrowEditor):
        def tap(self, x, y):
            bx, by = self.BUTTON
            sel = self.selected
            if (sel is not None and sel[0] == "wall" and bx <= x <= bx + self.button.shape[1]
                    and by <= y <= by + self.button.shape[0]):
                behind = next((b for b in self.placed if b[0] == "wall" and (b[1], b[2]) == (sel[1], sel[2] - 1)), None)
                if behind is not None:
                    self.selected = behind
            super().tap(x, y)

    top = [(x, 10) for x in range(8, 20)]
    side = [(19, y) for y in range(11, 16)]
    other = [(x, 25) for x in range(8, 14)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in top + side + other])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout, editor_cls=WrongRemove,
                                        bias={"+x": 1.0, "-x": 2.0, "+y": -0.5, "-y": 1.0})
    want = {("wall", b.x, b.y) for b in layout.buildings}
    assert {tuple(b) for b in editor.placed} == want | {("wall", 19, 16)}, log
    assert editor.removed == [("wall", 19, 15)], log
    assert "[recheck] wall -> (19, 15): failed (went with" in log, log
    assert "the extra wall at (19, 16) is still there" in log, log
    assert sorted((s.x, s.y) for s in report.steps if s.status == "placed") == sorted((b.x, b.y) for b in layout.buildings)


def test_wall_runs_go_on_past_a_wall_in_the_middle_of_the_line(tmp_path, edit_mode, grid, blank_editor):
    # A -y run went a tile long onto the middle of a later line (trial build, 2026-12-21). The
    # game lays that line on past it in the same drag, and the builder counts the walls beyond.
    # Were the line to stop at it, that wall isn't a line's end, so it shows no big arrows: the
    # builder would start again past it with a drop, without tapping it or blaming the tray.
    top = [(x, 12) for x in range(13, 25)]
    side = [(24, y) for y in range(11, 8, -1)]  # -y from (24, 12)
    later = [(x, 8) for x in range(20, 29)]  # +x, through (24, 8)
    layout = Layout(buildings=[Building("wall", x, y) for x, y in top + side + later])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        bias={"+x": 0.0, "-x": 2.0, "+y": 0.5, "-y": 0.0})
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert editor.removed == [] and not editor.moved, log
    assert "didn't show" not in log and "nearly out" not in log, log
    assert "wall -> (25, 8): placed (arrow drag)" in log and log.count("(arrow drag)") == len(top + side + later) - 2, log


def test_wall_runs_go_on_from_a_wall_a_line_stops_at(tmp_path, edit_mode, grid, blank_editor):
    # As above, but a line that stops at the wall in its way: the rest goes on from that wall
    # (a wall in the middle of a line still shows its arrows where two tiles are free).
    class StopAtWalls(ArrowEditor):
        def drag_path(self, points, step=0.15):
            n = len(self.placed)
            super().drag_path(points, step)
            if len(self.placed) > n + 1 and self.selected is not None:
                new = self.placed[n:]
                d = np.subtract(new[-1][1:], new[0][1:])
                d = d // max(1, np.abs(d).max())
                # keep the new walls up to the first gap from the dragged wall
                start = np.subtract(new[0][1:], d)
                keep = []
                for b in new:
                    if tuple(np.add(start, d * (len(keep) + 1))) != (b[1], b[2]):
                        break
                    keep.append(b)
                for b in new[len(keep):]:
                    self.placed.remove(b)
                    self.used[self.card_of[(b[1], b[2])]] -= 1
                self.selected = keep[-1]

    top = [(x, 12) for x in range(13, 25)]
    side = [(24, y) for y in range(11, 8, -1)]
    later = [(x, 8) for x in range(20, 29)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in top + side + later])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout, editor_cls=StopAtWalls,
                                        bias={"+x": 0.0, "-x": 2.0, "+y": 0.5, "-y": 0.0})
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert editor.removed == [] and not editor.moved, log
    assert "didn't show" not in log and "nearly out" not in log, log
    assert "wall -> (25, 8): placed (arrow drag)" in log and editor.drops == 2, log  # from (24, 8)


def test_progress_counts_walls_laid_in_runs():
    from basebot.remote_build import Progress

    p = Progress(total=10)  # 10 pieces: 6 walls, 4 buildings
    for line in ["walls: 6 in 2 straight runs (1 start with a drop), 0 to drop one by one",
                 "[run 1/2] wall -> (4, 4): placed",
                 "[run 1/2] wall -> (5, 4): placed (arrow drag)",
                 "[run 1/2] wall -> (6, 4): placed (arrow drag)",
                 "[run 2/2] wall -> (6, 5): placed (arrow drag)",
                 "[run 2/2] wall -> (6, 6): placed (arrow drag)",
                 "  a run laid an extra wall at (6, 7); took it back off",
                 "[recheck] wall -> (6, 6): failed (went with an extra wall taken off; it'll go down again)"]:
        p.track(line)
    assert (p.done, p.total, p.placed, p.problems, p.stage) == (4, 10, 4, 0, "walls")
    for line in ["[1/6] wall -> (6, 6): placed [2.1s]", "[2/6] wall -> (9, 9): placed [2.1s]",
                 "[3/6] x_bow -> (20, 20): placed [2.3s]"]:
        p.track(line)
    assert (p.done, p.total, p.placed, p.problems, p.stage) == (7, 10, 7, 0, "buildings")
    assert p.line().startswith("7/10 (70%)")


def test_resume_takes_back_a_run_wall_that_went_again():
    from basebot.autobuild import read_build_log

    log = "\n".join(["[run 1/2] wall -> (4, 4): placed",
                     "[run 1/2] wall -> (5, 4): placed (arrow drag)",
                     "[run 1/2] wall -> (6, 4): placed (arrow drag)",
                     "[recheck] wall -> (5, 4): failed (went with an extra wall taken off; it'll go down again)"])
    assert read_build_log(log) == [("wall", 4, 4, (4, 4)), ("wall", 6, 4, (6, 4))]


def test_wall_runs_are_the_default_and_carry_on_a_resumed_build(tmp_path, edit_mode, grid, blank_editor):
    # A build stopped part way along the ring's top: the walls already down stay, and the runs lay
    # the rest of the ring round them (a line laid past a wall already down is counted through).
    ring = [(x, y) for x in range(10, 21) for y in (10, 18)] + [(x, y) for x in (10, 20) for y in range(11, 18)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in ring] + [Building("town_hall", 13, 13)])
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, LABELS)
    editor = ArrowEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                         drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    wall_card = next(i for i, k in LABELS.items() if k == "wall")
    done = [(x, 10) for x in range(10, 16)]
    for x, y in done:
        editor.placed.append(["wall", x, y])
        editor.card_of[(x, y)] = wall_card
        editor.used[wall_card] = editor.used.get(wall_card, 0) + 1
    lines = []
    builder = AutoBuilder(editor, lib, grid, log=lines.append)
    builder.select_pause = 0
    assert builder.wall_runs
    builder.resume([("wall", x, y, (x, y)) for x, y in done])
    report = builder.build(layout)
    log = "\n".join(lines)
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert len(report.steps) == len(layout.buildings) - len(done)
    # The rest of the ring as two chains (the plan doesn't start from walls already down), then
    # the town hall: no wall left to drop one by one.
    assert editor.drops == 2 + 1 and not editor.moved, log
    assert "0 left to drop one by one" in log, log


def test_wall_runs_leave_a_one_tile_gap_to_a_drop(tmp_path, edit_mode, grid, blank_editor):
    # The full trial build (2026-12-21): a +y run stopped a wall short, leaving one tile before a
    # wall laid earlier. The game shows no arrow into a one-tile gap, and tapping for one twice
    # wrongly blamed the tray. Now that wall is dropped by itself, and the card isn't blamed.
    far = [(x, 33) for x in range(18, 31)]
    top = [(x, 29) for x in range(21, 28)]
    down = [(27, y) for y in range(30, 33)]  # ends next to (27, 33)
    layout = Layout(buildings=[Building("wall", x, y) for x, y in far + top + down])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        bias={"+x": 0.0, "-x": 2.0, "+y": 1.5, "-y": 1.0})  # +y a wall short
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert "only one tile free +y of (27, 31)" in log, log
    assert "didn't show" not in log and "nearly out" not in log and not editor.moved, log
    assert "] wall -> (27, 32): placed [" in log, log  # dropped one by one


def test_wall_runs_drag_an_arrow_hidden_behind_walls_when_the_others_show(tmp_path, edit_mode, grid, blank_editor):
    # The full trial build (2026-12-21): +x arrows, pointing down the screen, can hide behind the
    # walls in front of them, and the check blamed the tray. The other big arrows showing says
    # the hidden one is there: drag it.
    ring = [(x, y) for x in range(10, 21) for y in (10, 18)] + [(x, y) for x in (10, 20) for y in range(11, 18)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in ring])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout, hidden={"+x"})
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert all(s.status == "placed" for s in report.steps), report.to_json()
    assert "didn't show" not in log and "nearly out" not in log and not editor.moved, log
    assert editor.drops == 1 and editor.arrow_drags == 4, log


class DeadArrowEditor(ArrowEditor):
    """ArrowEditor where walls on ``dead`` tiles never show their big arrows, whatever the stock."""

    def __init__(self, *args, dead=lambda x, y: False, **kwargs):
        super().__init__(*args, **kwargs)
        self.dead = dead

    def arrows(self, big=True):
        sel = self.selected
        if big and sel is not None and sel[0] == "wall" and self.dead(sel[1], sel[2]):
            return {}
        return super().arrows(big)


def test_wall_runs_dont_blame_the_tray_for_edge_walls(tmp_path, edit_mode, grid, blank_editor):
    # The build of 2026-12-23: walls on the village's edge missed their arrows while the tray held
    # plenty, and each miss struck a wall card until no card was left for any run. A miss on the
    # edge strikes nothing: lines elsewhere still go down by arrow drags.
    edge = [(43, y) for y in range(10, 22)]
    inner = [(x, 30) for x in range(10, 22)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in edge + inner])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        editor_cls=DeadArrowEditor, dead=lambda x, y: x == 43)
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert "nearly out in the tray" not in log and "village's edge" in log, log
    assert editor.arrow_drags >= 1 and "no wall card has enough" not in log, log
    assert sum(1 for s in report.steps if s.note == "(arrow drag)") >= len(inner) - 1, log


def test_wall_runs_strike_a_card_once_per_line(tmp_path, edit_mode, grid, blank_editor):
    # A line whose walls never show their arrows (not the stock) restarts once with a fresh drop,
    # then goes one by one: its card is struck once, not once per restart.
    stuck = [(x, 15) for x in range(10, 22)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in stuck])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout,
                                        editor_cls=DeadArrowEditor, dead=lambda x, y: y == 15)
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert log.count("nearly out in the tray") == 1, log
    assert "stopped once already" in log and "no wall card has enough" not in log, log
    assert editor.arrow_drags == 0, log


def test_place_leftmost_puts_down_every_piece_of_an_unrecognised_card(tmp_path, edit_mode, grid, blank_editor):
    # Saving a layout with something left in the tray is refused; what's left after the fill
    # is usually a card no labelled picture matches. Its size is unknown, so it goes where a
    # 4x4 piece would fit, every piece of it, then stops once the card's picture changes.
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, {6: "bomb"})
    leftmost = min(range(len(tray.cards)), key=lambda i: tray.cards[i].x0)
    assert lib.classify(tray.cards[leftmost].icon(blank))[0] is None
    editor = FakeEditor(blank, grid, tray, {i: "cannon" for i in range(len(tray.cards))}, counts={leftmost: 2})
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
    got = builder.place_leftmost()
    assert got == ["unrecognised card"] * 2
    assert len(editor.placed) == 2 and editor.counts[leftmost] == 0
    a, b = editor.placed  # side by side, not on top of each other
    assert abs(a[1] - b[1]) + abs(a[2] - b[2]) >= 3


def test_place_leftmost_gives_up_when_every_drop_is_refused(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path, edit_mode, {6: "bomb"})
    leftmost = min(range(len(tray.cards)), key=lambda i: tray.cards[i].x0)

    class Refusing(FakeEditor):
        drops = 0

        def drag_path(self, points, step=0.15):
            if abs(points[-1][1] - points[0][1]) >= 20:  # a drop from the tray, not a scroll
                self.drops += 1

    editor = Refusing(blank, grid, tray, {i: "cannon" for i in range(len(tray.cards))}, counts={leftmost: 1})
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
    assert builder.place_leftmost() == []  # nothing went down, so the caller stops trying
    assert editor.drops == 8  # two spots for each size it could be, 4x4 down to 1x1


def test_wall_runs_drop_their_first_wall_again_when_it_lands_off(tmp_path, edit_mode, grid, blank_editor):
    # The build of 2026-12-23: six runs whose first wall landed a tile off were given up whole,
    # and 61 walls went down one by one. Now the wall is taken back and dropped again, and the
    # line still goes down with one arrow drag.
    class OffFirst(ArrowEditor):
        off = 1  # tray drops still to land a tile off

        def drag_path(self, points, step=0.15):
            x0, y0 = points[0]
            from_tray = any(c.x0 <= x0 <= c.x1 and c.y0 <= y0 <= c.y1 for c in self.tray.cards)
            if from_tray and self.off > 0 and abs(points[-1][1] - y0) >= 20:
                self.off -= 1
                land = self._land
                self._land = lambda px, size, offset=(0.0, 0.0): (lambda t: (t[0], t[1] + 1))(land(px, size, offset))
                try:
                    return super().drag_path(points, step)
                finally:
                    del self._land
            return super().drag_path(points, step)

    line = [(x, 10) for x in range(8, 20)]
    layout = Layout(buildings=[Building("wall", x, y) for x, y in line])
    editor, report, log = run_wall_runs(tmp_path, edit_mode, grid, blank_editor, layout, editor_cls=OffFirst)
    assert sorted(tuple(b) for b in editor.placed) == sorted(("wall", b.x, b.y) for b in layout.buildings), log
    assert editor.removed == [("wall", 8, 11)], log  # the stray first drop, taken back
    assert "was off target; trying again" in log and "landed (8, 11)" in log, log
    assert editor.arrow_drags == 1 and editor.drops == 2, log  # dropped again, then one drag for the line
    assert "walls: 12 down after 1 arrow drags; 0 left" in log, log
