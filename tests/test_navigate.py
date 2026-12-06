import cv2
import numpy as np

from basebot import navigate
from basebot.share import UI_DIR


def _screen(*parts):
    """A fake 1600x1200 screen with saved UI crops pasted at (x, y)."""
    img = np.full((1200, 1600, 3), 50, np.uint8)
    for name, x, y in parts:
        t = cv2.imread(str(UI_DIR / name))
        img[y:y + t.shape[0], x:x + t.shape[1]] = t
    return img


class FakeGame:
    """village -> (hammer) build menu -> (hand) Layout Editor -> (slot, Edit layout) edit mode with
    the menu open -> (Remove All) dialog -> (Okay) emptied -> (tab) menu closed."""

    def __init__(self):
        self.screens = {
            "village": _screen(("home_build_button.png", 1400, 1010)),
            "build_menu": _screen(("layout_editor_button.png", 795, 950)),
            "editor": _screen(("layout_editor_title.png", 560, 40)),
            "edit_menu": _screen(("edit_mode_title.png", 10, 12), ("remove_all_button.png", 1300, 125),
                                 ("cancel_button.png", 1300, 680), ("spanner_tab_open.png", 1180, 290)),
            "dialog": _screen(("collect_all_title.png", 650, 370), ("collect_all_okay.png", 860, 700)),
            "edit": _screen(("edit_mode_title.png", 10, 12), ("edit_spanner.png", 1482, 548)),
        }
        self.state, self.log = "village", []
        self.after_editor_taps = 0
        self.disconnected = False

    def screenshot(self):
        return self.screens[self.state]

    def key(self, name):
        pass

    def shell(self, *args):
        if args[0] == "uiautomator" and self.disconnected:
            return '<node text="RELOAD GAME" bounds="[500,660][700,700]" />'
        return ""

    def tap(self, x, y):
        self.log.append((self.state, round(x), round(y)))
        if self.disconnected:
            assert (round(x), round(y)) == (600, 680)  # RELOAD GAME
            self.disconnected, self.state = False, "village"
            return
        if self.state == "editor":
            self.after_editor_taps += 1
            if self.after_editor_taps == 2:  # slot, then Edit layout
                self.state = "edit_menu"
            return
        self.state = {"village": "build_menu", "build_menu": "editor", "edit_menu": "dialog",
                      "dialog": "edit_menu_empty", "edit_menu_empty": "edit"}[self.state]
        if self.state == "edit_menu_empty":
            self.screens["edit_menu_empty"] = _screen(("edit_mode_title.png", 10, 12), ("cancel_button.png", 1300, 680),
                                                      ("spanner_tab_open.png", 1180, 290))


def test_open_spare_layout_from_the_village(monkeypatch):
    monkeypatch.setattr(navigate.time, "sleep", lambda s: None)
    g = FakeGame()
    navigate.open_spare_layout(g, slot=3, clear=True, log=lambda m: None)
    assert g.state == "edit"
    taps = [s for s, *_ in g.log]
    assert taps == ["village", "build_menu", "editor", "editor", "edit_menu", "dialog", "edit_menu_empty"]
    assert g.log[2][1:] == (1298, 614)  # slot 3


def test_reloads_when_disconnected_then_carries_on(monkeypatch):
    monkeypatch.setattr(navigate.time, "sleep", lambda s: None)
    g = FakeGame()
    g.state, g.disconnected = "edit", True  # "Anyone there?" over another layout's edit mode
    navigate.open_spare_layout(g, slot=3, clear=True, log=lambda m: None)
    assert g.log[0][1:] == (600, 680) and g.state == "edit"
    assert [s for s, *_ in g.log][1:3] == ["village", "build_menu"]


def test_unknown_screen_stops_without_tapping(monkeypatch):
    monkeypatch.setattr(navigate.time, "sleep", lambda s: None)
    g = FakeGame()
    g.screens["village"] = np.zeros((1200, 1600, 3), np.uint8)
    try:
        navigate.open_spare_layout(g, log=lambda m: None)
    except navigate.NavigationError:
        pass
    else:
        raise AssertionError("should stop")
    assert g.log == []


def test_open_layout_editor_from_the_village(monkeypatch):
    monkeypatch.setattr(navigate.time, "sleep", lambda s: None)
    g = FakeGame()
    navigate.open_layout_editor(g, log=lambda m: None)
    assert g.state == "editor" and [s for s, *_ in g.log] == ["village", "build_menu"]


def test_open_layout_editor_leaves_edit_mode_alone(monkeypatch):
    monkeypatch.setattr(navigate.time, "sleep", lambda s: None)
    g = FakeGame()
    g.state = "edit"
    try:
        navigate.open_layout_editor(g, log=lambda m: None)
    except navigate.NavigationError as e:
        assert "Save & share" in str(e)
    else:
        raise AssertionError("should refuse")
    assert g.log == []  # unsaved changes untouched
