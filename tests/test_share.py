import cv2
import numpy as np

from basebot import share


class FakeDevice:
    """Layout Editor -> Share panel -> Android share sheet -> helper logs the link."""

    def __init__(self):
        self.taps, self.state = [], "editor"
        editor = np.full((1200, 1600, 3), 40, np.uint8)
        title = cv2.imread(str(share.UI_DIR / "layout_editor_title.png"))
        editor[40:40 + title.shape[0], 560:560 + title.shape[1]] = title
        panel = editor.copy()
        button = cv2.imread(str(share.UI_DIR / "share_link_button.png"))
        panel[668:668 + button.shape[0], 505:505 + button.shape[1]] = button
        self.frames = {"editor": editor, "panel": panel, "sheet": panel}

    def screenshot(self):
        return self.frames[self.state]

    def tap(self, x, y):
        self.taps.append((round(x), round(y)))
        if self.state == "editor" and (x, y) == (share.SHARE_BUTTON[0] * 1600, share.SHARE_BUTTON[1] * 1200):
            self.state = "panel"
        elif self.state == "panel" and abs(x - 647) < 10 and abs(y - 696) < 10:
            self.state = "sheet"
        elif self.state == "sheet" and (x, y) == (612.5, 1147.5):
            self.state = "shared"
            self.frames["shared"] = self.frames["panel"]
        elif self.state == "shared" and abs(y - share.SHARE_PANEL_CLOSE[1] * 1200) < 2:
            self.state = "editor"

    def key(self, name):
        pass

    def shell(self, *args):
        if args[:2] == ("pm", "path"):
            return "package:/data/app/com.basebot.sharecatcher-1/base.apk"
        if args[0] == "uiautomator":
            return ('<node index="1" text="Quick Share" bounds="[300,1135][480,1160]" />'
                    '<node index="2" text="base_bot" bounds="[525,1135][700,1160]" />') if self.state == "sheet" else ""
        if args[:2] == ("logcat", "-d"):
            return ("I BaseBotShare: LINK https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AAAAA"
                    if self.state in ("shared", "editor") else "")
        return ""


def test_share_link_walks_the_share_flow_and_closes_the_panel():
    d = FakeDevice()
    link = share.share_link(d, slot=3, log=lambda m: None)
    assert link == "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AAAAA"
    assert d.taps[0] == (1298, 614)  # slot 3 selected first
    assert d.state == "editor"  # Share panel closed afterwards


def test_share_link_refuses_off_the_layout_editor():
    d = FakeDevice()
    d.frames["editor"] = np.zeros((1200, 1600, 3), np.uint8)
    try:
        share.share_link(d, log=lambda m: None)
    except share.ShareError as e:
        assert "Layout Editor" in str(e)
    else:
        raise AssertionError("should refuse")
    assert d.taps == []


def test_save_layout_uses_the_spanner_menu():
    edit = np.full((1200, 1600, 3), 60, np.uint8)
    spanner = cv2.imread(str(share.UI_DIR / "edit_spanner.png"))
    edit[548:548 + spanner.shape[0], 1482:1482 + spanner.shape[1]] = spanner
    menu = edit.copy()
    save = cv2.imread(str(share.UI_DIR / "save_button.png"))
    menu[588:588 + save.shape[0], 1300:1300 + save.shape[1]] = save
    editor = FakeDevice().frames["editor"]

    class D:
        frames, state, taps = {"edit": edit, "menu": menu, "editor": editor}, "edit", []

        def screenshot(self):
            return self.frames[self.state]

        def tap(self, x, y):
            self.taps.append((round(x), round(y)))
            self.state = {"edit": "menu", "menu": "editor"}[self.state]

    d = D()
    share.save_layout(d, log=lambda m: None)
    assert d.taps == [(1528, 603), (1430, 610)] and d.state == "editor"


def test_share_link_reads_the_helpers_file_when_logcat_lost_the_line():
    """The game's log spam evicts the helper's logcat line within a second (seen on account_one):
    the link comes from the file the helper writes, and a stale file from an earlier share is
    removed first so it can't be returned instead."""
    fresh = "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3ABBBB"

    class SpammyLog(FakeDevice):
        file = "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AOLD"

        def tap(self, x, y):
            super().tap(x, y)
            if self.state == "shared" and self.file is None:
                self.file = fresh  # the helper got the share

        def shell(self, *args):
            if args == ("rm", "-f", share.LINK_FILE):
                self.file = None
                return ""
            if args == ("cat", share.LINK_FILE):
                return self.file or f"cat: {share.LINK_FILE}: No such file or directory"
            if args[:2] == ("logcat", "-d"):
                return "E MESA    : Failed to find VkFence:0x765e5915aa50\n" * 3
            return super().shell(*args)

    d = SpammyLog()
    assert share.share_link(d, slot=3, log=lambda m: None) == fresh
    assert d.state == "editor"
