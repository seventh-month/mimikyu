"""Getting a layout's share link out of the game.

The game's Share panel can't put the link on the clipboard (its Copy button does nothing on
MuMu), and "Share link" hands it to Android's share sheet. So a tiny helper app,
android/sharecatcher ("base_bot" in the share sheet), receives it and logs it under the
BaseBotShare tag and writes it to LINK_FILE, where adb can read it. The file is what counts:
the game floods logcat (MESA errors from its renderer on MuMu) so fast that the main log buffer
holds well under a second, and the helper's log line is usually gone before adb asks for it.

Flow, from the Layout Editor: select the slot, Share, Share link, pick base_bot in Android's
share sheet, read the link from logcat, close the Share panel. Nothing is sent to anyone.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

HELPER_PACKAGE = "com.basebot.sharecatcher"
HELPER_APK = Path("android/sharecatcher/share-catcher.apk")
HELPER_LABEL = "base_bot"
LOG_TAG = "BaseBotShare"
LINK_FILE = f"/sdcard/Android/data/{HELPER_PACKAGE}/files/link.txt"  # the helper writes each link here
UI_DIR = Path("data/ui")

# Layout Editor positions, as fractions of the screen (measured at 1600x1200).
SLOT_CENTRES = {1: (0.186, 0.512), 2: (0.499, 0.512), 3: (0.811, 0.512)}
SHARE_BUTTON = (0.878, 0.931)
SHARE_PANEL_CLOSE = (0.666, 0.261)

LINK = re.compile(r"LINK (https://link\.clashofclans\.com/\S+)")
FILE_LINK = re.compile(r"https://link\.clashofclans\.com/\S+")
BOUNDS = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


class ShareError(RuntimeError):
    pass


class NotFinished(ShareError):
    """Save was refused: something is still in the tray (the menu's Save reads "Finish later").
    The spanner menu has been closed again, so the tray is in view."""


def _find(frame: np.ndarray, template: str, threshold: float = 0.75) -> tuple[float, float] | None:
    """Centre of a saved UI template on screen, or None. Normalised correlation copes with the
    dimming popups put over the screen."""
    tpl = cv2.imread(str(UI_DIR / template))
    if tpl is None:
        raise ShareError(f"missing UI template {UI_DIR / template}")
    h, w = frame.shape[:2]
    if (w, h) != (1600, 1200):
        s = w / 1600
        tpl = cv2.resize(tpl, None, fx=s, fy=s)
    res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    if score < threshold:
        return None
    return x + tpl.shape[1] / 2, y + tpl.shape[0] / 2


def _wait_for(device, template: str, timeout: float = 10) -> tuple[float, float] | None:
    end = time.time() + timeout
    while time.time() < end:
        if (pos := _find(device.screenshot(), template)) is not None:
            return pos
        time.sleep(0.5)
    return None


def ensure_helper(device) -> None:
    """Install the share-catcher app if it isn't on the device yet."""
    if HELPER_PACKAGE in device.shell("pm", "path", HELPER_PACKAGE):
        return
    if not HELPER_APK.exists():
        raise ShareError(f"{HELPER_APK} is missing: build it with android/sharecatcher/build.sh")
    device.install(HELPER_APK)


def _tap_in_share_sheet(device, label: str, timeout: float = 10) -> bool:
    """Find ``label`` in Android's share sheet (via the accessibility tree) and tap it."""
    end = time.time() + timeout
    while time.time() < end:
        xml = device.shell("uiautomator", "dump", "/dev/tty")
        for node in re.findall(r"<node [^>]*>", xml):
            if f'text="{label}"' in node and (m := BOUNDS.search(node)):
                x1, y1, x2, y2 = map(int, m.groups())
                device.tap((x1 + x2) / 2, (y1 + y2) / 2)
                return True
        time.sleep(0.7)
    return False


def _read_link(device) -> str | None:
    """The link the helper received since LINK_FILE was cleared: from the file it writes, else
    from its logcat line (which the game's log spam usually pushes out before it's read)."""
    if m := FILE_LINK.search(device.shell("cat", LINK_FILE)):
        return m.group(0)
    if m := LINK.search(device.shell("logcat", "-d", "-s", f"{LOG_TAG}:I")):
        return m.group(1)
    return None


def save_layout(device, log=print) -> None:
    """Save the layout open in Village Edit Mode (spanner menu -> Save). The game goes back to the
    Layout Editor afterwards. Since December 2026 the game asks first, "Save Changes - Are you
    sure you want to save your changes?" (Cancel / Okay): Okay. If that question is already up
    (an earlier try stopped at it), it just answers it."""
    frame = device.screenshot()
    if _find(frame, "save_changes_title.png") is None:
        if _find(frame, "save_button.png") is None:  # menu closed: open it
            spanner = _find(frame, "edit_spanner.png") or _wait_for(device, "edit_spanner.png", timeout=8)
            if spanner is None:
                raise ShareError("The game isn't in Village Edit Mode, so there's nothing to save.")
            device.tap(*spanner)
        save = _wait_for(device, "save_button.png", timeout=6)
        if save is None:
            if _find(device.screenshot(), "cancel_button.png") is not None:  # Save reads "Finish later"
                from .navigate import _close_menu
                try:
                    _close_menu(device)  # back to the tray, so what's left can be put down
                except ShareError:
                    pass  # putting the leftovers down then finds no tray, and says so
                raise NotFinished("The layout isn't finished yet (something is still in the tray), so it can't be "
                                  "saved and shared. Place what's left, then try again.")
            raise ShareError("The spanner menu didn't open.")
        device.tap(*save)
    end = time.time() + 15
    while time.time() < end:
        frame = device.screenshot()
        if _find(frame, "layout_editor_title.png") is not None:
            log("layout saved")
            return
        if _find(frame, "save_changes_title.png") is not None and (ok := _find(frame, "collect_all_okay.png")):
            device.tap(*ok)
            end = max(end, time.time() + 10)  # the save itself can take a moment
        time.sleep(0.5)
    raise ShareError("Pressed Save but the game didn't go back to the Layout Editor (is the layout finished?).")


def share_link(device, slot: int = 3, log=print) -> str:
    """The share link of layout ``slot``. The game must be on the Layout Editor (Home Village)."""
    frame = device.screenshot()
    h, w = frame.shape[:2]
    if _find(frame, "layout_editor_title.png") is None:
        raise ShareError("The game isn't on the Layout Editor. Open it (Home Village tab), then try again.")
    ensure_helper(device)
    if _find(frame, "share_link_button.png") is not None:  # a Share panel left open: close it first
        device.tap(SHARE_PANEL_CLOSE[0] * w, SHARE_PANEL_CLOSE[1] * h)
        time.sleep(1)
    fx, fy = SLOT_CENTRES[slot]
    device.tap(fx * w, fy * h)
    time.sleep(0.8)
    device.tap(SHARE_BUTTON[0] * w, SHARE_BUTTON[1] * h)
    button = _wait_for(device, "share_link_button.png", timeout=12)
    if button is None:
        raise ShareError("The Share panel didn't open. Is the layout finished and saved?")
    device.shell("rm", "-f", LINK_FILE)  # so an old link can't be taken for this one
    device.shell("logcat", "-c")
    device.tap(*button)
    if not _tap_in_share_sheet(device, HELPER_LABEL):
        device.key("BACK")
        raise ShareError(f"'{HELPER_LABEL}' didn't show up in Android's share sheet.")
    link = None
    end = time.time() + 10
    while link is None and time.time() < end:
        time.sleep(0.7)
        link = _read_link(device)
    time.sleep(1)
    if _find(device.screenshot(), "share_link_button.png") is not None:  # close the Share panel
        device.tap(SHARE_PANEL_CLOSE[0] * w, SHARE_PANEL_CLOSE[1] * h)
    if link is None:
        raise ShareError("The share helper didn't receive a link.")
    log(f"share link for slot {slot}: {link}")
    return link
