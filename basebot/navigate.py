"""Getting the game from wherever it is to Village Edit Mode on the spare layout, emptied.

Route (Clash of Clans, 1600x1200 on MuMu):
  village  --hammer (Build)-->  Buildings & Heroes  --hand button-->  Layout Editor
  Layout Editor  --slot thumbnail, Edit layout-->  Village Edit Mode
  Village Edit Mode  --spanner menu: Remove All, Okay-->  empty lawn, everything in the tray

Each screen is recognised from a saved crop in data/ui/; anything unrecognised stops with an
error rather than tapping around.
"""
from __future__ import annotations

import re
import time
from urllib.parse import ParseResult, urlparse

from .share import SLOT_CENTRES, UI_DIR, ShareError, _find, _wait_for

EDIT_LAYOUT_BUTTON = (0.298, 0.931)
LINK_HOST = "link.clashofclans.com"


def game_link(text: str) -> ParseResult | None:
    """The first Clash of Clans link in ``text``, however it was pasted: without its https://, or
    with quotes, backticks, brackets or punctuation around it. None if there's none."""
    m = re.search(rf"(?<![\w./@-])(?:https?://)?({re.escape(LINK_HOST)}/\S+)", text, re.IGNORECASE)
    return urlparse("https://" + m.group(1).rstrip(">)]}.,;:!?'\"`*")) if m else None


class NavigationError(ShareError):
    pass


class GameBlocked(NavigationError):
    """A popup the bot can't get past by itself is over the game: someone has to sort it out."""


# Popups that stop everything until someone deals with them: (its picture in data/ui/, words it has
# as Android text, what it is). A picture that hasn't been captured yet is skipped: crop the popup's
# title from a 1600x1200 emulator screenshot, like the other files there, and save it by this name.
BLOCKING = (
    ("blocked_maintenance.png", re.compile(r"maintenance", re.I), "the game is down for a maintenance break"),
    ("blocked_update.png", re.compile(r"update (?:is )?(?:required|needed|available)|new version", re.I),
     "the game needs an update"),
    ("blocked_other_device.png", re.compile(r"another device|logged in (?:from|on) an", re.I),
     "the account is logged in on another device"),
)
NODE_TEXT = re.compile(r'(?:text|content-desc)="([^"]*)"')


def blocking_popup(frame=None, xml: str = "") -> str:
    """What's blocking the game (see BLOCKING), from a screenshot and/or uiautomator's dump of the
    screen; "" if nothing is."""
    said = " ".join(NODE_TEXT.findall(xml))
    for picture, words, what in BLOCKING:
        if words.search(said):
            return what
        if frame is not None and (UI_DIR / picture).exists() and _find(frame, picture) is not None:
            return what
    return ""


def blocking_pictures() -> bool:
    """Has any of BLOCKING's pictures been captured? (Without one a screenshot can't tell.)"""
    return any((UI_DIR / picture).exists() for picture, _, _ in BLOCKING)


# The button itself, not a message that happens to say "reload" ("Please reload the game...").
RELOAD_TEXT = re.compile(r'text="\s*(reload(?: game)?)\s*"', re.I)
BOUNDS = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
KNOWN = ("edit", "editor", "build_menu", "village")
RELOAD_BUTTON = (0.356, 0.564)  # "RELOAD GAME" on the disconnect dialog (1600x1200: 570, 677)


def reload_if_disconnected(device, wait: float = 120, log=print) -> bool:
    """If the game shows its "Anyone there? / disconnected" dialog (a native Android dialog), tap
    RELOAD GAME and wait for the village to come back. True if it reloaded. GameBlocked, with
    nothing pressed, if it's another popup: one that says the account is in use on another device
    may have a reload button too, and pressing it would throw that player out."""
    xml = device.shell("uiautomator", "dump", "/dev/tty")
    if what := blocking_popup(device.screenshot() if blocking_pictures() else None, xml):
        raise GameBlocked(f"The emulator can't be used: {what}.")
    target = None
    for node in re.findall(r"<node [^>]*>", xml):
        if RELOAD_TEXT.search(node) and (m := BOUNDS.search(node)):
            x1, y1, x2, y2 = map(int, m.groups())
            target = ((x1 + x2) / 2, (y1 + y2) / 2)
            break
    if target is None:  # backup: the dialog's title, with RELOAD GAME at a known spot below it
        frame = device.screenshot()
        if _find(frame, "anyone_there_title.png") is not None:
            h, w = frame.shape[:2]
            target = (RELOAD_BUTTON[0] * w, RELOAD_BUTTON[1] * h)
    if target is None:
        return False
    log("the game disconnected; pressing Reload game")
    device.tap(*target)
    end = time.time() + wait
    while time.time() < end:
        time.sleep(3)
        if screen_state(device.screenshot()) in KNOWN:
            time.sleep(2)  # let the village finish appearing
            return True
    raise NavigationError("Pressed Reload game but the game didn't come back.")


def screen_state(frame) -> str:
    """'collect_all' / 'cancel_editing' (dialogs), 'edit', 'editor', 'build_menu', 'village' or
    'unknown'. Dialogs first: they dim the screen they're on."""
    for template, state in (("collect_all_title.png", "collect_all"),
                            ("cancel_editing_title.png", "cancel_editing"),
                            ("edit_mode_title.png", "edit"),
                            ("layout_editor_title.png", "editor"),
                            ("layout_editor_button.png", "build_menu"),
                            ("home_build_button.png", "village")):
        if _find(frame, template) is not None:
            return state
    return "unknown"


def _menu_open(frame) -> bool:
    # Not the Save button: on an unfinished layout it reads "Finish later".
    return _find(frame, "cancel_button.png") is not None or _find(frame, "spanner_tab_open.png") is not None


def _open_menu(device) -> None:
    frame = device.screenshot()
    if _menu_open(frame):
        return
    spanner = _find(frame, "edit_spanner.png")
    if spanner is None:
        raise NavigationError("Can't find the spanner in Village Edit Mode.")
    device.tap(*spanner)
    if _wait_for(device, "cancel_button.png", timeout=6) is None:
        raise NavigationError("The spanner menu didn't open.")


def _close_menu(device) -> None:
    frame = device.screenshot()
    if not _menu_open(frame):
        return
    tab = _find(frame, "spanner_tab_open.png")
    if tab is None:
        raise NavigationError("Can't find the tab that closes the spanner menu.")
    device.tap(*tab)
    time.sleep(1)


def photo_mode_shot(device, log=print):
    """A screenshot of Village Edit Mode taken in the game's Photo Mode (spanner menu -> Photo
    Mode): the same camera with no menus, tray, labels or tips over the base. Back leaves Photo
    Mode with the spanner menu open, and that's closed again, so the game ends where it was. If
    Photo Mode can't be opened, a plain screenshot (menu closed) is the fallback."""
    _open_menu(device)
    button = _wait_for(device, "photo_mode_button.png", timeout=3)
    if button is None:
        log("couldn't find Photo Mode in the spanner menu; plain screenshot instead")
        _close_menu(device)
        return device.screenshot()
    device.tap(*button)
    end = time.time() + 5
    while time.time() < end:  # the menu and title fade out
        time.sleep(0.4)
        frame = device.screenshot()
        if _find(frame, "edit_mode_title.png") is None and _find(frame, "photo_mode_button.png") is None:
            break
    time.sleep(0.6)  # let the fade finish
    shot = device.screenshot()
    device.key("BACK")
    end = time.time() + 5
    while time.time() < end:
        time.sleep(0.4)
        if screen_state(device.screenshot()) == "edit":
            break
    _close_menu(device)
    return shot


def clean_shot(device, log=print):
    """``photo_mode_shot``, or a plain screenshot if the game won't go into Photo Mode (not in
    Village Edit Mode, a popup in the way). Every screenshot of a base that people see is taken
    through this."""
    try:
        return photo_mode_shot(device, log)
    except ShareError as e:
        log(f"Photo Mode didn't work ({e}); plain screenshot instead")
        return device.screenshot()


def _leave_edit_mode(device) -> None:
    """Cancel out of Village Edit Mode, discarding unsaved changes (the slot isn't known)."""
    _open_menu(device)
    cancel = _find(device.screenshot(), "cancel_button.png")
    if cancel is None:
        raise NavigationError("Can't find Cancel in the spanner menu.")
    device.tap(*cancel)
    okay = _wait_for(device, "collect_all_okay.png", timeout=5)  # "Cancel editing?" -> Okay
    if okay is not None:
        device.tap(*okay)
    if _wait_for(device, "layout_editor_title.png", timeout=10) is None:
        raise NavigationError("Cancelled Village Edit Mode but the Layout Editor didn't come back.")


def remove_all(device, log=print) -> None:
    """Village Edit Mode: everything back into the tray (spanner, Remove All, Okay)."""
    _open_menu(device)
    button = _find(device.screenshot(), "remove_all_button.png")
    if button is None:
        raise NavigationError("Can't find Remove All in the spanner menu.")
    device.tap(*button)
    okay = _wait_for(device, "collect_all_okay.png", timeout=5)
    if okay is not None:  # no dialog when the layout is already empty
        device.tap(*okay)
        time.sleep(2)
    _close_menu(device)
    log("removed everything from the layout")


def _current_state(device, log) -> tuple[str, object]:
    """The screen the game is on, after pressing Reload game if it disconnected and giving a
    loading screen a moment to finish."""
    reload_if_disconnected(device, log=log)
    frame = device.screenshot()
    state = screen_state(frame)
    for _ in range(10):
        if state != "unknown":
            break
        time.sleep(2)
        frame = device.screenshot()
        state = screen_state(frame)
    return state, frame


def _step_towards_editor(device, state: str, frame) -> None:
    """One step from the village / Build menu / a stray dialog towards the Layout Editor."""
    if state in ("collect_all", "cancel_editing"):  # a dialog left open: back out of it
        device.key("BACK")
        time.sleep(1)
    elif state == "village":
        device.tap(*_find(frame, "home_build_button.png"))
        if _wait_for(device, "layout_editor_button.png", timeout=6) is None:
            raise NavigationError("The Build menu didn't open.")
    elif state == "build_menu":
        device.tap(*_find(frame, "layout_editor_button.png"))
        if _wait_for(device, "layout_editor_title.png", timeout=10) is None:
            raise NavigationError("The Layout Editor didn't open.")
    else:
        raise NavigationError("The game is on a screen I don't recognise (a popup, or it needs "
                              "reloading). Get it back to the village, then try again.")


def back_to_village(device, log=print, tries: int = 10) -> None:
    """Whatever screen the game was left on, back to the home village: reloads it if it
    disconnected, closes notices, the share panel, the Battle menu and battle log, leaves a
    replay, cancels Village Edit Mode (unsaved changes go; a save only ever happens straight
    after a build) and closes the Layout Editor. Anything else gets the Back key."""
    reload_if_disconnected(device, log=log)
    for _ in range(tries):
        frame = device.screenshot()
        state = screen_state(frame)
        if state == "village":
            return
        if state == "edit":
            _leave_edit_mode(device)
        elif (pos := _find(frame, "collect_all_okay.png")) is not None:  # a notice or dialog
            device.tap(*pos)
            time.sleep(1.2)
        elif _find(frame, "share_link_button.png") is not None:
            _close_share_panel(device, frame)
        elif (pos := _find(frame, "return_home_button.png")) is not None:  # a replay
            device.tap(*pos)
            time.sleep(3)
        elif (pos := _find(frame, "battle_log_close.png")) is not None:
            device.tap(*pos)
            time.sleep(1)
        elif (pos := _find(frame, "layout_editor_close.png")) is not None:  # editor or copy picker
            device.tap(*pos)
            time.sleep(2)
        elif state == "unknown":  # still loading: give it a moment before pressing anything
            time.sleep(2)
            if screen_state(device.screenshot()) == "unknown":
                device.key("BACK")
                time.sleep(1.5)
        else:  # the Build menu, a stray dialog
            device.key("BACK")
            time.sleep(1.5)
    if screen_state(device.screenshot()) != "village":
        raise NavigationError("Couldn't get the game back to the village. Check the emulator: it may be on "
                              "a popup or the Builder Base.")
    log("back on the village")


def _close_share_panel(device, frame) -> None:
    if _find(frame, "share_link_button.png") is not None:
        from .share import SHARE_PANEL_CLOSE
        h, w = frame.shape[:2]
        device.tap(SHARE_PANEL_CLOSE[0] * w, SHARE_PANEL_CLOSE[1] * h)
        time.sleep(1)


def open_layout_editor(device, log=print) -> None:
    """From the village or the Build menu (reloading the game if it disconnected), open the
    Layout Editor. Village Edit Mode is left alone: closing it would throw away unsaved changes."""
    for _ in range(8):
        state, frame = _current_state(device, log)
        if state == "editor":
            _close_share_panel(device, frame)
            return
        if state == "edit":
            raise NavigationError("Village Edit Mode is open, maybe with unsaved changes, so I won't close it. "
                                  "After a build use **Save & share**; otherwise save or cancel it in the game, "
                                  "then try again.")
        _step_towards_editor(device, state, frame)
    raise NavigationError("Couldn't get to the Layout Editor.")


def open_spare_layout(device, slot: int = 3, clear: bool = True, leave_other: bool = True, log=print) -> None:
    """From the village, the Build menu, the Layout Editor or edit mode (of any slot), open
    Village Edit Mode on ``slot`` and, with ``clear``, empty it. Presses Reload game if the game
    disconnected. Without ``leave_other``, an edit mode that's already open is kept (resuming a
    build). Leaves the spanner menu closed."""
    entered = False
    for _ in range(10):
        state, frame = _current_state(device, log)
        h, w = frame.shape[:2]
        if state == "edit" and (entered or not leave_other):  # ours, or resuming: keep the draft
            break
        if state == "edit":  # some slot's edit mode: which one is unknown, so leave and come back
            log("leaving the layout that was open in edit mode")
            _leave_edit_mode(device)
        elif state == "editor":
            _close_share_panel(device, frame)
            fx, fy = SLOT_CENTRES[slot]
            device.tap(fx * w, fy * h)
            time.sleep(0.8)
            device.tap(EDIT_LAYOUT_BUTTON[0] * w, EDIT_LAYOUT_BUTTON[1] * h)
            if _wait_for(device, "edit_mode_title.png", timeout=15) is None:
                raise NavigationError(f"Layout slot {slot} didn't open in Village Edit Mode.")
            entered = True
            log(f"opened layout slot {slot} in Village Edit Mode")
        else:
            _step_towards_editor(device, state, frame)
    else:
        raise NavigationError("Couldn't get to Village Edit Mode.")
    if clear:
        remove_all(device, log)
    else:
        _close_menu(device)
    time.sleep(1)
