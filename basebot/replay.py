"""Opening a replay from the game's battle log and taking a screenshot of the base in it.

Route (Clash of Clans, 1600x1200 on MuMu):
  village  --Battle-->  Multiplayer  --paper-and-pen button on the Battle card-->  battle log
  battle log: tabs Battle / Ranked Battle, then Defense Log / Attack Log, each entry with a
  Replay button while the replay is still kept (old entries have none)
  Replay  -->  replay screen  --pause-->  a still view of the whole base  --Return Home-->  village

The Attack Log's replays show the bases this account attacked; the Defense Log's show this
account's own base. A replay opens zoomed all the way out with the whole base in view, and
pausing it at once keeps troops and spells off the base, so one screenshot is all it takes.

A replay link (the game's Share link next to Replay) opens the replay straight from the
village: the link goes to the game as an Android VIEW intent, as tapping it on a phone would.

Never taps Revenge, the share icon or Find a Match: only the buttons named above.
"""
from __future__ import annotations

import re
import time
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .navigate import NavigationError, _current_state, _find, _wait_for, back_to_village, screen_state
from .share import UI_DIR

TABS = {"battle": "battle_log_battle_tab.png", "ranked": "ranked_battle_tab.png"}
LOGS = {"attack": "attack_log_label.png", "defense": "defense_log_label.png"}
REPLAY_BUTTON = "replay_button.png"


class ReplayError(NavigationError):
    pass


def find_all(frame: np.ndarray, template: str, threshold: float = 0.85) -> list[tuple[float, float]]:
    """Centres of every place ``template`` shows on screen, top to bottom (each one once)."""
    tpl = cv2.imread(str(UI_DIR / template))
    if tpl is None:
        raise ReplayError(f"missing UI template {UI_DIR / template}")
    h, w = frame.shape[:2]
    if (w, h) != (1600, 1200):
        s = w / 1600
        tpl = cv2.resize(tpl, None, fx=s, fy=s)
    th, tw = tpl.shape[:2]
    res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
    found: list[tuple[float, float]] = []
    while True:
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < threshold:
            break
        found.append((x + tw / 2, y + th / 2))
        res[max(0, y - th):y + th, max(0, x - tw):x + tw] = -1  # this one's done
    return sorted(found, key=lambda p: p[1])


def _tap_template(device, template: str, what: str) -> None:
    pos = _find(device.screenshot(), template)
    if pos is None:
        raise ReplayError(f"Can't find {what}.")
    device.tap(*pos)


def open_battle_log(device, tab: str = "battle", which: str = "attack", log=print) -> None:
    """From the village (or with the battle log already open), show ``which`` log ("attack" or
    "defense") of ``tab`` ("battle" or "ranked")."""
    if tab not in TABS or which not in LOGS:
        raise ValueError(f"unknown battle log {tab}/{which}")
    frame = device.screenshot()
    if _find(frame, "battle_log_close.png") is None:
        if _find(frame, "battle_log_button.png") is None:  # not on Multiplayer yet: from the village
            state, frame = _current_state(device, log)
            if state != "village":
                _home(device, log)
            _tap_template(device, "battle_button.png", "the Battle button")
            if _wait_for(device, "battle_log_button.png", timeout=8) is None:
                raise ReplayError("The Battle menu didn't open.")
        _tap_template(device, "battle_log_button.png", "the battle log button")
        if _wait_for(device, "battle_log_close.png", timeout=8) is None:
            raise ReplayError("The battle log didn't open.")
    # Tapping a tab that's already selected does nothing, so just tap both.
    _tap_template(device, TABS[tab], f"the {tab} tab")
    time.sleep(1.2)
    _tap_template(device, LOGS[which], f"the {which} log")
    time.sleep(1.5)  # the list loads
    log(f"opened the {which} log ({tab})")


def replay_buttons(frame: np.ndarray) -> list[tuple[float, float]]:
    """The Replay buttons in the battle log, top to bottom."""
    return find_all(frame, REPLAY_BUTTON)


def open_replay(device, number: int = 1, log=print) -> None:
    """With the battle log open, start its ``number``th replay (1 = the newest one that still
    has a Replay button) and pause it."""
    buttons = replay_buttons(device.screenshot())
    if not buttons:
        raise ReplayError("No replays in this log: replays are only kept for a while after the battle.")
    if not 1 <= number <= len(buttons):
        raise ReplayError(f"There {'is' if len(buttons) == 1 else 'are'} only {len(buttons)} "
                          f"replay{'s' if len(buttons) != 1 else ''} on screen in this log.")
    device.tap(*buttons[number - 1])
    pause = _wait_for(device, "replay_pause_button.png", timeout=25)
    if pause is None:
        raise ReplayError("The replay didn't start.")
    device.tap(*pause)
    if _wait_for(device, "replay_play_button.png", timeout=5) is None:
        raise ReplayError("Couldn't pause the replay.")
    log(f"opened replay {number} and paused it")


def leave_replay(device, log=print) -> None:
    """Back to the village from a replay (or from the battle log / Battle menu)."""
    frame = device.screenshot()
    if (pos := _find(frame, "return_home_button.png")) is not None:
        device.tap(*pos)
    elif (pos := _find(frame, "battle_log_close.png")) is not None:
        device.tap(*pos)
        time.sleep(1)
        device.key("BACK")  # the Battle menu behind it
    elif screen_state(frame) == "unknown":  # e.g. the game's popup for a link it can't open
        device.key("BACK")
    end = time.time() + 20
    while time.time() < end:
        time.sleep(1)
        if screen_state(device.screenshot()) == "village":
            return
    raise ReplayError("Couldn't get back to the village after the replay.")


GAME_PACKAGE = "com.supercell.clashofclans"
LINK_HOST = "link.clashofclans.com"
REPLAY_ID = re.compile(r"[A-Za-z0-9-]{1,40}")
LANG = re.compile(r"[a-z]{2}(?:-[A-Za-z]{2})?")
VERSION = re.compile(r"[0-9.]{1,20}")


def replay_link(text: str) -> str | None:
    """The replay link in ``text`` (the game's "Share link", e.g.
    https://link.clashofclans.com/en?action=OpenReplay&id=2-13805682661&version=19.32.22),
    rebuilt from its checked parts so nothing else can reach the device's shell; None if it
    isn't one."""
    m = re.search(r"https?://\S+", text.strip())
    if m is None:
        return None
    url = urlparse(m.group(0).rstrip(">)]."))
    if url.hostname != LINK_HOST:
        return None
    query = parse_qs(url.query)
    if query.get("action", [""])[0] != "OpenReplay":
        return None
    rid = query.get("id", [""])[0]
    if not REPLAY_ID.fullmatch(rid):
        return None
    lang = url.path.strip("/") or "en"
    lang = lang if LANG.fullmatch(lang) else "en"
    link = f"https://{LINK_HOST}/{lang}?action=OpenReplay&id={rid}"
    version = query.get("version", [""])[0]
    if VERSION.fullmatch(version):
        link += f"&version={version}"
    return link


def _settled(device, timeout: float = 10) -> None:
    """Wait for the cloud transition into a replay to clear: until two screenshots in a row
    match the pause button almost exactly (the clouds fade over it)."""
    end = time.time() + timeout
    while time.time() < end:
        score = _score(device.screenshot(), "replay_pause_button.png")
        if score >= 0.95:
            return
        time.sleep(0.3)


def _score(frame: np.ndarray, template: str) -> float:
    tpl = cv2.imread(str(UI_DIR / template))
    h, w = frame.shape[:2]
    if (w, h) != (1600, 1200):
        tpl = cv2.resize(tpl, None, fx=w / 1600, fy=w / 1600)
    return float(cv2.minMaxLoc(cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED))[1])


def _home(device, log) -> None:
    """Back to the village from wherever the game was left (a build's Layout Editor, a replay...)."""
    try:
        back_to_village(device, log)
    except NavigationError as e:
        raise ReplayError(str(e)) from e


def open_replay_link(device, link: str, log=print) -> None:
    """From the village, open a replay link (see ``replay_link``) in the game and pause it."""
    clean = replay_link(link)
    if clean is None:
        raise ReplayError("That isn't a replay link. In the game: battle log, the share icon next to Replay, "
                          "Share link.")
    state, _ = _current_state(device, log)
    if state != "village":
        _home(device, log)
    # One quoted shell argument: the link has & in it, which the device's shell would split on.
    device.shell(f"am start -a android.intent.action.VIEW -d '{clean}' {GAME_PACKAGE}")
    pause = _wait_for(device, "replay_pause_button.png", timeout=30)
    if pause is None:
        raise ReplayError("The game didn't open that replay. Replays expire a while after the battle: is the "
                          "link recent, and copied whole?")
    _settled(device)
    device.tap(*pause)
    if _wait_for(device, "replay_play_button.png", timeout=5) is None:
        raise ReplayError("Couldn't pause the replay.")
    log("opened the replay link and paused it")


def capture_replay_link(device, link: str, log=print) -> np.ndarray:
    """``capture_replay`` for a replay link instead of a battle log entry."""
    try:
        open_replay_link(device, link, log)
        time.sleep(0.5)
        return device.screenshot()
    finally:
        try:
            leave_replay(device, log)
        except ReplayError:
            log("couldn't get back to the village after the replay")


def capture_replay(device, number: int = 1, which: str = "attack", tab: str = "battle",
                   log=print) -> np.ndarray:
    """A screenshot of the base in the battle log's ``number``th replay, taken paused right at
    its start. Leaves the game on the village, whatever happens."""
    try:
        open_battle_log(device, tab, which, log)
        open_replay(device, number, log)
        time.sleep(0.5)  # let the pause settle (hit effects fade)
        return device.screenshot()
    finally:
        try:
            leave_replay(device, log)
        except ReplayError:
            log("couldn't get back to the village after the replay")
