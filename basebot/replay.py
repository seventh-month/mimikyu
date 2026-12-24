"""Opening a replay link in the game and taking a screenshot of the base in it.

A replay link (the game's Share link next to Replay in the battle log) opens the replay
straight from the village: the link goes to the game as an Android VIEW intent, as tapping it
on a phone would. A replay opens zoomed all the way out with the whole base in view. On some
bases the decorations show at first and confuse the scan; they clear while the replay plays (not
while it's paused), so it plays for ``DECORATION_WAIT`` seconds and is then paused, keeping most
troops and spells off the base, so one screenshot is all it takes. Return Home then goes back to
the village.

Never taps Revenge, the share icon or Find a Match: only the buttons named above.
"""

from __future__ import annotations

import re
import time
from urllib.parse import parse_qs

import cv2
import numpy as np

from .navigate import (
    LINK_HOST,
    NavigationError,
    _current_state,
    _find,
    _wait_for,
    back_to_village,
    game_link,
    screen_state,
)
from .share import UI_DIR


class ReplayError(NavigationError):
    pass


def leave_replay(device, log=print) -> None:
    """Back to the village from a replay (or the game's popup for a link it can't open)."""
    frame = device.screenshot()
    if (pos := _find(frame, "return_home_button.png")) is not None:
        device.tap(*pos)
    elif (
        screen_state(frame) == "unknown"
    ):  # e.g. the game's popup for a link it can't open
        device.key("BACK")
    end = time.time() + 20
    while time.time() < end:
        time.sleep(1)
        if screen_state(device.screenshot()) == "village":
            return
    raise ReplayError("Couldn't get back to the village after the replay.")


GAME_PACKAGE = "com.supercell.clashofclans"
REPLAY_ID = re.compile(r"[A-Za-z0-9-]{1,40}")
LANG = re.compile(r"[a-z]{2}(?:-[A-Za-z]{2})?")
VERSION = re.compile(r"[0-9.]{1,20}")


def replay_link(text: str) -> str | None:
    """The replay link in ``text`` (the game's "Share link", e.g.
    https://link.clashofclans.com/en?action=OpenReplay&id=2-13805682661&version=19.32.22),
    rebuilt from its checked parts so nothing else can reach the device's shell; None if it
    isn't one. The https:// may be missing, and it may have punctuation around it."""
    url = game_link(text)
    if url is None:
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


def is_layout_link(text: str) -> bool:
    """``text`` is the game's Share link for a layout, not for a replay (easily mixed up)."""
    url = game_link(text)
    return url is not None and parse_qs(url.query).get("action", [""])[0] == "OpenLayout"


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


def open_replay_link(device, link: str, log=print, play: float = 0) -> None:
    """From the village, open a replay link (see ``replay_link``) in the game, let it play for
    ``play`` seconds once it's in view, and pause it."""
    clean = replay_link(link)
    if clean is None:
        raise ReplayError(
            "That isn't a replay link. In the game: battle log, the share icon next to Replay, "
            "Share link."
        )
    state, _ = _current_state(device, log)
    if state != "village":
        _home(device, log)
    # One quoted shell argument: the link has & in it, which the device's shell would split on.
    device.shell(f"am start -a android.intent.action.VIEW -d '{clean}' {GAME_PACKAGE}")
    pause = _wait_for(device, "replay_pause_button.png", timeout=30)
    if pause is None:
        raise ReplayError(
            "The game didn't open that replay. Replays expire a while after the battle: is the "
            "link recent, and copied whole?"
        )
    _settled(device)
    if play > 0:
        log(f"letting the replay play {play:g}s for the decorations to clear")
        time.sleep(play)
    device.tap(*pause)
    if _wait_for(device, "replay_play_button.png", timeout=5) is None:
        raise ReplayError("Couldn't pause the replay.")
    log("opened the replay link and paused it")


# Seconds the replay plays before it's paused for the screenshot. Decorations on some bases confuse
# the scan until they've cleared, which happens only while the replay plays; the scan can't tell
# which bases have them, so every replay plays this long.
DECORATION_WAIT = 6.0


def capture_replay_link(
    device, link: str, log=print, wait: float = DECORATION_WAIT
) -> np.ndarray:
    """A screenshot of the base in the replay ``link``, paused ``wait`` seconds into it.
    Leaves the game on the village, whatever happens."""
    try:
        open_replay_link(device, link, log, play=wait)
        time.sleep(0.5)
        return device.screenshot()
    finally:
        try:
            leave_replay(device, log)
        except ReplayError:
            log("couldn't get back to the village after the replay")
