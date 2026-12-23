"""Opening a layout link (the game's Share link for a layout) and taking a screenshot of the base.

Route (Clash of Clans, 1600x1200 on MuMu), tried live on 2026-12-14:
  village  --VIEW intent with the link-->  Layout Editor's copy picker ("Select home or war slot
  to copy selected layout.")  --Home Village slot 3-->  Village Edit Mode with the copied base,
  after one or more notices (buildings this account doesn't have, skins it doesn't own), each
  closed with Okay  --close the spanner menu, pinch out-->  the whole base  --spanner, Cancel,
  "Cancel editing?" Okay-->  Layout Editor  --X-->  village

The game never shows a linked base without copying it into a slot, but nothing is saved until
Save is pressed: Cancel throws the copy away and slot 3 keeps what it had (its thumbnail was
unchanged after the live test), so builds and /resume on slot 3 aren't affected. Never taps Save.
"""
from __future__ import annotations

import re
import time
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np

from .navigate import NavigationError, _close_menu, _current_state, _leave_edit_mode, clean_shot, screen_state
from .share import SLOT_CENTRES, _find, _wait_for

GAME_PACKAGE = "com.supercell.clashofclans"
LINK_HOST = "link.clashofclans.com"
LAYOUT_ID = re.compile(r"TH\d{1,2}:[A-Z]{2}:[A-Za-z0-9_-]{8,80}")
LANG = re.compile(r"[a-z]{2}(?:-[A-Za-z]{2})?")
HOME_TAB = (0.328, 0.179)  # "Home Village" tab of the copy picker
COPY_SLOT = 3  # the bot's spare slot: the copy is cancelled, so it keeps its own layout
NOTICES = 10  # at most this many "not available" notices after copying


class LayoutLinkError(NavigationError):
    pass


def layout_link(text: str) -> str | None:
    """The layout link in ``text`` (e.g. https://link.clashofclans.com/en?action=OpenLayout&id=TH16%3AWB%3A...),
    rebuilt from its checked parts so nothing else can reach the device's shell; None if it isn't one."""
    m = re.search(r"https?://\S+", text.strip())
    if m is None:
        return None
    url = urlparse(m.group(0).rstrip(">)],."))
    if url.hostname != LINK_HOST:
        return None
    query = parse_qs(url.query)
    if query.get("action", [""])[0] != "OpenLayout":
        return None
    lid = unquote(query.get("id", [""])[0])
    if not LAYOUT_ID.fullmatch(lid):
        return None
    lang = url.path.strip("/") or "en"
    lang = lang if LANG.fullmatch(lang) else "en"
    return f"https://{LINK_HOST}/{lang}?action=OpenLayout&id={quote(lid, safe='')}"


def layout_links(text: str) -> list[str]:
    """Every layout link in ``text`` (several pasted together, separated by spaces, commas or
    new lines), cleaned by ``layout_link``, each once, in order."""
    found: list[str] = []
    for word in re.findall(r"https?://[^\s,;<>]+", text):
        link = layout_link(word)
        if link and link not in found:
            found.append(link)
    return found


def town_hall(link: str) -> int | None:
    """The Town Hall level a layout link is for (its id starts with it), if it says."""
    m = re.search(r"[?&]id=TH(\d+)", unquote(link))
    return int(m.group(1)) if m else None


def _back_to_village(device, log) -> None:
    """From the copied base's edit mode, the copy picker or the Layout Editor, back to the
    village, discarding the copy."""
    for _ in range(6):
        frame = device.screenshot()
        state = screen_state(frame)
        if state == "village":
            return
        if (ok := _find(frame, "collect_all_okay.png")) is not None:  # a notice left open
            device.tap(*ok)
            time.sleep(1.2)
        elif state == "edit":
            _leave_edit_mode(device)
        elif (close := _find(frame, "layout_editor_close.png")) is not None:  # editor or picker
            device.tap(*close)
            time.sleep(2)
        else:
            device.key("BACK")
            time.sleep(1.5)
    raise LayoutLinkError("Couldn't get back to the village after the layout link.")


def capture_layout_link(device, link: str, log=print) -> np.ndarray:
    """A screenshot of the whole base behind layout ``link`` (see ``layout_link``), zoomed out
    in Village Edit Mode. The game must be on the village; it's left there, with the copy
    discarded, whatever happens."""
    from .device import pinch_out

    clean = layout_link(link)
    if clean is None:
        raise LayoutLinkError("That isn't a layout link. In the game: Layout Editor, Share, Share link.")
    state, _ = _current_state(device, log)
    if state != "village":
        raise LayoutLinkError("The game isn't on the village. Get it back to the village, then try again.")
    try:
        # One quoted shell argument: the link has & in it, which the device's shell would split on.
        device.shell(f"am start -a android.intent.action.VIEW -d '{clean}' {GAME_PACKAGE}")
        if _wait_for(device, "copy_layout_hint.png", timeout=20) is None:
            raise LayoutLinkError("The game didn't open that layout link. Is it copied whole, and still valid?")
        frame = device.screenshot()
        h, w = frame.shape[:2]
        device.tap(HOME_TAB[0] * w, HOME_TAB[1] * h)  # the picker may remember the War Base tab
        time.sleep(1)
        fx, fy = SLOT_CENTRES[COPY_SLOT]
        device.tap(fx * w, fy * h)
        end = time.time() + 20
        notices = 0
        while time.time() < end:
            time.sleep(1.2)
            frame = device.screenshot()
            if (ok := _find(frame, "collect_all_okay.png")) is not None and notices < NOTICES:
                device.tap(*ok)  # "Buildings not found ...", "A ... is not available ..."
                notices += 1
                end = max(end, time.time() + 5)
                continue
            if screen_state(frame) == "edit":
                break
        else:
            raise LayoutLinkError("The copied layout didn't open in Village Edit Mode.")
        _close_menu(device)
        try:
            pinch_out(device, rounds=2)
        except Exception:  # noqa: BLE001 - no touchscreen: keep the game's own zoom
            pass
        time.sleep(1.5)
        shot = clean_shot(device, log)  # Photo Mode: no menus or tray over the base
        log(f"took a screenshot of the linked base ({notices} notice{'s' if notices != 1 else ''})")
        return shot
    finally:
        try:
            _back_to_village(device, log)
        except NavigationError:
            log("couldn't get back to the village after the layout link")
