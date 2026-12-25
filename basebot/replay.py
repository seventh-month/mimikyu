"""Opening a replay link in the game and taking a screenshot of the base in it.

A replay link (the game's Share link next to Replay in the battle log) opens the replay
straight from the village: the link goes to the game as an Android VIEW intent, as tapping it
on a phone would. A replay opens zoomed all the way out with the whole base in view. On some
bases the decorations show at first and confuse the scan; they clear while the replay plays (not
while it's paused), so it plays for ``DECORATION_WAIT`` seconds and is then paused, keeping most
troops and spells off the base. The replay's own text (league name, "Replay ends in", the time)
lies over the base's bottom corner: the view is dragged to one side and then the other, with a
screenshot each time, and what was under the text is copied from those into the first (``uncover``).
If the view doesn't move, the first screenshot is used as it is. The base's own heroes move about in
front of its buildings: screenshots taken while the replay plays show what's behind them
(``_behind_heroes``). Return Home then goes back to the village.

Never taps Revenge, the share icon or Find a Match: only the buttons named above. The drags start
on the scenery, where there's nothing to press.
"""

from __future__ import annotations

import logging
import re
import time
from itertools import combinations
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

logger = logging.getLogger(__name__)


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


EVERY = 0.25  # seconds between the screenshots taken while a replay plays


def _watch(device, seconds: float) -> list[np.ndarray]:
    """Let the replay play for ``seconds``: the screenshots taken meanwhile, one ``EVERY`` so often
    or as often as the emulator manages."""
    shots, end, took = [], time.time() + seconds, 0.0
    for after in reversed(range(round(seconds / EVERY))):  # how many are to come after this one
        start = time.time()
        if start + took > end:  # it wouldn't be done in time
            break
        try:
            shots.append(device.screenshot())
        except Exception:  # noqa: BLE001 - these are an extra: the one of the paused replay counts
            break
        took = time.time() - start
        time.sleep(max(0.0, end - after * EVERY - time.time()))
    time.sleep(max(0.0, end - time.time()))
    return shots


def open_replay_link(device, link: str, log=print, play: float = 0) -> list[np.ndarray]:
    """From the village, open a replay link (see ``replay_link``) in the game, let it play for
    ``play`` seconds once it's in view, and pause it. Gives the screenshots taken while it played."""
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
    playing = []
    if play > 0:
        log(f"letting the replay play {play:g}s for the decorations to clear")
        playing = _watch(device, play)
    device.tap(*pause)
    if _wait_for(device, "replay_play_button.png", timeout=5) is None:
        raise ReplayError("Couldn't pause the replay.")
    log("opened the replay link and paused it")
    return playing


# Seconds the replay plays before it's paused for the screenshot. Decorations on some bases confuse
# the scan until they've cleared, which happens only while the replay plays; the scan can't tell
# which bases have them, so every replay plays this long. Waiting longer is no cure for every base:
# on one full of decorations they were all still there after 35 s, 16 s into the attack (2026-12-25).
DECORATION_WAIT = 6.0


# What the replay writes over the base ("Legend I", "Replay ends in", the time), as fractions of the
# screen (measured at 1600x1200, so they hold at other sizes of that shape): left, top, right, bottom.
# No wider than it has to be: the view has to move by half of it to each side to show all of it.
TEXT_BOX = (0.436, 0.725, 0.566, 0.836)
TROOPS_TOP = 0.825  # "Troops Available" and the troop cards: below this
# The drags that move the base out from under the text (from, to), each starting on the scenery
# beside the base's bottom corner, where there's no button. The game stops the view at the scenery's
# edge: live (2026-12-25) it went 145 px to the left and 63 up, less than the text is wide. So the
# first drag shows what's under the left of the text, and the second, the other way, the rest.
PANS = (((0.90, 0.76), (0.68, 0.59)), ((0.20, 0.74), (0.48, 0.57)))
MIDDLE = (0.375, 0.333, 0.70, 0.633)  # of the base: nothing on screen covers it before or after a drag
SAME_VIEW = 0.7  # least match of the middle of the base between two screenshots


def _px(box, frame: np.ndarray) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    return round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)


def _text(frame: np.ndarray) -> np.ndarray:
    """Where the replay's text is on a screenshot (True)."""
    at = np.zeros(frame.shape[:2], bool)
    x0, y0, x1, y1 = _px(TEXT_BOX, frame)
    at[y0:y1, x0:x1] = True
    return at


def _view_moved(frame: np.ndarray, moved: np.ndarray) -> tuple[int, int] | None:
    """How far the view moved (pixels right, down) from ``frame`` to ``moved``, by where the middle
    of the base went; None if it isn't on ``moved`` at this size."""
    if moved.shape != frame.shape:
        return None
    x0, y0, x1, y1 = _px(MIDDLE, frame)
    match = cv2.matchTemplate(moved, frame[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(match)
    return (x - x0, y - y0) if score >= SAME_VIEW else None


def uncover(frame: np.ndarray, covered: np.ndarray, moved: np.ndarray,
            shift: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """``frame`` with what it can of ``covered`` (True where the replay's text is) copied from
    ``moved``, a screenshot of the same paused replay with the view moved by ``shift``, and what's
    still covered: the parts ``moved`` doesn't show either are left as they were."""
    h, w = frame.shape[:2]
    hidden = _text(moved)
    hidden[round(TROOPS_TOP * h):] = True
    back = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
    there = cv2.warpAffine(moved, back, (w, h), flags=cv2.INTER_NEAREST)
    hidden = cv2.warpAffine(hidden.astype(np.uint8), back, (w, h), flags=cv2.INTER_NEAREST, borderValue=1)
    seen = covered & (hidden == 0)
    out = frame.copy()
    out[seen] = there[seen]
    return out, covered & ~seen


def _look_under_text(device, frame: np.ndarray, log) -> np.ndarray:
    """``frame``, a screenshot of the paused replay, with the base under the replay's text filled
    in from screenshots with the view moved aside (see ``PANS``). Whatever goes wrong here, it's
    ``frame`` with as much filled in as could be: the first screenshot is worth scanning anyway."""
    h, w = frame.shape[:2]
    covered = _text(frame)
    total, moves = covered.sum(), []
    try:
        for start, end in PANS:
            p, q = np.array(start) * (w, h), np.array(end) * (w, h)
            device.drag_path([p, p + (q - p) * 0.3, p + (q - p) * 0.7, q, q], step=0.2)
            time.sleep(0.6)
            moved = device.screenshot()
            if _find(moved, "replay_play_button.png") is None:  # something else came up
                moves.append("the paused replay went away")
                break
            shift = _view_moved(frame, moved)
            moves.append(shift or "can't be lined up")
            if shift is not None:
                frame, covered = uncover(frame, covered, moved, shift)
            if not covered.any():
                break
    except Exception as e:  # noqa: BLE001 - leaving the replay reports an emulator that's really gone
        moves.append(str(e))
    said = (f"uncovered {1 - covered.sum() / total:.0%} of the base under the replay's text "
            f"(the view moved: {', then '.join(map(str, moves))})")
    log(said)
    logger.info(said)  # the bot has no other record of how far the game lets the view go
    return frame


# The base's own heroes fly and walk about in front of its buildings, each under a purple level bar.
# All in pixels at SCREEN, measured on replays recorded and scanned live (2026-12-25).
SCREEN = (1200, 1600)
BAR = ((134, 90, 95), (150, 190, 215))  # the bar's purple, from and to (OpenCV's hue, saturation, value)
HERO = (45, 20, 100)  # how far a hero reaches from its bar, wings and all: to each side, up and down
HERO_MIDDLE = 45  # below its bar
BASE = ((800, 110), (1430, 575), (800, 1040), (170, 575))  # corners of the base in a replay's opening view
# What makes a spot count as something that's gone: as large as a small decoration (2x2 tiles gave 420
# to 1390 pixels). Decorations that move by themselves give up to 870, but on the two bases watched
# there was never more than one such spot at a time; decorations that clear leave several.
GONE = 400
ENOUGH = 8  # screenshots, the paused one included: with fewer, the odd building was lost instead of found


def _level_bars(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The level bars of the base's own heroes on a screenshot (left, top, right, bottom)."""
    purple = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), *BAR)
    purple = cv2.morphologyEx(purple, cv2.MORPH_OPEN, np.ones((3, 14), np.uint8))
    return [(x, y, x + w, y + h)
            for x, y, w, h, area in cv2.connectedComponentsWithStats(purple)[2][1:].tolist()
            if 16 <= w <= 75 and 3 <= h <= 9 and area > 0.7 * w * h]


def _near(bars) -> np.ndarray:
    """Where the heroes under these level bars may be in front of something (True)."""
    at = np.zeros(SCREEN, bool)
    side, up, down = HERO
    for x0, y0, x1, y1 in bars:
        at[max(0, y0 - up):y1 + down, max(0, x0 - side):x1 + side] = True
    return at


def _distance(bars, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """How far each of these pixels is from the nearest hero (squared): not at all under its level
    bar and the number left of that, which hide as much as the hero does."""
    far = np.full(len(xs), np.inf, np.float32)
    for x0, y0, x1, y1 in bars:
        far = np.minimum(far, (xs - (x0 + x1) / 2) ** 2 + (ys - y1 - HERO_MIDDLE) ** 2)
        far[(x0 - 30 <= xs) & (xs <= x1 + 3) & (y0 - 6 <= ys) & (ys <= y1 + 6)] = 0
    return far


def _agreed(seen: np.ndarray) -> np.ndarray:
    """The value most of the screenshots agree on for each pixel (``seen``: screenshots x pixels x
    colours): a building looks the same every time, a hero moving in front of it hardly ever does."""
    votes = np.zeros(seen.shape[:2], np.uint8)
    for i, j in combinations(range(len(seen)), 2):
        alike = cv2.absdiff(seen[i], seen[j]).max(axis=1) <= 8
        votes[i] += alike
        votes[j] += alike
    return seen[votes.argmax(axis=0), np.arange(seen.shape[1])]


def _detail(frame: np.ndarray) -> np.ndarray:
    """How much there is to see around each pixel: little on bare ground, whatever the scenery."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.blur(cv2.absdiff(grey, cv2.blur(grey, (5, 5))), (9, 9))


def _decorations_gone(before: np.ndarray, frame: np.ndarray, detail: np.ndarray, where: np.ndarray) -> bool:
    """There were things on ``before`` where ``frame`` (and its ``_detail``) has bare ground, two or
    more: decorations, not cleared yet. (Troops landing in between are the other way round.)"""
    changed = cv2.inRange(cv2.absdiff(before, frame), (0, 0, 0), (35, 35, 35)) == 0
    gone = where & changed & (_detail(before) > detail + 5)
    gone = cv2.morphologyEx(gone.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return (cv2.connectedComponentsWithStats(gone)[2][1:, 4] > GONE).sum() > 1


def _behind_heroes(frame: np.ndarray, playing: list[np.ndarray], log) -> np.ndarray:
    """``frame``, the screenshot of the paused replay, with the base filled in behind its own heroes
    from ``playing``, screenshots from just before. Around a hero each pixel becomes what most of the
    screenshots agree on, out of the half in which the heroes were farthest from it; so a hero that
    stays put is still there. Screenshots with decorations that have cleared since are left out. If
    that leaves too few, or whatever goes wrong here, it's ``frame`` as it was."""
    try:
        if frame.shape[:2] != SCREEN:
            return frame
        base = np.zeros(SCREEN, np.uint8)
        cv2.fillConvexPoly(base, np.int32(BASE), 1)
        base = (base > 0) & ~_text(frame)
        base[round(TROOPS_TOP * SCREEN[0]):] = False
        bars = [bar for bar in _level_bars(frame) if base[bar[1], bar[0]]]
        if not bars:
            return frame
        near = _near(bars) & base
        shots, detail = [(frame, bars)], _detail(frame)
        for shot in playing:
            there = _level_bars(shot)
            if not _decorations_gone(shot, frame, detail, base & ~near & ~_near(there)):
                shots.append((shot, there))
        said = f"{len(shots) - 1} of {len(playing)} screenshots of the replay playing"
        if len(shots) < ENOUGH:
            said = f"left the base's own heroes ({len(bars)}) on: only {said} can be used"
        else:
            ys, xs = np.nonzero(near)
            far = np.argsort([-_distance(there, xs, ys) for _, there in shots], axis=0)[:(len(shots) + 1) // 2]
            seen = np.take_along_axis(np.stack([shot[ys, xs] for shot, _ in shots]), far[..., None], axis=0)
            frame = frame.copy()
            frame[ys, xs] = _agreed(seen)
            said = f"filled in the base behind its own heroes ({len(bars)}) from {said}"
    except Exception as e:  # noqa: BLE001 - the screenshot is worth scanning with the heroes on it
        said = f"left the base's own heroes on: {e}"
    log(said)
    logger.info(said)
    return frame


def capture_replay_link(
    device, link: str, log=print, wait: float = DECORATION_WAIT
) -> np.ndarray:
    """A screenshot of the base in the replay ``link``, paused ``wait`` seconds into it, without
    the replay's text and the base's own heroes over it where other screenshots show what's there.
    Leaves the game on the village, whatever happens."""
    try:
        playing = open_replay_link(device, link, log, play=wait)
        time.sleep(0.5)
        frame = _look_under_text(device, device.screenshot(), log)
    finally:
        try:
            leave_replay(device, log)
        except ReplayError:
            log("couldn't get back to the village after the replay")
    return _behind_heroes(frame, playing, log)
