"""Run the auto-builder on request (from the Discord bot): checks, one build at a time,
a folder per run, and a short summary of what's left to do by hand.

The emulator must be attached to the machine the bot runs on (see basebot/device.py), sitting
in Village Edit Mode on a spare, cleared layout. The builder never presses Save.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .autobuild import (AutoBuilder, BuildCancelled, BuildReport, StepResult, auto_label, camera_transform, draw_plan,
                        frame_view, read_build_log, without_a_card)
from .catalogue import CATALOGUE, get_type
from .checks import tally, unplanned, visible
from .device import BLOCKED, ONLINE, Device, DeviceError, probe as probe_device
from .disk import free_gb
from .grid import GridNotFound, VillageGrid, _fit_diamond, checker_grid
from .layout import Layout
from .navigate import GameBlocked, blocking_pictures, blocking_popup, clean_shot
from .recheck import Recheck, recheck
from .slotcheck import filled_tiles, grass_tiles, still_there
from .tray import IconLibrary, TrayNotFound, find_tray, tray_dimmed

logger = logging.getLogger(__name__)

PROGRESS = re.compile(r"^\[(\d+)/(\d+)\]")
RUN_STEP = re.compile(r"^\[run \d+/\d+\] wall -> \(\d+, \d+\): (placed|corrected|misplaced)")  # walls laid in runs
# The latest empty-lawn screenshot and its grid: the reference for getting the camera back to
# the same view and finding the grid when the lawn is covered.
REF_FRAME = Path("data/autobuild_grid.png")
REF_GRID = Path("data/autobuild_grid.json")
# A failed share takes the account's emulator out of use until a bot admin clears it (/fixed):
# one <account>.json per flagged account, log.jsonl with every failure (and every clear), and a
# screenshot of the emulator at the moment it failed.
ISSUES_DIR = Path("data/emulator_issues")


class BuildNotReady(Exception):
    """The emulator isn't in a state the builder can start from; the message says what to do."""


class LayoutNotFinished(BuildNotReady):
    """The game won't save the layout: something is still in the tray and there's no room to put
    it down. A problem with the layout, not the account: it isn't taken out of use."""


class SlotUnsure(BuildNotReady):
    """The game was closed since the build, and whether its pieces are still there can't be told
    (yet). Nothing was changed, and the account stays in use."""


class SlotGone(SlotUnsure):
    """The bot looked, and the build's pieces aren't there any more."""


# The last picture of a build that stopped, kept in its run folder (a finished one has final.png).
STOPPED_PICTURE = "stopped.png"
# What slot 3 holds on each account, kept in <out_root>/slot3.json so it survives a restart:
# {"run": the run folder whose pieces are there (None: cleared or disturbed), "saved": saved in
# the game since, "why": what last disturbed it, "check": the game was closed since, so the pieces
# may or may not still be there: look before using them (check_slot)}. A /resume or Save & share only acts on the
# build slot 3 still holds.
SLOT_FILE = "slot3.json"
# Said when slot 3 no longer holds a build (another build cleared it, a replay or layout link
# cancelled its unsaved pieces, or the game closed and didn't keep them). No setup words: members see it as it is.
SLOT_GONE = ("The pieces from that build aren't in the game any more (the game closed, or the bot has been used "
             "for something else since), so it can't carry on from there. Start a new build instead.")
# The game closed since, and the bot couldn't tell whether the pieces are still there.
SLOT_UNSURE = ("The game closed since that build, and I couldn't tell whether its pieces are still there, so I left "
               "everything as it is. Try again in a little while, or start a new build instead.")


@dataclass
class Progress:
    done: int = 0
    total: int = 0
    placed: int = 0
    problems: int = 0
    last: str = ""
    finished: bool = False
    stage: str = "buildings"  # buildings | walls | fill (traps and leftovers into free space)
    filled: int = 0  # pieces put down in free space so far
    ahead: int = 0  # walls laid in runs, before the one-by-one steps (counted ahead of their [i/n])
    started: float = field(default_factory=time.time)
    # The builder's latest screenshot (BGR array, or None between a tap and the next one), for
    # a live picture on the progress card.
    snapshot: Callable[[], object] | None = field(default=None, repr=False, compare=False)

    def picture(self, width: int = 800) -> bytes | None:
        """The latest screenshot as a small JPEG, or None."""
        frame = self.snapshot() if self.snapshot else None
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else None

    def track(self, line: str) -> None:
        """Count one line of the builder's log."""
        m = PROGRESS.match(line)
        if line.startswith("--- filling"):
            self.stage = "fill"
        elif line.startswith("[fill "):
            self.filled += 1
        if r := RUN_STEP.match(line):
            self.stage = "walls"
            self.ahead += 1
            self.done = self.ahead
            if r.group(1) == "placed":
                self.placed += 1
            else:
                self.problems += 1
        elif m:
            self.stage = "walls" if " wall -> " in line else "buildings"
            self.done, self.total = self.ahead + int(m.group(1)), self.ahead + int(m.group(2))
            if ": placed" in line:  # "placed", or "placed (not checked)" for a skipped wall check
                self.placed += 1
            else:
                self.problems += 1
        elif line.startswith("[recheck]"):  # a wall counted as placed didn't go down
            self.placed = max(0, self.placed - 1)
            if "went with" in line:  # laid in a run, then gone: it goes down again one by one, counted then
                self.ahead = max(0, self.ahead - 1)
                self.done = max(0, self.done - 1)
            else:
                self.problems += 1
        self.last = line

    def line(self) -> str:
        if not self.total:
            return "starting…"
        if self.stage == "fill":
            return f"all {self.total} pieces done, now traps and leftovers · {self.placed} on target · {self.problems} to check"
        pct = 100 * self.done // self.total
        return f"{self.done}/{self.total} ({pct}%) · {self.placed} on target · {self.problems} to check"


@dataclass
class Resume:
    """A build that stopped part way (or finished with pieces left over), ready to carry on."""
    run_dir: Path
    layout: Layout
    done: list[tuple[str, int, int, tuple[int, int]]]
    log_text: str
    finished: bool = False  # it ran to the end, but left pieces another go may build
    gone: str = ""  # why it can't be carried on any more (slot 3 was cleared or disturbed since)


@dataclass
class BuildOutcome:
    report: BuildReport
    summary: str
    out_dir: Path
    final_png: bytes
    overlay_png: bytes
    minutes: float
    left_by_hand: list[str] = field(default_factory=list)
    filled: list = field(default_factory=list)  # StepResults of the fill pass
    unrecognised: int = 0  # different tray cards the fill couldn't name (left in the tray)
    layout: Layout | None = None  # what was built, to tell what it lacked (checks.unplanned)
    grid: VillageGrid | None = None  # the village on final_png, for the pictures of it (shots.py)
    rechecked: Recheck | None = None  # what scanning the finished base again changed in report (None: not done)


class BuildService:
    def __init__(self, icons_dir: str | Path = "data/tray_icons", out_root: str | Path = "out/builds",
                 ref_frame: str | Path = REF_FRAME, ref_grid: str | Path = REF_GRID,
                 serial: str | None = None, adb: str | None = None, device_factory=None, fill: bool = True,
                 navigate: bool = False, name: str = "", wall_check_every: int = 4, probe=None,
                 issues_dir: str | Path | None = None, min_free_gb: float = 0):
        self.name = name  # the game account (emulator instance) this service builds on
        self.min_free_gb = min_free_gb  # no build starts with less free disk space than this
        self.serial = serial  # its emulator's adb serial (None: the only one attached)
        # Where a failed share's flag and log go (None: kept in memory only, as in tests).
        self.issues_dir = Path(issues_dir) if issues_dir is not None else None
        # Set by a failed share: the emulator isn't used again until clear_issue (a bot admin's /fixed).
        self.issue: dict | None = self._load_issue()
        # Check one wall in this many where it landed (1: every wall); see AutoBuilder.
        self.wall_check_every = wall_check_every
        self.icons_dir = Path(icons_dir)
        # Before a new build, get the game into Village Edit Mode on the spare slot and empty it
        # (from the village, the Layout Editor or another slot's edit mode). Off: the user does it.
        self.navigate = navigate
        self.fill = fill  # after a build, put what's left in the tray down in free space
        # Shared straight after (auto-share): skip the fill's last look for used-up cards, since
        # saving puts down anything still in the tray anyway. Saves a sweep of the tray.
        self.quick_fill = False
        # What the scan model sees on a picture (pipeline.Scanner.boxes): a finished base is scanned
        # again with it, and each piece checked against the blueprint (recheck.py). None: not done.
        self.see: Callable[[np.ndarray], list] | None = None
        self.last_run_dir: Path | None = None  # the newest build's run folder (kept for training once saved)
        self.training_root = Path("data/training_builds")
        self.out_root = Path(out_root)
        self.ref_frame, self.ref_grid = Path(ref_frame), Path(ref_grid)
        self.device_factory = device_factory or (lambda: Device(serial, adb))
        # (state, reason): is the emulator up with the game open? See device.probe. For /accounts.
        self.probe = probe or self._probe
        # What's stopping the game (navigate.BLOCKING), from when a popup is seen until the watchdog
        # finds it gone; "" if nothing is. No build is handed to the account meanwhile.
        self.blocked = ""
        self._adb = adb
        self._lock = threading.Lock()
        # Held from the moment a Discord request is accepted until it's completely done, so the
        # setup before a build (navigating, Remove All, lining up the view) counts as busy too.
        self._reserved = threading.Lock()
        self.current: Progress | None = None
        self.live_run: Path | None = None  # the run folder of the build running now (not "stopped")
        self._cancel = threading.Event()  # set by cancel(); the running build stops before its next piece
        self._sign = time.monotonic()  # when the running build last showed it's getting somewhere

    @property
    def busy(self) -> bool:
        return self._lock.locked() or self._reserved.locked()

    def reserve(self) -> bool:
        """Claim the emulator for one request (False if something else has it, or it's flagged
        with an issue). Pair with ``release`` when that request has finished, however it finished."""
        if self.issue is not None:
            return False
        if not self._reserved.acquire(blocking=False):
            return False
        self._cancel.clear()
        return True

    def cancel(self) -> bool:
        """Stop the build being set up or running, before its next piece (the piece being
        dragged finishes). False if nothing is running."""
        if not self.busy:
            return False
        self._cancel.set()
        return True

    @property
    def quiet_for(self) -> float:
        """Seconds since the running build last logged anything (or got back into the game)."""
        return time.monotonic() - self._sign

    @property
    def cancelling(self) -> bool:
        return self._cancel.is_set()

    def release(self) -> None:
        if self._reserved.locked():
            self._reserved.release()

    # ---- popups that block the game ---------------------------------------
    def _probe(self) -> tuple[str, str]:
        """device.probe, and whether a popup is blocking the game."""
        state, why = probe_device(self.serial, self._adb)
        if state != ONLINE:
            return state, why
        what = self.blocked
        if not what and blocking_pictures():
            device = self.device_factory()
            try:
                what = blocking_popup(device.screenshot())
            finally:
                device.close()
        return (BLOCKED, what) if what else (state, why)

    def _note_popup(self, e: BaseException | None) -> None:
        """Remember it if ``e`` (or what caused it) was a popup blocking the game."""
        while e is not None:
            if isinstance(e, GameBlocked):
                self.blocked = str(e).partition(": ")[2].rstrip(".") or str(e)
                return
            e = e.__cause__

    # ---- sharing ----------------------------------------------------------
    SHARE_SLOT = 3  # the spare layout slot the user builds into; never share or save any other

    # Saving an unfinished layout: put the leftmost card in the tray down, try again, this often.
    LEFTOVER_ROUNDS = 6

    def share(self, save: bool = False, context: dict | None = None) -> str:
        """The share link of the spare layout slot. With ``navigate`` the bot gets to the Layout
        Editor itself (from the village, reloading if disconnected); with ``save`` the game must
        be in Village Edit Mode on that slot (as a build leaves it), and it saves first. If the
        game won't save because something is still in the tray, the leftmost card there goes
        down in free space and it tries again (``last_leftovers``: the names of what went down).

        If it fails for any reason, the account is flagged (``issue``, see flag_issue) so its
        emulator isn't used again until a bot admin clears it; ``context`` (where the share was
        asked for: channel, member, ...) goes into that record and the log."""
        from .share import NotFinished, ShareError, save_layout, share_link

        def unfinished(e: NotFinished) -> LayoutNotFinished:
            return LayoutNotFinished(str(e) or "The layout isn't finished.")

        if not self._lock.acquire(blocking=False):
            raise RuntimeError("a build is running")
        self.last_leftovers: list[str] = []
        device = None
        try:
            try:
                device = self.device_factory()
            except DeviceError as e:
                raise BuildNotReady(f"Can't reach the emulator: {e}") from e
            try:
                if save:
                    if self.navigate:  # reloads if disconnected; keeps the edit mode (and draft) that's open
                        from .navigate import open_spare_layout
                        open_spare_layout(device, self.SHARE_SLOT, clear=False, leave_other=False,
                                          log=lambda m: None)
                    self.check_slot(device)  # never save another base over this one
                    for round_ in range(self.LEFTOVER_ROUNDS + 1):
                        try:
                            save_layout(device, log=lambda m: None)
                            break
                        except NotFinished:
                            if round_ == self.LEFTOVER_ROUNDS:
                                raise
                            got = self.place_leftovers(device)
                            if not got:
                                raise NotFinished(
                                    "The layout isn't finished (something is still in the tray) and I couldn't put "
                                    "what's left down: there may be no room for it. Place it by hand, then press "
                                    "Save & share.") from None
                            self.last_leftovers += got
                    self._mark_slot_saved()
                    if self.last_run_dir is not None:  # once: the first save after the build
                        keep_for_training(self.last_run_dir, self.training_root, self.name)
                        self.last_run_dir = None
                elif self.navigate:  # from the village (or after a disconnect) to the Layout Editor
                    from .navigate import open_layout_editor
                    open_layout_editor(device, log=lambda m: None)
                return share_link(device, self.SHARE_SLOT, log=lambda m: None)
            except NotFinished as e:
                raise unfinished(e) from e
            except ShareError as e:
                raise BuildNotReady(str(e)) from e
        except (LayoutNotFinished, SlotUnsure):
            raise  # a layout problem (no room for what's left, or it's gone): the account stays in use
        except Exception as e:
            self.flag_issue(e, "save and share" if save else "share", context, device)
            raise
        finally:
            self._lock.release()

    # ---- slot 3: which build is in it ---------------------------------------
    def _slot_file(self) -> Path:
        return self.out_root / SLOT_FILE

    def slot(self) -> dict | None:
        """What slot 3 holds (see SLOT_FILE), or None if nothing was recorded yet (builds from
        before it was kept: taken to hold the newest run, as before)."""
        f = self._slot_file()
        if not f.exists():
            return None
        try:
            got = json.loads(f.read_text(encoding="utf-8"))
            return got if isinstance(got, dict) else {"run": None, "why": "unreadable"}
        except (OSError, ValueError):
            return {"run": None, "why": "unreadable"}

    def _set_slot(self, run: str | None, saved: bool = False, why: str = "", check: bool = False) -> None:
        try:
            self.out_root.mkdir(parents=True, exist_ok=True)
            self._slot_file().write_text(json.dumps({"run": run, "saved": saved, "why": why, "check": check,
                                                     "at": datetime.now().isoformat(timespec="seconds")}),
                                         encoding="utf-8")
        except OSError:
            pass

    def _mark_slot_saved(self) -> None:
        got = self.slot()
        if got is not None and got.get("run"):
            self._set_slot(got["run"], saved=True)

    def disturb_slot(self, why: str) -> None:
        """Slot 3's unsaved pieces may be gone (Remove All pressed, or its edit mode cancelled):
        no /resume or Save & share of the build that was there. A saved build stays."""
        got = self.slot()
        if got is not None and got.get("saved") and why != "cleared for a new build":
            return  # cancelling edit mode keeps what was saved
        self._set_slot(None, why=why)

    def doubt_slot(self, why: str) -> None:
        """The game was closed, and only sometimes keeps unsaved pieces: look before they're used
        again (check_slot). A saved build stays either way."""
        got = self.slot()
        run = self.newest_run() if got is None else got.get("run")
        if run and not (got or {}).get("saved"):
            self._set_slot(run, why=why, check=True)

    def check_slot(self, device) -> None:
        """If the game was closed since slot 3's build stopped: compare the map (slot 3 open in
        Village Edit Mode) with how it was before. SlotGone if the pieces aren't there any more,
        SlotUnsure if that can't be told; if they are, slot 3 counts as holding the build again."""
        got = self.slot()
        if not (got or {}).get("check"):
            return
        d = self.run_dir(got.get("run") or "")
        empty = cv2.imread(str(d / "start.png")) if d is not None else None
        try:
            if empty is None:
                raise SlotUnsure(SLOT_UNSURE)
            grid0 = start_grid(d)
            top = find_tray(device.screenshot()).top
            if frame_view(device, empty, grid0, top, log=lambda m: None) is None:
                raise SlotUnsure(SLOT_UNSURE)
            now = filled_tiles(empty, grid0, device.screenshot(), top)
            if now is None:
                raise SlotUnsure(SLOT_UNSURE)
            done = read_build_log((d / "build.log").read_text(encoding="utf-8"))
        except SlotUnsure:
            raise
        except (TrayNotFound, BuildNotReady, OSError) as e:
            raise SlotUnsure(SLOT_UNSURE) from e
        last = next((f for n in ("final.png", STOPPED_PICTURE) if (f := d / n).exists()), None)
        picture = cv2.imread(str(last)) if last is not None else None
        before = filled_tiles(empty, grid0, picture, top) if picture is not None else None  # None: the log alone
        if not still_there(now, before, done):
            self.disturb_slot(f"{got.get('why')}, and the pieces weren't there afterwards")
            raise SlotGone(SLOT_GONE)
        self._set_slot(d.name)

    def holds(self, run: str | None) -> bool:
        """Does slot 3 still hold run folder ``run``'s build, as far as is known? (After the game
        was closed that's only certain once check_slot has looked.)"""
        got = self.slot()
        if got is None:  # nothing recorded yet: only the newest run can be there
            return run is not None and run == self.newest_run()
        return run is not None and got.get("run") == run

    def newest_run(self) -> str | None:
        if not self.out_root.exists():
            return None
        runs = [d.name for d in self.out_root.iterdir() if d.is_dir() and (d / "layout.json").exists()]
        return max(runs, default=None)

    def run_dir(self, run: str) -> Path | None:
        """The folder of run ``run`` (a plain folder name), if it exists."""
        if not run or not re.fullmatch(r"[\w.-]+", run) or run in (".", ".."):
            return None
        d = self.out_root / run
        return d if (d / "layout.json").exists() else None

    # ---- issues: a failed share takes the emulator out of use ---------------
    @property
    def key(self) -> str:
        """The account's name for files and messages ("main" when there's only one, unnamed)."""
        return self.name or "main"

    def _issue_file(self) -> Path | None:
        if self.issues_dir is None:
            return None
        return self.issues_dir / f"{self._file_key}.json"

    @property
    def _file_key(self) -> str:
        return re.sub(r"[^\w.-]", "_", self.key)

    def _load_issue(self) -> dict | None:
        f = self._issue_file()
        if f is None or not f.exists():
            return None
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"account": self.key, "error": f"unreadable issue file {f}"}  # still out of use

    def _log_issue(self, entry: dict) -> None:
        if self.issues_dir is None:
            return
        with open(self.issues_dir / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")

    def flag_issue(self, error: BaseException | str, what: str = "share", context: dict | None = None,
                   device=None) -> dict:
        """Take this account's emulator out of use (``reserve`` refuses it) until clear_issue,
        and keep a record of what went wrong: the error and its traceback, the account and its
        emulator, ``context`` (where it was asked for) and a screenshot of the emulator now, if
        ``device`` can still take one. Written to issues_dir (it survives a restart). Returns
        the record (also ``self.issue``)."""
        import traceback

        now = datetime.now()
        entry = {
            "event": "flagged",
            "time": now.isoformat(timespec="seconds"),
            "account": self.key,
            "emulator": self.serial or "the only emulator attached",
            "what": what,
            "error": (str(error) or type(error).__name__) if isinstance(error, BaseException) else str(error),
            "error_type": type(error).__name__ if isinstance(error, BaseException) else "",
            **(context or {}),
        }
        if isinstance(error, BaseException):
            entry["traceback"] = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        if self.issues_dir is not None:
            try:
                self.issues_dir.mkdir(parents=True, exist_ok=True)
                if device is not None:
                    try:
                        frame = device.screenshot()
                        shot = self.issues_dir / f"{now:%Y%m%d-%H%M%S}-{self._file_key}.png"
                        if cv2.imwrite(str(shot), frame):
                            entry["screenshot"] = str(shot)
                    except Exception:  # noqa: BLE001 - the emulator may be gone: the record matters more
                        pass
                self._issue_file().write_text(json.dumps(entry, indent=1, default=str), encoding="utf-8")
                self._log_issue(entry)
            except OSError:
                pass  # still out of use (in memory) even if the disk write failed
        self.issue = entry
        return entry

    def clear_issue(self, by: str = "") -> dict | None:
        """Put the emulator back in use (a bot admin fixed it). Returns the issue it had, or None."""
        was = self.issue
        if was is None:
            return None
        self.issue = None
        f = self._issue_file()
        if f is not None:
            try:
                f.unlink(missing_ok=True)
                self._log_issue({"event": "cleared", "time": datetime.now().isoformat(timespec="seconds"),
                                 "account": self.key, "by": by, "flagged_at": was.get("time")})
            except OSError:
                pass
        return was

    def heal(self, state: str) -> bool:
        """The watchdog's fix-up on an idle account (reserve it first): open the game if it's
        closed (``state`` "no_game"), or press Reload game if it shows the disconnected dialog.
        Looks for a popup blocking the game too (``blocked``). True if it did something, or a
        popup that was blocking the game has gone."""
        from .device import GAME_PACKAGE
        from .navigate import NavigationError, reload_if_disconnected

        if state == "no_game":  # whether or not it opens again now
            self.doubt_slot("the game was closed")
        try:
            device = self.device_factory()
            if state == "no_game":
                device._run("shell", "monkey", "-p", GAME_PACKAGE, "-c", "android.intent.category.LAUNCHER", "1",
                            check=False)
                time.sleep(40)  # loading into the village
                return True
            if state in (ONLINE, BLOCKED):
                did = reload_if_disconnected(device, wait=90, log=lambda m: None)
                was, self.blocked = self.blocked, ""  # it got past the look for popups
                return did or bool(was)
        except (DeviceError, NavigationError, OSError) as e:
            self._note_popup(e)
            return False
        return False

    def place_leftovers(self, device) -> list[str]:
        """Put the leftmost card in the tray down in free space (see AutoBuilder.place_leftmost).
        Logged to a run folder of its own, ``<stamp>-leftovers``."""
        out = self.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-leftovers")
        out.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        try:
            builder = self.builder_on_screen(device, IconLibrary(self.icons_dir), lines.append, out)
            return builder.place_leftmost()
        except (BuildNotReady, TrayNotFound) as e:
            lines.append(f"couldn't put the leftovers down: {e}")
            return []
        finally:
            (out / "build.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- replays ---------------------------------------------------------
    def capture_replay(self, link: str) -> np.ndarray:
        """A screenshot of the base in the replay ``link``, paused at its start. The game is
        brought back to the village first if it was left elsewhere, and is left there. See
        basebot/replay.py."""
        from .replay import ReplayError, capture_replay_link

        if not self._lock.acquire(blocking=False):
            raise RuntimeError("a build is running")
        try:
            try:
                device = self.device_factory()
            except DeviceError as e:
                raise BuildNotReady(f"Can't reach the emulator: {e}") from e
            self.disturb_slot("a replay was opened")  # leaving edit mode drops unsaved pieces
            try:
                return capture_replay_link(device, link, log=lambda m: None)
            except ReplayError as e:
                self._note_popup(e)
                raise BuildNotReady(str(e)) from e
        finally:
            self._lock.release()

    # ---- layout links ---------------------------------------------------
    def capture_layout(self, link: str) -> np.ndarray:
        """A screenshot of the base behind a layout link, copied into slot 3 in Village Edit
        Mode and then cancelled (slot 3 keeps its layout). The game must be on the village;
        it's left there. See basebot/layout_link.py."""
        from .layout_link import LayoutLinkError, capture_layout_link

        if not self._lock.acquire(blocking=False):
            raise RuntimeError("a build is running")
        try:
            try:
                device = self.device_factory()
            except DeviceError as e:
                raise BuildNotReady(f"Can't reach the emulator: {e}") from e
            self.disturb_slot("a layout link was opened")  # copied into slot 3, then cancelled
            try:
                return capture_layout_link(device, link, log=lambda m: None)
            except LayoutLinkError as e:
                self._note_popup(e)
                raise BuildNotReady(str(e)) from e
        finally:
            self._lock.release()

    # ---- checks ---------------------------------------------------------
    def check_space(self) -> None:
        """BuildNotReady if the disk is too full to record a build (its log, which /resume needs,
        and its pictures)."""
        if self.min_free_gb and (free := free_gb(self.out_root)) < self.min_free_gb:
            raise BuildNotReady(f"The bot's computer is nearly out of disk space ({free:.1f} GB left), so it "
                                "can't start a build until that's sorted out.")

    def preflight(self):
        """(device, library, grid, first screenshot) if a build can start, else BuildNotReady."""
        self.check_space()
        try:
            device = self.device_factory()
        except DeviceError as e:
            raise BuildNotReady(f"Can't reach the emulator: {e}") from e
        lib = IconLibrary(self.icons_dir)
        if not lib.entries:
            raise BuildNotReady("No tray icons are labelled yet. Run `autobuild calibrate` and label them first.")
        if self.navigate:
            from .navigate import open_spare_layout
            from .share import ShareError
            self.disturb_slot("cleared for a new build")  # Remove All: whatever was there is gone
            try:
                open_spare_layout(device, self.SHARE_SLOT, clear=True, log=lambda m: None)
            except ShareError as e:
                self._note_popup(e)
                raise BuildNotReady(str(e)) from e
        frame = device.screenshot()
        try:
            tray = find_tray(frame)
        except TrayNotFound as e:
            raise BuildNotReady("The game isn't showing the building tray. Open Village Edit Mode on a spare layout.") from e
        ref = self.reference()
        if ref is not None:  # zoom out and centre the view as last time (the game may have reloaded)
            frame_view(device, ref[0], ref[1], tray.top, log=lambda m: None)
            frame = device.screenshot()
        else:  # first build on this account: zoom out and put the lawn in the middle of the view
            frame = centre_view(device, tray.top)
        try:
            grid = checker_grid(frame, tray.top)
        except GridNotFound as e:
            raise BuildNotReady(
                "The layout isn't empty (or the village isn't fully in view). In Village Edit Mode on a spare "
                "layout, press Remove All, zoom all the way out, then try again."
            ) from e
        self.save_reference(frame, grid)
        return device, lib, grid, frame

    def reference(self) -> tuple[np.ndarray, VillageGrid] | None:
        if not (self.ref_frame.exists() and self.ref_grid.exists()):
            return None
        img = cv2.imread(str(self.ref_frame))
        try:
            c = json.loads(self.ref_grid.read_text())
            grid = VillageGrid(*(tuple(c[k]) for k in GRID_CORNERS))
        except (ValueError, KeyError, TypeError):
            return None
        return (img, grid) if img is not None else None

    def save_reference(self, frame: np.ndarray, grid: VillageGrid) -> None:
        self.ref_frame.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.ref_frame), frame)
        h, w = frame.shape[:2]
        self.ref_grid.write_text(json.dumps({"screen": [w, h], **{k: [float(v) for v in getattr(grid, k)]
                                                                   for k in GRID_CORNERS}}, indent=2))

    # ---- finishing a layout ---------------------------------------------
    def finish(self, on_line: Callable[[str], None] | None = None) -> BuildOutcome:
        """Put everything left in the tray down in free space on the layout that's open, however
        it was built. Free tiles are the ones that still look like the empty lawn did."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("a build is already running")
        try:
            try:
                device = self.device_factory()
            except DeviceError as e:
                raise BuildNotReady(f"Can't reach the emulator: {e}") from e
            lib = IconLibrary(self.icons_dir)
            return self._finish(device, lib, on_line)
        finally:
            self._lock.release()

    def builder_on_screen(self, device, lib: IconLibrary, log: Callable[[str], None], out: Path) -> AutoBuilder:
        """A builder for the layout open in Village Edit Mode, however it was built: the view
        lined up with the saved empty lawn, and every tile that no longer looks like it taken."""
        ref = self.reference()
        if ref is None:
            raise BuildNotReady("No empty-lawn screenshot to work from yet: run one build first.")
        frame = device.screenshot()
        try:
            tray = find_tray(frame)
        except TrayNotFound as e:
            if tray_dimmed(frame):
                raise BuildNotReady("A popup is open in the game. Close it, then try again.") from e
            raise BuildNotReady("Nothing left in the tray, or Village Edit Mode isn't open.") from e
        grid = frame_view(device, ref[0], ref[1], tray.top, log=lambda m: None)
        if grid is None:
            raise BuildNotReady("Can't line the view up with the saved empty lawn (different scenery?).")
        builder = AutoBuilder(device, lib, grid, log=log, debug_dir=out / "debug")
        empty = ref[0]
        frame = device.screenshot()
        tray = find_tray(frame)
        # Taken: tiles that no longer look like the empty lawn, except plain grass (the ring a
        # building's grass patch puts round its footprint, which can be built on).
        M = camera_transform(empty, frame, ref[1], tray.top)
        if M is not None:  # the empty lawn as it would look in this exact view
            empty = cv2.warpAffine(empty, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        taken = builder.changed_tiles(empty, frame, tray.top) & ~grass_tiles(builder.grid, frame)
        builder.base_occupied |= taken
        builder.occupied |= taken
        builder.planned |= taken
        return builder

    def _finish(self, device, lib, on_line) -> BuildOutcome:
        out = self.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-finish")
        lines: list[str] = []

        def log(line: str) -> None:
            lines.append(line)
            progress.last = line
            if on_line:
                on_line(line)

        started = time.time()
        builder = self.builder_on_screen(device, lib, log, out)  # BuildNotReady before anything's made
        out.mkdir(parents=True, exist_ok=True)
        progress = self.current = Progress()
        try:
            filled = builder.fill()
        finally:
            (out / "build.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
            progress.finished = True
        final = clean_shot(device, on_line or (lambda _: None))
        cv2.imwrite(str(out / "final.png"), final)
        minutes = (time.time() - started) / 60
        layout = Layout(buildings=[], title="finish")
        summary, left = summarise(layout, BuildReport(), lib, minutes, filled, finishing=True,
                                  unrecognised=builder.unrecognised_count)
        (out / "summary.txt").write_text(summary, encoding="utf-8")
        return BuildOutcome(BuildReport(), summary, out, _png(final), _png(final), minutes, left, filled,
                            builder.unrecognised_count)

    # ---- resuming -------------------------------------------------------
    def last_stopped(self) -> Resume | None:
        """The newest build, if it hasn't been resumed yet and either stopped part way (no
        report.json) or finished but left pieces it could have built (failed drops, a type
        given up on); else None. Pieces with no labelled tray icon don't count: another go
        can't build those. Older builds never count: a newer build has been started on the
        game since, so carrying them on would mix two layouts."""
        if not self.out_root.exists():
            return None
        runs = sorted(d for d in self.out_root.iterdir() if d.is_dir() and (d / "layout.json").exists())
        if not runs:
            return None
        d = runs[-1]
        if self.live_run is not None and d == self.live_run:  # still running: not stopped
            return None
        if (d / "resumed.txt").exists() or not (d / "start.png").exists() or not (d / "build.log").exists():
            return None
        finished = (d / "report.json").exists()
        if finished:
            try:
                steps = json.loads((d / "report.json").read_text(encoding="utf-8"))["steps"]
            except (ValueError, KeyError):
                return None
            if not any(s["status"] in ("failed", "not_found") and s.get("note") != "no labelled icon" for s in steps):
                return None
        log_text = (d / "build.log").read_text(encoding="utf-8")
        return Resume(d, Layout.load(d / "layout.json"), read_build_log(log_text), log_text, finished,
                      gone="" if self.holds(d.name) else SLOT_GONE)

    def preflight_resume(self, resume: Resume):
        """Like ``preflight``, for a half-built layout: the grid comes from the stopped run's
        first screenshot (an empty lawn) moved to wherever the camera is now. BuildNotReady
        (SLOT_GONE) if slot 3 doesn't hold that build any more, e.g. something ran while it waited."""
        if not self.holds(resume.run_dir.name):
            raise BuildNotReady(SLOT_GONE)
        self.check_space()
        try:
            device = self.device_factory()
        except DeviceError as e:
            raise BuildNotReady(f"Can't reach the emulator: {e}") from e
        lib = IconLibrary(self.icons_dir)
        if not lib.entries:
            raise BuildNotReady("No tray icons are labelled yet. Run `autobuild calibrate` and label them first.")
        if self.navigate:  # reload if disconnected and get back into slot 3's edit mode, keeping the draft
            from .navigate import open_spare_layout
            from .share import ShareError
            try:
                open_spare_layout(device, self.SHARE_SLOT, clear=False, leave_other=False, log=lambda m: None)
            except ShareError as e:
                self._note_popup(e)
                raise BuildNotReady(str(e)) from e
        frame = device.screenshot()
        try:
            tray = find_tray(frame)
        except TrayNotFound as e:
            if tray_dimmed(frame):
                raise BuildNotReady("A popup is open in the game (e.g. a hero banner's hero picker). "
                                    "Tap outside it to close it, then try again.") from e
            raise BuildNotReady("The game isn't showing the building tray. Open Village Edit Mode on the "
                                "layout the build stopped on.") from e
        self.check_slot(device)  # the game was closed since: are the pieces still there?
        start = cv2.imread(str(resume.run_dir / "start.png"))
        grid0 = start_grid(resume.run_dir)
        grid = frame_view(device, start, grid0, tray.top, log=lambda m: None)
        if grid is None:
            raise BuildNotReady("The view has changed since the build stopped and I can't line it up with it. "
                                "Zoom all the way out with the village in the middle, then try again.")
        return device, lib, grid, device.screenshot()

    # ---- build ----------------------------------------------------------
    def build(self, layout: Layout, on_line: Callable[[str], None] | None = None, prepared=None,
              resume: Resume | None = None) -> BuildOutcome:
        """Build ``layout`` (carrying on from ``resume`` if given). Raises BuildNotReady, or
        RuntimeError if a build is already running."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("a build is already running")
        self._sign = time.monotonic()
        try:
            device, lib, grid, frame = prepared or (self.preflight_resume(resume) if resume else self.preflight())
            for attempt in range(1 + (self.RELOAD_RETRIES if self.navigate else 0)):
                try:
                    return self._build(device, lib, grid, frame, layout, on_line, resume)
                except BuildCancelled:
                    raise
                except Exception:
                    # The game disconnected part way ("Anyone there?"): reload, get back into the
                    # layout and carry on from where it got to. Anything else stops the build.
                    if not self.navigate or attempt == self.RELOAD_RETRIES or not self._reloaded(device):
                        self._doubt_if_closed(device)
                        raise
                    resume = self.last_stopped()
                    if resume is None:
                        raise
                    layout = resume.layout
                    if on_line:
                        on_line(f"--- the game disconnected; reloaded it, carrying on after {len(resume.done)} ---")
                    self._sign = time.monotonic()
                    device, lib, grid, frame = self.preflight_resume(resume)
        finally:
            self._lock.release()

    RELOAD_RETRIES = 3

    def _doubt_if_closed(self, device) -> None:
        """The build stopped on an error: if that's because the game closed, note it now, as someone
        may open it again before the watchdog looks."""
        from .device import GAME_PACKAGE
        try:
            if not device.shell("pidof", GAME_PACKAGE).strip():
                self.doubt_slot("the game closed during the build")
        except Exception:  # noqa: BLE001 - can't tell; the error that stopped the build matters more
            pass

    def _reloaded(self, device) -> bool:
        from .navigate import reload_if_disconnected
        from .share import ShareError
        try:
            return reload_if_disconnected(device, log=lambda m: None)
        except (ShareError, DeviceError) as e:
            self._note_popup(e)
            return False

    def _build(self, device, lib: IconLibrary, grid: VillageGrid, frame, layout: Layout, on_line,
               resume: Resume | None = None) -> BuildOutcome:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out, n = self.out_root / stamp, 1
        while out.exists():  # two runs in the same second
            n += 1
            out = self.out_root / f"{stamp}-{n}"
        out.mkdir(parents=True)
        layout.save(out / "layout.json")
        self.last_run_dir = out
        self.live_run = out
        self._set_slot(out.name)  # slot 3 holds this build now (unsaved)
        progress = self.current = Progress()
        progress.total = len(layout.buildings) - (len(resume.done) if resume else 0)  # until the steps say
        log_file = (out / "build.log").open("w", encoding="utf-8")
        if resume:
            # Keep the first run's screenshot and grid (a later resume lines the view up with
            # them) and the earlier log (so a later resume knows everything placed so far).
            cv2.imwrite(str(out / "start.png"), cv2.imread(str(resume.run_dir / "start.png")))
            save_grid(out / "grid.json", start_grid(resume.run_dir))
            cv2.imwrite(str(out / "resume_start.png"), frame)
            if resume.log_text.strip():
                log_file.write(resume.log_text.rstrip("\n") + "\n")
            log_file.write(f"--- resumed from {resume.run_dir.name} after {len(resume.done)} buildings ---\n")
            log_file.flush()
            (resume.run_dir / "resumed.txt").write_text(f"resumed in {stamp}\n", encoding="utf-8")
        else:
            cv2.imwrite(str(out / "start.png"), frame)
            save_grid(out / "grid.json", grid)

        def log(line: str) -> None:
            self._sign = time.monotonic()
            log_file.write(line + "\n")
            log_file.flush()
            progress.track(line)
            if on_line:
                on_line(line)

        started = time.time()
        builder = None
        try:
            builder = AutoBuilder(device, lib, grid, log=log, debug_dir=out / "debug",
                                  cancelled=self._cancel.is_set, wall_check_every=self.wall_check_every)
            builder.final_sweep = not self.quick_fill
            progress.snapshot = lambda: builder.screen.last
            if resume:
                builder.resume(resume.done)
            report = builder.build(layout)
            # Then everything left in the tray (traps, pieces the scan missed) into free space,
            # so the layout editor will save it.
            if self.fill:
                log("--- filling free space with what's left in the tray ---")
            filled = builder.fill() if self.fill else []
            labelled = None
            if self.fill and builder.unknown_pictures:
                missing = without_a_card(report.steps, filled, builder.known_cards)
                labelled = auto_label(lib, builder.unknown_pictures, missing, log)
        except BuildCancelled:
            log("--- cancelled ---")
            raise
        finally:
            if (seen := getattr(builder, "last_still", None)) is not None:  # until there's a final.png
                cv2.imwrite(str(out / STOPPED_PICTURE), seen)
            log_file.close()
            progress.finished = True
            self.live_run = None
        (out / "report.json").write_text(report.to_json())
        final = clean_shot(device, on_line or (lambda _: None))  # the build log is closed by now
        rechecked = self._look_again(out, report, filled, final, builder.grid)
        overlay = draw_plan(final, builder.grid, layout)
        if cv2.imwrite(str(out / "final.png"), final):
            (out / STOPPED_PICTURE).unlink(missing_ok=True)
        cv2.imwrite(str(out / "final_overlay.png"), overlay)
        minutes = (time.time() - started) / 60
        summary, left = summarise(layout, report, lib, minutes, filled, unrecognised=builder.unrecognised_count,
                                  rechecked=rechecked)
        if labelled:
            summary += (f"\nThe unrecognised card was worked out to be {get_type(labelled).name}: "
                        "the next build will place it.")
        (out / "summary.txt").write_text(summary, encoding="utf-8")
        (out / "filled.json").write_text(json.dumps([f.__dict__ for f in filled], indent=1))
        (out / "outcome.json").write_text(json.dumps({"minutes": minutes}))  # for Save & share after a restart
        return BuildOutcome(report, summary, out, _png(final), _png(overlay), minutes, left, filled,
                            builder.unrecognised_count, layout, builder.grid, rechecked)

    def _look_again(self, out: Path, report: BuildReport, filled: list, final: np.ndarray,
                    grid: VillageGrid) -> Recheck | None:
        """Scan the finished base and correct ``report`` where the build got a piece wrong (recheck.py),
        on disk too. None if that isn't possible: the report stays as the build made it."""
        if self.see is None:
            return None
        steps = [replace(s) for s in report.steps]
        try:
            found = recheck(steps, filled, self.see(final), final, grid, cv2.imread(str(out / "start.png")),
                            start_grid(out))
        except Exception:  # noqa: BLE001 - only a second opinion
            logger.exception("couldn't check the finished base of %s again", out.name)
            return None
        if found is None:
            logger.warning("couldn't line up the finished base of %s with its blueprint to check it again", out.name)
            return None
        report.steps = steps
        if found.changes:
            (out / "report.json").write_text(report.to_json())
            (out / "recheck.json").write_text(json.dumps([{**s.__dict__, "was": was} for s, was in found.changes], indent=1))
            with (out / "build.log").open("a", encoding="utf-8") as f:  # so /resume knows what's really there
                f.write("--- the finished base scanned again ---\n" + "\n".join(found.log_lines()) + "\n")
        return found


class BuildPool:
    """Several game accounts, each in its own emulator instance with its own BuildService.
    A new build goes to the first free one; saving, sharing and resuming go to the account
    that built the layout. Each account keeps its own run folders and empty-lawn reference
    (sceneries can differ between accounts)."""

    def __init__(self, services: list[BuildService]):
        if not services:
            raise ValueError("no accounts")
        self.services = services

    @classmethod
    def from_accounts(cls, accounts, adb: str | None = None, navigate: bool = True,
                      out_root: str | Path = "out/builds", data_root: str | Path = "data/accounts",
                      issues_dir: str | Path | None = ISSUES_DIR, **kwargs) -> "BuildPool":
        """``accounts``: (name, serial) pairs. One account keeps the old single-account folders.
        ``issues_dir``: where failed shares flag an account (see BuildService.flag_issue)."""
        accounts = list(accounts)
        kwargs["issues_dir"] = issues_dir
        if len(accounts) <= 1:
            name, serial = accounts[0] if accounts else ("", None)
            return cls([BuildService(serial=serial, adb=adb, navigate=navigate, name=name, out_root=out_root,
                                     **kwargs)])
        return cls([BuildService(serial=serial, adb=adb, navigate=navigate, name=name,
                                 out_root=Path(out_root) / name,
                                 ref_frame=Path(data_root) / name / "autobuild_grid.png",
                                 ref_grid=Path(data_root) / name / "autobuild_grid.json", **kwargs)
                    for name, serial in accounts])

    def install_helpers(self, log: Callable[[str], None] = print) -> None:
        """Put the share-catcher app on every account's emulator now, so sharing never meets
        a share sheet without it. Instances that aren't running are skipped (sharing checks
        again before it starts)."""
        from .share import ShareError, ensure_helper

        for s in self.services:
            name = s.name or "the emulator"
            try:
                ensure_helper(s.device_factory())
                log(f"share helper ready on {name}")
            except (DeviceError, ShareError) as e:
                log(f"couldn't install the share helper on {name} yet: {e}")

    def adopt_reference(self, frame: str | Path = REF_FRAME, grid: str | Path = REF_GRID) -> None:
        """Switching from one account to several: the first account (the one that was used
        alone) keeps the empty-lawn reference it already had."""
        import shutil
        first = self.services[0]
        if Path(frame).exists() and Path(grid).exists() and not first.ref_frame.exists():
            first.ref_frame.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(frame, first.ref_frame)
            shutil.copyfile(grid, first.ref_grid)

    @property
    def multi(self) -> bool:
        return len(self.services) > 1

    @property
    def busy(self) -> bool:
        """Every account is busy."""
        return all(s.busy for s in self.services)

    def get(self, name: str) -> BuildService | None:
        return next((s for s in self.services if s.name == name), None)

    @property
    def flagged(self) -> list[BuildService]:
        """The accounts out of use after a failed share, until a bot admin clears them."""
        return [s for s in self.services if s.issue is not None]

    def reserve_free(self) -> BuildService | None:
        """Claim the first free account (``release`` it when done), or None if all are busy."""
        return next((s for s in self.services if s.reserve()), None)

    def last_stopped(self) -> tuple[BuildService, Resume] | None:
        """The newest build (across accounts) that can be carried on."""
        found = [(s, r) for s in self.services if (r := s.last_stopped()) is not None]
        return max(found, key=lambda sr: sr[1].run_dir.name) if found else None

    def last_built(self) -> BuildService:
        """The account with the newest build (the one /share means by default)."""
        def newest(s: BuildService) -> str:
            if not s.out_root.exists():
                return ""
            runs = [d.name for d in s.out_root.iterdir() if d.is_dir() and (d / "layout.json").exists()]
            return max(runs, default="")
        return max(self.services, key=newest)


GRID_CORNERS = ("top", "right", "bottom", "left")


def centre_view(device, tray_top: int) -> np.ndarray:
    """Zoom all the way out and pan so the empty lawn sits in the middle of the space above
    the tray (some sceneries don't zoom out as far, leaving a corner at the screen's edge).
    Returns a screenshot of the result; leaves the view alone if the lawn can't be found."""
    from .device import pinch_out

    try:
        pinch_out(device, rounds=2)
    except Exception:  # noqa: BLE001 - no touchscreen (tests, images)
        pass
    frame = device.screenshot()
    for _ in range(2):
        try:
            grid = checker_grid(frame, tray_top)
        except GridNotFound:
            return frame
        w = frame.shape[1]
        dx = w / 2 - (grid.left[0] + grid.right[0]) / 2
        dy = tray_top / 2 - (grid.top[1] + grid.bottom[1]) / 2
        if np.hypot(dx, dy) < 15:
            break
        # Drag on scenery left of the village, which doesn't react to touches.
        p = np.array([0.08 * w, 0.65 * frame.shape[0]])
        q = p + (dx, dy)
        device.drag_path([p, p + (q - p) * 0.3, p + (q - p) * 0.7, q, q], step=0.2)
        time.sleep(0.8)
        frame = device.screenshot()
    return frame


TRAINING_FILES = ("final.png", "layout.json", "report.json", "grid.json", "start.png")


def keep_for_training(run_dir: Path, root: Path, account: str = "") -> Path | None:
    """Copy a build the game saved (so the base really is as built) to
    ``<root>/<account>-<run>/``: the finished village (final.png), the layout it was built from,
    the report and the grid, a screenshot paired with known answers for training the scan.
    Missing files are skipped; a failure here never stops a share."""
    import shutil

    if not run_dir.exists() or not (run_dir / "final.png").exists():
        return None
    dest = root / (f"{account}-{run_dir.name}" if account else run_dir.name)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        for name in TRAINING_FILES:
            if (run_dir / name).exists():
                shutil.copy2(run_dir / name, dest / name)
    except OSError:
        return None
    return dest


def save_grid(path: Path, grid: VillageGrid) -> None:
    path.write_text(json.dumps({k: [float(v) for v in getattr(grid, k)] for k in GRID_CORNERS}))


def start_grid(run_dir: Path) -> VillageGrid:
    """The village grid as it was on a run's first screenshot. BuildNotReady if unreadable."""
    try:
        if (run_dir / "grid.json").exists():
            c = json.loads((run_dir / "grid.json").read_text())
            # re-fitted: grids saved before the covered-corner fix may be skewed
            return VillageGrid(*_fit_diamond(*(tuple(c[k]) for k in GRID_CORNERS)))
        start = cv2.imread(str(run_dir / "start.png"))  # runs from before grid.json was saved
        return checker_grid(start, find_tray(start).top)
    except (GridNotFound, TrayNotFound, ValueError, KeyError, TypeError) as e:
        raise BuildNotReady(f"Can't read the village grid from {run_dir.name}/start.png.") from e


def _png(img: np.ndarray, max_width: int = 1600) -> bytes:
    if img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def by_hand(key: str) -> bool:
    """Is a piece worth listing under "Place by hand" when it missed its spot? Not traps or
    Hidden Teslas: they go down in free space, and where exactly hardly matters."""
    return visible(key)


def summarise(layout: Layout, report: BuildReport, lib: IconLibrary, minutes: float,
              filled: list | None = None, finishing: bool = False, unrecognised: int = 0,
              rechecked: Recheck | None = None) -> tuple[str, list[str]]:
    counts = report.counts()
    total = len(report.steps)
    if finishing:
        lines = [f"Finished the layout in {minutes:.0f} min."]
    else:
        lines = [f"Built in {minutes:.0f} min: {counts.get('placed', 0) + counts.get('corrected', 0)} of {total} on target."]
    left: list[str] = []
    refilled = Counter(f.type for f in (filled or []) if f.status in ("placed", "misplaced"))
    for s in report.steps:
        if not by_hand(s.type):
            continue
        if s.status in ("not_found", "failed") and refilled[s.type] > 0:
            refilled[s.type] -= 1  # it went down in free space instead of its own spot
            left.append(f"{get_type(s.type).name} (meant for ({s.x}, {s.y})): put in free space, move it")
            continue
        if s.status in ("not_found", "failed"):
            left.append(f"{get_type(s.type).name} at ({s.x}, {s.y})" + (f": {s.note}" if s.note else ""))
        elif s.status == "misplaced" and s.sure:
            left.append(f"{get_type(s.type).name} at ({s.x}, {s.y}): {s.note}")
    unlabelled = sorted({s.type for s in report.steps if s.note == "no labelled icon"})
    if unlabelled:
        lines.append("No labelled tray icon for: " + ", ".join(CATALOGUE[k].name for k in unlabelled) + ".")
    if not finishing and not any(b.type == "town_hall" for b in layout.buildings):
        lines.append("The layout has no Town Hall: place it yourself.")
    if left:
        lines.append(f"Place by hand ({len(left)}):")
        grouped = Counter(left)
        lines += [f"• {k}" + (f" ×{n}" if n > 1 else "") for k, n in grouped.items()]
    extra = unplanned(layout, report.steps, filled)
    if extra:
        lines.append(f"Not on the blueprint ({tally(extra)}): "
                     + ", ".join(get_type(k).name + (f" ×{n}" if n > 1 else "") for k, n in extra.items())
                     + ". They went in free space: move them where they belong.")
    if filled:
        put = Counter(get_type(f.type).name for f in filled if f.status in ("placed", "misplaced"))
        if put:
            lines.append("Put down in free space from what was left in the tray: "
                         + ", ".join(f"{k} ×{n}" if n > 1 else k for k, n in put.items()) + ".")
        stuck = Counter(get_type(f.type).name for f in filled if f.status == "not_found")
        if stuck:
            lines.append("No room left for: " + ", ".join(stuck) + ".")
    if unrecognised:
        lines.append(f"{unrecognised} kind(s) of card left in the tray weren't recognised (an upgrade or a new "
                     "look can change a card's picture): place them by hand.")
    if rechecked is not None:
        found = [f"{len(v)} {what}" for v, what in ((rechecked.caught, "the build had wrong"),
                                                    (rechecked.cleared, "in doubt that are on their spot")) if v]
        lines.append("The finished base was scanned again to check it: " + (" and ".join(found) or "nothing new") + ".")
    flagged = [s for s in report.steps if s.status == "misplaced" and not s.sure]
    if flagged:
        lines.append(f"{len(flagged)} flagged as possibly a tile off (often just hard to read in crowded spots): "
                     "compare with the outlines on the overlay.")
    lines.append("The build itself saves nothing in the game: the layout is saved when it's shared.")
    return "\n".join(lines), left
