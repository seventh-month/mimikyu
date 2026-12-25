"""Talk to an Android device or emulator (BlueStacks, LDPlayer, a phone) over ADB.

Only three things are needed: a screenshot, a tap and a drag. Coordinates are in
screenshot pixels, which is what ``adb shell input`` expects too.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Where emulators keep their own copy of adb, tried when `adb` isn't on PATH.
_KNOWN_ADB = [
    r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
    r"C:\Program Files\BlueStacks\HD-Adb.exe",
    r"C:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer\nx_main\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
]


_MUMU_MANAGERS = [
    r"C:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
]


class DeviceError(RuntimeError):
    pass


TAP_HOLD = 0.05  # seconds a tap stays pressed (MuMu's library: adb's `input tap` does its own)
SWIPE_STEP = 0.016  # seconds between the points of a plain swipe over MuMu's library
# A quick slide of the tray: moves, seconds between them, and still at the end (or it's flung).
SLIDE_MOVES, SLIDE_STEP, SLIDE_HOLD = 24, 0.016, 0.15



def mumu_serials() -> list[str]:
    """ADB addresses of running MuMu Player instances, from MuMu's own manager tool."""
    return list(mumu_instances().values())


def mumu_instances() -> dict[int, str]:
    """Running MuMu Player instances: index (0 = the first in MuMu's multi-instance manager)
    -> ADB address."""
    import json

    for exe in _MUMU_MANAGERS:
        if not Path(exe).exists():
            continue
        try:
            res = subprocess.run([exe, "info", "-v", "all"], capture_output=True, timeout=20)
            data = json.loads(res.stdout.decode(errors="replace") or "{}")
        except (subprocess.SubprocessError, ValueError, OSError):
            continue
        if "index" in data:  # a single instance comes back unwrapped
            data = {data["index"]: data}
        return {
            int(d.get("index", i)): f"{d.get('adb_host_ip', '127.0.0.1')}:{d['adb_port']}"
            for i, d in data.items()
            if isinstance(d, dict) and d.get("is_android_started") and d.get("adb_port")
        }
    return {}


def resolve_serial(serial: str | None) -> str | None:
    """``mumu:N`` -> the ADB address of MuMu instance N (it must be running); anything else
    is returned as it is."""
    if not serial or not serial.lower().startswith("mumu:"):
        return serial
    index = int(serial.split(":", 1)[1])
    running = mumu_instances()
    if index not in running:
        raise DeviceError(f"MuMu instance {index} isn't running. Start it in MuMu's multi-instance manager "
                          "with the game open.")
    return running[index]


ONLINE, NO_GAME, OFFLINE = "online", "no_game", "offline"
BLOCKED = "blocked"  # the game is open, but behind a popup someone has to deal with (navigate.BLOCKING)


def probe(serial: str | None, adb: str | None = None, timeout: float = 8) -> tuple[str, str]:
    """A quick look at whether a build could start, without taking over the device: (state,
    reason) with state ONLINE (emulator up, the game running), NO_GAME (emulator up, game
    closed) or OFFLINE (emulator off or ADB can't reach it)."""
    try:
        exe = find_adb(adb)
        if serial and serial.lower().startswith("mumu:"):
            index = int(serial.split(":", 1)[1])
            running = mumu_instances()
            if index not in running:
                return OFFLINE, f"MuMu instance {index} isn't running"
            serial = running[index]
        if serial and ":" in serial:
            subprocess.run([exe, "connect", serial], capture_output=True, timeout=timeout)
        base = [exe] + (["-s", serial] if serial else [])
        state = subprocess.run(base + ["get-state"], capture_output=True, timeout=timeout)
        if state.stdout.decode(errors="replace").strip() != "device":
            return OFFLINE, "the emulator isn't reachable over ADB"
        pid = subprocess.run(base + ["shell", "pidof", GAME_PACKAGE], capture_output=True, timeout=timeout)
        if not pid.stdout.strip():
            return NO_GAME, "the game isn't open"
        return ONLINE, ""
    except (DeviceError, ValueError) as e:
        return OFFLINE, str(e)
    except (subprocess.SubprocessError, OSError):
        return OFFLINE, "the emulator didn't answer"


def find_adb(explicit: str | None = None) -> str:
    for cand in [explicit, os.getenv("ADB_PATH"), shutil.which("adb"), *_KNOWN_ADB]:
        if cand and Path(cand).exists():
            return str(cand)
    raise DeviceError(
        "adb not found. Install Android platform-tools, or set ADB_PATH (BlueStacks ships HD-Adb.exe)."
    )


def decode_raw_screencap(data: bytes) -> np.ndarray | None:
    """BGR image from ``screencap`` without ``-p``: a 12- or 16-byte header (width, height,
    pixel format[, colour space]) then RGBA pixels. None if it isn't that (then use PNG)."""
    if len(data) < 16:
        return None
    w, h, fmt = struct.unpack("<III", data[:12])
    header = len(data) - w * h * 4
    if fmt != 1 or w == 0 or h == 0 or header not in (12, 16):  # 1: RGBA_8888
        return None
    rgba = np.frombuffer(data, np.uint8, count=w * h * 4, offset=header).reshape(h, w, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


class _Shell:
    """One ``adb shell`` kept open for input commands: each then takes a few milliseconds
    instead of starting adb again (~90 ms on Windows). Text only: screenshots, which are
    binary, still go through ``adb exec-out`` (the shell channel mangles binary on Windows)."""

    def __init__(self, argv: list[str]):
        self.p = subprocess.Popen(argv + ["shell"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, bufsize=0)
        self.lines: queue.Queue = queue.Queue()
        self.n = 0
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in iter(self.p.stdout.readline, b""):
            self.lines.put(line)
        self.lines.put(None)  # closed

    def run(self, cmd: str, timeout: float) -> str:
        """Run ``cmd`` (stderr included in the output) and wait for it to finish."""
        self.n += 1
        mark = f"__basebot_done_{self.n}__".encode()
        self.p.stdin.write(b"{ " + cmd.encode() + b" ; } 2>&1; echo " + mark + b"\n")
        self.p.stdin.flush()
        out = []
        deadline = time.monotonic() + timeout
        while True:
            line = self.lines.get(timeout=max(0.01, deadline - time.monotonic()))  # queue.Empty: too slow
            if line is None:
                raise DeviceError("adb shell closed")
            if mark in line:
                return b"".join(out).decode("utf-8", errors="replace")
            out.append(line)

    def close(self) -> None:
        try:
            self.p.kill()
        except OSError:
            pass


class Device:
    def __init__(self, serial: str | None = None, adb: str | None = None, settle: float | None = None,
                 press: float | None = None, hold: float | None = None):
        from .pace import PACE  # every pause in one place; BUILD_PACE=safe for the old ones
        settle = PACE["settle"] if settle is None else settle
        press = PACE["press"] if press is None else press
        hold = PACE["hold"] if hold is None else hold
        self.gap = PACE["gap"]
        self.adb = find_adb(adb)
        asked = serial
        self.serial = serial = resolve_serial(serial)
        self._shell: _Shell | None = None
        self._shell_lock = threading.Lock()
        self._raw = True  # screenshots as raw pixels (no PNG to encode on the device); off if unsupported
        self._display: list[str] = []  # ["-d", id] for screencap once several displays turn up
        self.settle = settle  # seconds to wait after an input for the game to redraw
        # drag_path: seconds to hold still after pressing (so the game sees a grab, not a tap)
        # and before letting go (so what's dragged doesn't trail behind the finger).
        self.press, self.hold = press, hold
        if not serial:
            attached = [
                line.split()[0]
                for line in self._run("devices", check=False).stdout.decode(errors="replace").splitlines()[1:]
                if line.strip().endswith("device")
            ]
            if not attached and (mumu := mumu_serials()):
                serial = self.serial = mumu[0]
        if serial and ":" in serial:  # network serial, e.g. BlueStacks' 127.0.0.1:5555
            try:
                subprocess.run([self.adb, "connect", serial], capture_output=True, timeout=15)
            except subprocess.TimeoutExpired as e:
                raise DeviceError(f"adb couldn't connect to {serial} within 15 s: the emulator may be frozen") from e
        # MuMu's own library for screenshots and touches (basebot/mumu_ipc.py), much faster than
        # adb; off with MUMU_IPC=off, and dropped for good the first time it goes wrong.
        from . import mumu_ipc
        self._ipc_index = mumu_ipc.instance_index(asked)
        if self._ipc_index is None:  # asked for nothing in particular, or by address
            self._ipc_index = mumu_ipc.instance_index(serial)
        self._ipc_off = os.getenv("MUMU_IPC", "on").strip().lower() in ("0", "off", "no", "false")
        state = self._run("get-state", check=False).stdout.decode(errors="replace").strip()
        if state != "device":
            raise DeviceError(
                f"no ADB device ready (state: {state or 'none'}). Start the emulator (in MuMu, start the "
                "Android device so the game can run), or turn on USB debugging on a phone."
            )

    def _run(self, *args: str, check: bool = True, timeout: float = 30) -> subprocess.CompletedProcess:
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + list(args)
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise DeviceError(f"the emulator didn't answer `adb {' '.join(args[:3])}` within {timeout:g} s "
                              f"({self.serial or 'default device'}): it may be frozen") from e
        except OSError as e:
            raise DeviceError(f"adb couldn't be started ({self.adb}): {e}") from e
        if check and res.returncode != 0:
            raise DeviceError(f"{' '.join(args)} failed: {res.stderr.decode(errors='replace').strip()}")
        return res

    def _screencap(self, *args: str) -> bytes:
        """``screencap`` output. With several displays (a MuMu app opened in its own window)
        screencap puts a warning in front of the image: then check the game is on the main
        display and name that display from now on."""
        out = self._run("exec-out", "screencap", *self._display, *args).stdout
        if self._display or not out.startswith(b"[Warning] Multiple displays"):
            return out
        self._display = ["-d", main_display_id(self)]
        return self._run("exec-out", "screencap", *self._display, *args).stdout

    # ---- MuMu's library, when it's there -------------------------------------------------
    def _fast(self, touches: bool = False):
        """MuMu's library for this emulator (touches: only once ``mumu_ipc check`` has found which
        way they run), or None: not MuMu, switched off, or it went wrong before."""
        if self._ipc_index is None or self._ipc_off:
            return None
        from . import mumu_ipc
        try:
            ipc = mumu_ipc.connect(self._ipc_index)
        except Exception as e:  # noqa: BLE001 - adb still works
            self._ipc_failed(e)
            return None
        return ipc if not touches or ipc.touch_map else None

    def _ipc_failed(self, e: Exception) -> None:
        from . import mumu_ipc
        log.warning("MuMu's screen/touch library failed (%s): using adb from now on", e)
        self._ipc_off = True
        mumu_ipc.forget(self._ipc_index)

    def _ipc_gesture(self, ipc, points, step: float, tap: tuple[float, float] | None = None,
                     gap: float = 0.1) -> bool:
        """A drag through ``points`` (then a tap at ``tap``) with MuMu's library: the same pauses
        as over adb, without an Android command per press and move. False if the library failed
        before anything was pressed (do it over adb instead); an error once it had started."""
        started = False
        try:
            ipc.down(*points[0])
            started = True
            time.sleep(self.press)
            for x, y in points[1:]:
                ipc.down(x, y)
                time.sleep(step)
            time.sleep(self.hold)
            ipc.up()
            if tap is not None:
                time.sleep(gap)
                ipc.down(*tap)
                time.sleep(TAP_HOLD)
                ipc.up()
            return True
        except Exception as e:  # noqa: BLE001
            try:
                ipc.up()
            except Exception:  # noqa: BLE001
                pass
            self._ipc_failed(e)
            if started:
                raise DeviceError(f"a drag stopped half way: {e}") from e
            return False

    def _ipc_tap(self, ipc, x: float, y: float) -> bool:
        """A quick press and release with MuMu's library (False: it failed, use adb)."""
        try:
            ipc.down(x, y)
            time.sleep(TAP_HOLD)
            ipc.up()
            return True
        except Exception as e:  # noqa: BLE001
            try:
                ipc.up()
            except Exception:  # noqa: BLE001
                pass
            self._ipc_failed(e)
            return False

    def screenshot(self) -> np.ndarray:
        ipc = self._fast()
        if ipc is not None:
            try:
                return ipc.screenshot()
            except Exception as e:  # noqa: BLE001 - adb below
                self._ipc_failed(e)
        if self._raw:
            img = decode_raw_screencap(self._screencap())
            if img is not None:
                return img
            self._raw = False  # some other format: PNG from now on
        png = self._screencap("-p")
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise DeviceError("screencap returned no image")
        return img

    def _sh(self, cmd: str, timeout: float = 30) -> str:
        """Run a shell command (output and errors as text) over the kept-open shell; if that
        fails, start it afresh next time and run this one the slow way."""
        with self._shell_lock:
            try:
                if self._shell is None:
                    self._shell = _Shell([self.adb] + (["-s", self.serial] if self.serial else []))
                return self._shell.run(cmd, timeout)
            except (DeviceError, queue.Empty, OSError, ValueError):
                if self._shell is not None:
                    self._shell.close()
                self._shell = None
        res = self._run("shell", cmd, check=False, timeout=timeout)
        return (res.stdout + res.stderr).decode("utf-8", errors="replace")

    def close(self) -> None:
        with self._shell_lock:
            if self._shell is not None:
                self._shell.close()
                self._shell = None

    def __del__(self) -> None:  # builds make a Device per step: don't leave its adb shell running
        shell = getattr(self, "_shell", None)
        if shell is not None:
            shell.close()

    def tap(self, x: float, y: float) -> None:
        ipc = self._fast(touches=True)
        if ipc is None or not self._ipc_tap(ipc, x, y):
            self._sh(f"input tap {int(x)} {int(y)}")
        time.sleep(self.settle)

    def shell(self, *args: str, timeout: float = 30) -> str:
        return self._run("exec-out", *args, check=False, timeout=timeout).stdout.decode("utf-8", errors="replace")

    def key(self, name: str) -> None:
        self._sh(f"input keyevent KEYCODE_{name}")
        time.sleep(self.settle)

    def install(self, apk: str | Path) -> None:
        self._run("install", "-r", str(apk), timeout=120)

    def drag(self, x1: float, y1: float, x2: float, y2: float, ms: int = 700) -> None:
        """Press, move slowly and release. Slow enough that the game sees a drag, not a fling."""
        ipc = self._fast(touches=True)
        if ipc is not None:
            n = max(2, int(ms / 1000 / SWIPE_STEP))
            pts = [(x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n) for i in range(n + 1)]
            press, hold = self.press, self.hold
            self.press = self.hold = 0.0  # a plain swipe: no pause before moving or letting go
            try:
                done = self._ipc_gesture(ipc, pts, SWIPE_STEP)
            finally:
                self.press, self.hold = press, hold
            if done:
                time.sleep(self.settle)
                return
        self._sh("input swipe " + " ".join(str(int(v)) for v in (x1, y1, x2, y2)) + f" {ms}", timeout=30 + ms / 1000)
        time.sleep(self.settle)

    def slide(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Slide a list along quickly, stopping dead before letting go so it isn't flung.
        False, with nothing done, without MuMu's library: over adb it would be no quicker."""
        ipc = self._fast(touches=True)
        if ipc is None:
            return False
        pts = [(x1 + (x2 - x1) * i / SLIDE_MOVES, y1 + (y2 - y1) * i / SLIDE_MOVES) for i in range(SLIDE_MOVES + 1)]
        press, hold = self.press, self.hold
        self.press, self.hold = 0.0, SLIDE_HOLD  # no pause before moving, like ``drag``
        try:
            done = self._ipc_gesture(ipc, pts, SLIDE_STEP)
        finally:
            self.press, self.hold = press, hold
        if done:
            time.sleep(self.settle)
        return done

    def _path_cmd(self, points, step: float) -> list[str]:
        (x0, y0), rest = points[0], points[1:]
        cmd = [f"input motionevent DOWN {int(x0)} {int(y0)}", f"sleep {self.press}"]
        for x, y in rest:
            cmd += [f"input motionevent MOVE {int(x)} {int(y)}", f"sleep {step}"]
        return cmd + [f"sleep {self.hold}", f"input motionevent UP {int(rest[-1][0])} {int(rest[-1][1])}"]

    def drag_path(self, points, step: float = 0.15) -> None:
        """Hold the finger down and move it through ``points`` before releasing, all in one
        shell call. Games ignore short drags; going via a far point first makes them count."""
        ipc = self._fast(touches=True)
        if ipc is not None and self._ipc_gesture(ipc, points, step):
            time.sleep(self.settle)
            return
        out = self._sh(" ; ".join(self._path_cmd(points, step)))
        if "Error" in out or "Unknown" in out:
            # Android < 11 has no motionevent: fall back to a plain swipe
            self.drag(*points[0], *points[-1], ms=1200)
            return
        time.sleep(self.settle)

    def drag_tap(self, points, step: float, tap: tuple[float, float], gap: float | None = None) -> None:
        """``drag_path`` then a tap at ``tap`` ``gap`` seconds after letting go, in one shell
        call with one settle at the end: a drop, then deselecting it."""
        if gap is None:
            gap = getattr(self, "gap", 0.1)
        ipc = self._fast(touches=True)
        if ipc is not None and self._ipc_gesture(ipc, points, step, tap, gap):
            time.sleep(self.settle)
            return
        out = self._sh(" ; ".join(self._path_cmd(points, step) + [f"sleep {gap}", f"input tap {int(tap[0])} {int(tap[1])}"]))
        if "Error" in out or "Unknown" in out:
            self.drag(*points[0], *points[-1], ms=1200)
            self.tap(*tap)
            return
        time.sleep(self.settle)


GAME_PACKAGE = "com.supercell.clashofclans"


def game_display(activities: str) -> int | None:
    """The display (logical number) the game is the resumed app on, from ``dumpsys activity
    activities``; None if it isn't resumed anywhere."""
    import re

    display = None
    for line in activities.splitlines():
        if m := re.match(r"\s*Display #(\d+)", line):
            display = int(m.group(1))
        elif "ResumedActivity" in line and GAME_PACKAGE in line and display is not None:
            return display
    return None


def game_component(activities: str) -> str | None:
    """The game's activity ("package/class") from ``dumpsys activity activities``, if it's there."""
    import re

    m = re.search(re.escape(GAME_PACKAGE) + r"/[\w.$]+", activities)
    return m.group(0) if m else None


RELAUNCH_WAIT = 30  # seconds for the relaunched game to come up on the main screen
RELAUNCH_LOAD = 25  # then seconds for it to load the village


def relaunch_on_main_display(device: "Device", activities: str, wait: float | None = None,
                             load: float | None = None) -> bool:
    """Close the game and open it again on display 0 (the emulator's main screen). True once it's
    the resumed app there."""
    wait = RELAUNCH_WAIT if wait is None else wait
    load = RELAUNCH_LOAD if load is None else load
    component = game_component(activities)
    if component is None:
        out = device._run("shell", "cmd", "package", "resolve-activity", "--brief", GAME_PACKAGE,
                          check=False).stdout.decode(errors="replace").split()
        component = next((w for w in reversed(out) if w.startswith(GAME_PACKAGE + "/")), None)
    device._run("shell", "am", "force-stop", GAME_PACKAGE, check=False)
    time.sleep(1)
    if component:
        device._run("shell", "am", "start", "--display", "0", "-n", component, check=False)
    else:
        device._run("shell", "monkey", "-p", GAME_PACKAGE, "-c", "android.intent.category.LAUNCHER", "1",
                    check=False)
    end = time.time() + wait
    while time.time() < end:
        time.sleep(2)
        now = device._run("shell", "dumpsys", "activity", "activities", check=False).stdout.decode(errors="replace")
        where = game_display(now)
        if where == 0:
            time.sleep(load)  # the loading screen: let the village come up
            return True
        if where is not None:  # MuMu put it in a window of its own again: waiting won't help
            return False
    return False


def main_display_id(device: "Device") -> str:
    """The screencap id of display 0, after checking the game is on it (taps and zooming only
    reach display 0). If the game is open in a window of its own, it's closed and opened again on
    the main screen; DeviceError if that doesn't work."""
    import re

    activities = device._run("shell", "dumpsys", "activity", "activities", check=False).stdout.decode(errors="replace")
    where = game_display(activities)
    if where not in (None, 0):
        log.warning("the game is open in a window of its own (display %s): reopening it on the main screen", where)
        if relaunch_on_main_display(device, activities):
            where = 0
    if where not in (None, 0):
        raise DeviceError(
            "the game is open in a window of its own (display {}), not on the emulator's main screen, so the "
            "bot can't see or tap it, and reopening it there didn't work. This happens when the emulator's MuMu "
            "setting to keep apps alive in the background is on (app_keptlive in its customer_config.json): turn "
            "it off in that emulator's MuMu settings, restart the emulator, then open the game from its home "
            "screen.".format(where))
    ids = device._run("shell", "dumpsys", "SurfaceFlinger", "--display-id", check=False).stdout.decode(errors="replace")
    m = re.search(r"Display (\d+) \(HWC display 0\)", ids) or re.search(r"Display (\d+)", ids)
    if not m:
        raise DeviceError("the emulator has several displays and their ids can't be read")
    return m.group(1)


def _touchscreen(device: "Device") -> tuple[str, int, int] | None:
    """(event device, x max, y max) of the multi-touch screen, from ``getevent -p``."""
    import re

    out = device._run("shell", "getevent", "-p", check=False).stdout.decode(errors="replace")
    for block in out.split("add device")[1:]:
        if "0035" not in block or "0036" not in block:  # ABS_MT_POSITION_X / _Y
            continue
        path = block.split(":")[1].split()[0]
        xm = re.search(r"0035\s*:.*?max (\d+)", block)
        ym = re.search(r"0036\s*:.*?max (\d+)", block)
        if xm and ym:
            return path, int(xm.group(1)), int(ym.group(1))
    return None


def pinch_out(device: "Device", rounds: int = 1) -> bool:
    """Zoom the game camera out with a two-finger pinch, sent as raw multi-touch events (``adb
    input`` has no multi-touch). The fingers move along the screen's width through its middle,
    clear of the tray. False if the touchscreen can't be found."""
    found = getattr(device, "_touch", None) or _touchscreen(device)
    if not found:
        return False
    device._touch = found
    path, xmax, ymax = found
    shot = device.screenshot()
    h, w = shot.shape[:2]
    # Touch axes are the screen's, rotated when the panel is portrait and the game landscape:
    # then the screen's width runs along the touch Y axis.
    along_y = (xmax > ymax) != (w > h)
    cx, cy = xmax / 2, ymax / 2
    span = (ymax if along_y else xmax) / 2

    def ev(t, c, v):
        return f"sendevent {path} {t} {c} {v}"

    def fingers(off, first=False):
        out = []
        for slot, sign in enumerate((-1, 1)):
            x, y = (cx, cy + sign * off) if along_y else (cx + sign * off, cy)
            out.append(ev(3, 47, slot))  # ABS_MT_SLOT
            if first:
                out.append(ev(3, 57, 300 + slot))  # ABS_MT_TRACKING_ID
            out += [ev(3, 53, int(x)), ev(3, 54, int(y))]
        if first:
            out.append(ev(1, 330, 1))  # BTN_TOUCH
        return out + [ev(0, 0, 0)]

    for _ in range(rounds):
        cmds = []
        for k in range(12):
            t = k / 11
            cmds += fingers(span * (0.55 * (1 - t) + 0.08 * t), first=(k == 0))
        cmds += [ev(3, 47, 0), ev(3, 57, 4294967295), ev(3, 47, 1), ev(3, 57, 4294967295), ev(1, 330, 0), ev(0, 0, 0)]
        device._run("shell", " ; ".join(cmds), check=False)
        time.sleep(1.0)
    return True


class ImageDevice:
    """Stands in for a device in --dry-run: always shows the same screenshot, ignores input."""

    def __init__(self, path: str | Path):
        from .frames import load_frame

        self.frame = load_frame(path)

    def screenshot(self) -> np.ndarray:
        return self.frame.copy()

    def tap(self, x: float, y: float) -> None:
        pass

    def drag(self, x1: float, y1: float, x2: float, y2: float, ms: int = 700) -> None:
        pass

    def drag_path(self, points, step: float = 0.15) -> None:
        pass
