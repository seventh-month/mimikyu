"""Fast screenshots and touches on MuMu Player through MuMu's own library
(``external_renderer_ipc.dll``, in MuMu's ``nx_main/sdk`` or ``shell/sdk`` folder), instead of adb.

Over adb, a screenshot copies ~7 MB through ``screencap`` (~0.2 s), and every press, move and
release of a drag is an Android ``input`` command that starts a small Java program on the device.
The library reads MuMu's screen in a few milliseconds and sends touches straight to the
emulator. ``Device`` (basebot/device.py) uses it when it can and falls back to adb when it can't.

Touches: a press at a new point while still pressed is a move; letting go is ``touch_up``.
``python -m basebot.mumu_ipc check`` times it and confirms its screenshots match adb's, then
switches touches on in data/mumu_ipc.json (until then only screenshots use the library).
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROOTS = [r"C:\Program Files\Netease\MuMuPlayer", r"C:\Program Files\Netease\MuMuPlayer-12.0"]
DLL_DIRS = ("nx_main/sdk", "shell/sdk")
GAME_PACKAGE = "com.supercell.clashofclans"
SETTINGS = Path("data/mumu_ipc.json")
FIRST_PORT, PORT_STEP = 16384, 32  # MuMu instance N listens for adb on 16384 + 32 * N

# How a screen point (x, y) on a w x h screen becomes the library's touch point.
TOUCH_MAPS = {
    "same": lambda x, y, w, h: (x, y),
    "swap": lambda x, y, w, h: (y, x),
    "rotate_cw": lambda x, y, w, h: (h - y, x),
    "rotate_ccw": lambda x, y, w, h: (y, w - x),
}


class IPCError(RuntimeError):
    pass


def find_root() -> tuple[str, str] | None:
    """(MuMu's install folder, the library's path), or None if MuMu or the library isn't there."""
    extra = os.getenv("MUMU_PATH", "").strip()
    for root in ([extra] if extra else []) + ROOTS:
        for sub in DLL_DIRS:
            dll = Path(root) / sub / "external_renderer_ipc.dll"
            if dll.exists():
                return root, str(dll)
    return None


def instance_index(serial: str | None) -> int | None:
    """MuMu's instance number for an adb serial: ``mumu:N``, or MuMu's own 127.0.0.1:16384 + 32N."""
    if not serial:
        return None
    s = serial.lower()
    if s.startswith("mumu:"):
        return int(s.split(":", 1)[1]) if s.split(":", 1)[1].isdigit() else None
    m = re.fullmatch(r"(?:127\.0\.0\.1|localhost):(\d+)", s)
    if m:
        port = int(m.group(1))
        if port >= FIRST_PORT and (port - FIRST_PORT) % PORT_STEP == 0:
            return (port - FIRST_PORT) // PORT_STEP
    return None


def load_settings(path: Path = SETTINGS) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class MuMuIPC:
    """One connection to MuMu instance ``index``. Calls are serialised: the library isn't
    made for several at once."""

    _lib = None
    _lib_lock = threading.Lock()

    def __init__(self, index: int, root: str | None = None, dll: str | None = None,
                 touch_map: str | None = None):
        found = (root, dll) if root and dll else find_root()
        if found is None:
            raise IPCError("MuMu's external_renderer_ipc.dll wasn't found")
        self.root, self.dll = found
        self.index = index
        self.lib = self._load(self.dll)
        self.lock = threading.Lock()
        self.handle = self.lib.nemu_connect(self.root, index)
        if not self.handle:
            raise IPCError(f"couldn't connect to MuMu instance {index}")
        display = self.lib.nemu_get_display_id(self.handle, GAME_PACKAGE.encode(), 0)
        self.display = display if display >= 0 else 0
        self.width = self.height = 0
        self._buf = None
        self.touch_map = touch_map  # None: touches aren't trusted yet (see ``check``)
        self.pressed = False

    @classmethod
    def _load(cls, dll: str):
        with cls._lib_lock:
            if cls._lib is None:
                os.add_dll_directory(os.path.dirname(dll))
                lib = ctypes.CDLL(dll)
                c_int, c_uint = ctypes.c_int, ctypes.c_uint
                lib.nemu_connect.argtypes, lib.nemu_connect.restype = [ctypes.c_wchar_p, c_int], c_int
                lib.nemu_disconnect.argtypes, lib.nemu_disconnect.restype = [c_int], None
                lib.nemu_get_display_id.argtypes = [c_int, ctypes.c_char_p, c_int]
                lib.nemu_get_display_id.restype = c_int
                lib.nemu_capture_display.argtypes = [c_int, c_uint, c_int, ctypes.POINTER(c_int),
                                                     ctypes.POINTER(c_int), ctypes.POINTER(ctypes.c_ubyte)]
                lib.nemu_capture_display.restype = c_int
                lib.nemu_input_event_touch_down.argtypes = [c_int, c_int, c_int, c_int]
                lib.nemu_input_event_touch_down.restype = c_int
                lib.nemu_input_event_touch_up.argtypes = [c_int, c_int]
                lib.nemu_input_event_touch_up.restype = c_int
                cls._lib = lib
            return cls._lib

    def close(self) -> None:
        with self.lock:
            if self.handle:
                try:
                    if self.pressed:
                        self.lib.nemu_input_event_touch_up(self.handle, self.display)
                    self.lib.nemu_disconnect(self.handle)
                finally:
                    self.handle = 0

    # ---- screen ------------------------------------------------------------------------
    def screenshot(self) -> np.ndarray:
        """The screen as a BGR array."""
        with self.lock:
            w, h = ctypes.c_int(0), ctypes.c_int(0)
            for _ in range(2):  # twice if the screen changed size since the last one
                if self._buf is None:
                    if self.lib.nemu_capture_display(self.handle, self.display, 0, ctypes.byref(w), ctypes.byref(h),
                                                     None) != 0 or w.value <= 0 or h.value <= 0:
                        raise IPCError("MuMu didn't say how big its screen is")
                    self.width, self.height = w.value, h.value
                    self._buf = (ctypes.c_ubyte * (self.width * self.height * 4))()
                ret = self.lib.nemu_capture_display(self.handle, self.display, len(self._buf), ctypes.byref(w),
                                                    ctypes.byref(h), self._buf)
                if ret != 0:
                    raise IPCError(f"MuMu's screen capture failed ({ret})")
                if (w.value, h.value) == (self.width, self.height):
                    rgba = np.frombuffer(self._buf, np.uint8).reshape(self.height, self.width, 4)
                    return cv2.cvtColor(rgba[::-1], cv2.COLOR_RGBA2BGR)  # MuMu gives it upside down
                self._buf = None
            raise IPCError("MuMu's screen keeps changing size")

    # ---- touches -------------------------------------------------------------------------
    def _point(self, x: float, y: float) -> tuple[int, int]:
        if not self.width:
            self.screenshot()
        tx, ty = TOUCH_MAPS[self.touch_map or "same"](x, y, self.width, self.height)
        return int(round(tx)), int(round(ty))

    def down(self, x: float, y: float) -> None:
        """Press at (x, y) in screen pixels, or move there if already pressed."""
        tx, ty = self._point(x, y)
        with self.lock:
            if self.lib.nemu_input_event_touch_down(self.handle, self.display, tx, ty) != 0:
                raise IPCError("MuMu refused a touch")
            self.pressed = True

    def up(self) -> None:
        with self.lock:
            self.pressed = False
            if self.lib.nemu_input_event_touch_up(self.handle, self.display) != 0:
                raise IPCError("MuMu refused a touch release")


_connections: dict[int, MuMuIPC] = {}
_connections_lock = threading.Lock()
_broken: set[int] = set()  # instances it went wrong on: adb only for them until the bot restarts


def connect(index: int) -> MuMuIPC:
    """The kept-open connection to MuMu instance ``index`` (made on first use)."""
    with _connections_lock:
        if index in _broken:
            raise IPCError(f"MuMu's library already failed on instance {index}")
        ipc = _connections.get(index)
        if ipc is None or not ipc.handle:
            ipc = MuMuIPC(index, touch_map=load_settings().get("touch_map"))
            _connections[index] = ipc
        return ipc


def forget(index: int) -> None:
    """Drop instance ``index``'s connection after an error, and use adb for it from now on."""
    with _connections_lock:
        _broken.add(index)
        ipc = _connections.pop(index, None)
    if ipc is not None:
        try:
            ipc.close()
        except Exception:  # noqa: BLE001 - it's being thrown away
            pass


# ---- checking it on a running emulator -----------------------------------------------------
def check(index: int, serial: str, save: Path = SETTINGS) -> dict:
    """Time a screenshot both ways and check they're the same picture. Touches: MuMu takes plain
    screen coordinates and turns them for its rotated screen itself (checked on MuMuPlayer
    Global 15.0 on 2026-12-22: a tap at a building's screen point selected that building), so
    this saves touch_map "same" unless one is already set."""
    from .device import Device

    ipc = MuMuIPC(index)
    try:
        t = time.perf_counter()
        for _ in range(10):
            frame = ipc.screenshot()
        ipc_ms = (time.perf_counter() - t) * 100
        d = Device(serial)
        d._ipc_off = True
        t = time.perf_counter()
        for _ in range(3):
            adb_frame = d.screenshot()
        adb_ms = (time.perf_counter() - t) * 1000 / 3
        d.close()
        same = adb_frame.shape == frame.shape and float(np.mean(cv2.absdiff(adb_frame, frame))) < 12
        data = load_settings(save)
        data.setdefault("touch_map", "same")
        if same:
            save.parent.mkdir(parents=True, exist_ok=True)
            save.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return {"screen": f"{ipc.width}x{ipc.height}", "ipc_screenshot_ms": round(ipc_ms, 1),
                "adb_screenshot_ms": round(adb_ms, 1), "same_picture": same, "touch_map": data["touch_map"]}
    finally:
        ipc.close()


if __name__ == "__main__":
    import sys

    from .device import mumu_instances

    if len(sys.argv) < 2 or sys.argv[1] != "check":
        print("usage: python -m basebot.mumu_ipc check [instance]")
        sys.exit(2)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    running = mumu_instances()
    if n not in running:
        print(f"MuMu instance {n} isn't running")
        sys.exit(1)
    print(json.dumps(check(n, running[n]), indent=2))
