"""MuMu's screen/touch library (basebot/mumu_ipc.py) as used by Device, with a stand-in for the
library: the same pauses as over adb, no adb commands while it works, adb again when it fails."""

import numpy as np
import pytest

from basebot import device as devmod
from basebot import mumu_ipc
from basebot.device import Device, DeviceError


class FakeIPC:
    def __init__(self, touch_map="same", fail_on=None):
        self.touch_map, self.fail_on, self.events = touch_map, fail_on, []
        self.handle = 1

    def _maybe_fail(self, what):
        if self.fail_on == what or (self.fail_on == "second_down" and what == "down" and
                                    sum(e[0] == "down" for e in self.events) == 1):
            raise mumu_ipc.IPCError("boom")

    def screenshot(self):
        self._maybe_fail("shot")
        return np.full((4, 6, 3), 7, np.uint8)

    def down(self, x, y):
        self._maybe_fail("down")
        self.events.append(("down", round(x), round(y)))

    def up(self):
        self.events.append(("up",))


def make(monkeypatch, ipc, index=0):
    mumu_ipc._broken.clear()
    monkeypatch.setattr(mumu_ipc, "connect", lambda i: ipc)
    forgotten = []
    monkeypatch.setattr(mumu_ipc, "forget", lambda i: forgotten.append(i))
    monkeypatch.setattr(devmod.time, "sleep", lambda s: None)
    d = Device.__new__(Device)
    d.settle, d.press, d.hold = 0.35, 0.2, 0.2
    d._ipc_index, d._ipc_off = index, False
    d._raw, d._display = True, []
    shell = []
    d._sh = lambda cmd, timeout=30: shell.append(cmd) or ""
    d._screencap = lambda *a: b""
    return d, shell, forgotten


def test_instance_numbers():
    assert mumu_ipc.instance_index("mumu:2") == 2
    assert mumu_ipc.instance_index("127.0.0.1:16384") == 0 and mumu_ipc.instance_index("127.0.0.1:16416") == 1
    for other in ("127.0.0.1:5555", "emulator-5554", "", None, "127.0.0.1:16390"):
        assert mumu_ipc.instance_index(other) is None


def test_drops_and_taps_go_through_the_library(monkeypatch):
    ipc = FakeIPC()
    d, shell, _ = make(monkeypatch, ipc)
    assert d.screenshot().shape == (4, 6, 3)
    d.drag_tap([(10, 10), (50, 50), (60, 60)], 0.12, (5, 5))
    assert ipc.events == [("down", 10, 10), ("down", 50, 50), ("down", 60, 60), ("up",), ("down", 5, 5), ("up",)]
    d.tap(3, 4)
    d.drag_path([(1, 1), (9, 9)])
    d.drag(0, 0, 100, 0, ms=160)
    assert not shell  # not one adb command
    assert ipc.events[-1] == ("up",) and ("down", 100, 0) in ipc.events


def test_touches_wait_for_the_check(monkeypatch):
    ipc = FakeIPC(touch_map=None)  # `mumu_ipc check` hasn't found which way touches run yet
    d, shell, _ = make(monkeypatch, ipc)
    d.screenshot()  # screenshots already go through the library
    d.tap(3, 4)
    assert shell == ["input tap 3 4"] and not ipc.events


def test_falls_back_to_adb_when_the_library_fails(monkeypatch):
    ipc = FakeIPC(fail_on="down")
    d, shell, forgotten = make(monkeypatch, ipc)
    d.tap(3, 4)  # failed before pressing: the same tap over adb
    assert shell == ["input tap 3 4"] and forgotten == [0] and d._ipc_off
    d.drag_tap([(1, 1), (2, 2)], 0.1, (5, 5))
    assert shell[-1].startswith("input motionevent DOWN 1 1")  # adb from now on

    ipc = FakeIPC(fail_on="second_down")  # failed half way through a drag: never done twice
    d, shell, forgotten = make(monkeypatch, ipc)
    with pytest.raises(DeviceError, match="half way"):
        d.drag_path([(1, 1), (2, 2), (3, 3)])
    assert ipc.events[-1] == ("up",) and not shell and forgotten == [0]


def test_a_broken_instance_stays_on_adb():
    mumu_ipc._broken.clear()
    mumu_ipc._broken.add(5)
    with pytest.raises(mumu_ipc.IPCError):
        mumu_ipc.connect(5)
    mumu_ipc._broken.clear()


def test_a_quick_slide_stops_before_letting_go(monkeypatch):
    ipc = FakeIPC()
    d, shell, _ = make(monkeypatch, ipc)
    slept = []
    monkeypatch.setattr(devmod.time, "sleep", slept.append)
    assert d.slide(1300, 1000, 300, 1000) is True and shell == []
    assert ipc.events[0] == ("down", 1300, 1000) and ipc.events[-2:] == [("down", 300, 1000), ("up",)]
    assert slept[-2] == devmod.SLIDE_HOLD  # held still, or the tray is flung on
    assert (d.press, d.hold) == (0.2, 0.2)  # the pauses for drops are as they were


def test_no_quick_slide_over_adb(monkeypatch):
    d, shell, _ = make(monkeypatch, FakeIPC(touch_map=None))
    assert d.slide(1300, 1000, 300, 1000) is False and shell == []
