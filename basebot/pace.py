"""Every pause a build makes, in one place.

The main build (buildings and walls) uses the quick pauses; the fill (traps and leftovers
into free space) always uses the old, slower ones: at the quick pace it missed traps and
dropped leftover walls onto walls already down (trial, 2026-12-22).

``BUILD_PACE=safe`` in .env brings back the slower pauses used before MuMu's own library
(basebot/mumu_ipc.py) took over screenshots and touches. ``BUILD_PACE_<NAME>=<seconds>``
overrides one pause of the main build, e.g. ``BUILD_PACE_PRESS=0.2``, to tune without touching
the code; ``BUILD_FILL_PACE_<NAME>`` does the same for the fill. The build log says which ones
a build ran with (``trial_lines``).

The game ignores drags it thinks are too short or too fast, so ``press``, ``hold`` and
``drop_step`` are the ones to raise first if pieces stop landing.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager

from dotenv import load_dotenv

load_dotenv()  # read before the bot loads its config, which happens after the imports

# The pauses as they were up to 2026-12-22, over adb.
SAFE = {
    "settle": 0.35,       # after an input, for the game to redraw
    "press": 0.2,         # after pressing, before moving: so the game sees a grab, not a tap
    "hold": 0.2,          # at the end of a drag, before letting go
    "gap": 0.1,           # between letting go of a drop and the tap that deselects it
    "drop_step": 0.12,    # between the finger's moves when dragging a card onto the village
    "still": 0.25,        # between screenshots while waiting for the tray to stop sliding
    "select": 0.25,       # after tapping a wall, for its arrows to show
    "tray": 0.4,          # after sliding the tray
    "pan": 0.6,           # after moving the view
    "popup": 0.5,         # after closing a popup
    "remove_look": 0.4,   # between looks for the Remove button
    "remove": 0.6,        # after pressing Remove
}

# Shorter, now a screenshot takes ~12 ms and a touch no adb round trip.
FAST = {
    "settle": 0.22,
    "press": 0.15,
    "hold": 0.12,
    "gap": 0.06,
    "drop_step": 0.08,
    "still": 0.12,
    "select": 0.15,
    "tray": 0.3,
    "pan": 0.4,
    "popup": 0.35,
    "remove_look": 0.25,
    "remove": 0.4,
}


MAIN_VAR, FILL_VAR = "BUILD_PACE_", "BUILD_FILL_PACE_"  # + a pause's name: overrides it


def usual() -> dict[str, float]:
    """The main build's pauses with none overridden."""
    return SAFE if os.getenv("BUILD_PACE", "fast").strip().lower() == "safe" else FAST


def _overridden(base: dict[str, float], var: str) -> dict[str, float]:
    out = dict(base)
    for name in out:
        raw = os.getenv(var + name.upper())
        if raw:
            try:
                out[name] = max(0.0, float(raw))
            except ValueError:
                pass
    return out


def load() -> dict[str, float]:
    return _overridden(usual(), MAIN_VAR)


def load_fill() -> dict[str, float]:
    return _overridden(SAFE, FILL_VAR)


FILL = load_fill()


class _Pace(dict):
    """The pauses, with FILL's in their place for a build that's inside ``slow``. Each account
    builds in a thread of its own, so one account's fill never changes another's pauses."""

    def __init__(self, *args):
        super().__init__(*args)
        self._mine = threading.local()

    @property
    def slowed(self) -> bool:
        """Is this thread's build inside ``slow``?"""
        return getattr(self._mine, "slow", False)

    @slowed.setter
    def slowed(self, on: bool) -> None:
        self._mine.slow = on

    def __getitem__(self, name: str) -> float:
        return FILL[name] if self.slowed else super().__getitem__(name)


PACE = _Pace(load())


def trial_lines() -> list[str]:
    """Log lines for the pauses that aren't the usual ones, in the phase this thread's build is in
    (the main build, or the fill inside ``slow``), and for settings that do nothing: a build that
    tries out a shorter pause has to show that it did."""
    fill = PACE.slowed
    base, var = (SAFE, FILL_VAR) if fill else (usual(), MAIN_VAR)
    changed = [f"{k} {PACE[k]:g} s (usually {base[k]:g})" for k in base if PACE[k] != base[k]]
    out = [f"--- pauses on trial ({'fill' if fill else 'build'}): {', '.join(changed)}"] if changed else []
    for key, raw in sorted(os.environ.items()):
        name = key[len(var):].lower()
        if not key.startswith(var) or not raw.strip():
            continue
        try:
            float(raw)
            if name not in base:
                out.append(f"  {key} does nothing: there's no such pause")
        except ValueError:
            out.append(f"  {key} does nothing: it isn't a number of seconds")
    return out


def quick_slides() -> bool:
    """Slide the tray quickly (see AutoBuilder.slide_tray)? Not with ``BUILD_PACE=safe``, nor
    with ``BUILD_QUICK_SLIDES=0``."""
    return (os.getenv("BUILD_PACE", "fast").strip().lower() != "safe"
            and (os.getenv("BUILD_QUICK_SLIDES") or "1").strip() != "0")


@contextmanager
def slow(device=None, builder=None):
    """The old pauses (FILL: SAFE, unless overridden) for as long as this lasts, then back to
    what they were: for the fill, in this thread only. ``device`` gets its settle/press/hold/gap
    set too, ``builder`` its select_pause."""
    was = PACE.slowed
    attrs = {"settle": "settle", "press": "press", "hold": "hold", "gap": "gap"}
    dev_saved = {a: getattr(device, a) for a in attrs if device is not None and hasattr(device, a)}
    sel_saved = getattr(builder, "select_pause", None)
    PACE.slowed = True
    for a in dev_saved:
        setattr(device, a, FILL[attrs[a]])
    if sel_saved:  # a test may have switched it off (0): leave it off
        builder.select_pause = FILL["select"]
    try:
        yield
    finally:
        PACE.slowed = was
        for a, v in dev_saved.items():
            setattr(device, a, v)
        if sel_saved:
            builder.select_pause = sel_saved
