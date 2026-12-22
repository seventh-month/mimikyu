"""The build queue: build requests waiting for a game account (emulator), and how long each
will wait.

Replay scans (/replay) wait here too when every account is busy, but ahead of the builds: a
replay only takes a minute or two, so it's done between one build and the next. Builds started
from such a scan join at the back like any other.

When every account a request may use is busy, the bot puts it here instead of turning it
away. Whenever an account frees up, the first request waiting for it gets it (see
``bot.pump_queue``) and its build starts by itself. Nothing here touches Discord or the
emulators, so it can be tested on its own; services are only used as dictionary keys.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

# Rough timings, from real builds: each piece takes about this long to place, and getting the
# game ready (Layout Editor, Remove All, lining up the view) takes about this long. Walls laid
# in runs (since 2026-12-21) brought a ~437-piece base from ~17 min to ~10-12 min before the fill.
SECONDS_PER_PIECE = 2.0
SETUP_SECONDS = 90
FILL_MINUTES = 7  # the fill (traps and leftovers into free space) after the layout itself
SHARE_SECONDS = 60  # saving and sharing straight after the build
# An account busy with something other than a build (setting up, saving or sharing).
BUSY_SECONDS = 120
REPLAY_SECONDS = 90  # opening a replay, pausing it and screenshotting the base


def job_seconds(pieces: int, setup: bool = True) -> float:
    """About how long a build of ``pieces`` pieces takes, start to finish."""
    return pieces * SECONDS_PER_PIECE + FILL_MINUTES * 60 + SHARE_SECONDS + (SETUP_SECONDS if setup else 0)


def entry_seconds(e: "Waiting") -> float:
    """About how long a waiting request keeps its account once it gets it."""
    return REPLAY_SECONDS if e.kind == "replay" else job_seconds(e.pieces, setup=True)


@dataclass(eq=False)
class Waiting:
    """One request in the queue."""
    user: int  # Discord user id of whoever asked
    title: str
    pieces: int  # pieces left to place
    targets: list  # the accounts (BuildService) it may run on, in order of preference
    resume: bool = False  # carrying on with a stopped build, rather than a new one
    kind: str = "build"  # build | replay (a /replay scan: goes ahead of the builds)
    joined: float = field(default_factory=time.time)
    future: asyncio.Future | None = None  # set to the reserved account, or None if it left


class BuildQueue:
    def __init__(self):
        self.entries: list[Waiting] = []
        self._lock: asyncio.Lock | None = None

    @property
    def lock(self) -> asyncio.Lock:
        """Held while handing accounts out, so two hand-outs never race."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(list(self.entries))

    def find(self, user: int, kind: str = "build") -> Waiting | None:
        """``user``'s place in the queue for a ``kind`` request, if they have one."""
        return next((e for e in self.entries if e.user == user and e.kind == kind), None)

    def add(self, user: int, title: str, pieces: int, targets: list, resume: bool = False,
            kind: str = "build") -> Waiting:
        """Join the queue: a build at the end, a replay after the other replays but ahead of every
        build. Await ``entry.future`` for the account."""
        entry = Waiting(user, title, pieces, list(targets), resume, kind)
        try:
            entry.future = asyncio.get_running_loop().create_future()
        except RuntimeError:  # no event loop (tests of the bookkeeping alone)
            entry.future = None
        if kind == "replay":
            at = next((i for i, e in enumerate(self.entries) if e.kind != "replay"), len(self.entries))
            self.entries.insert(at, entry)
        else:
            self.entries.append(entry)
        return entry

    def position(self, entry: Waiting) -> int:
        """1 for the front of the queue; 0 once it's no longer waiting."""
        try:
            return self.entries.index(entry) + 1
        except ValueError:
            return 0

    def leave(self, entry: Waiting) -> bool:
        """Take ``entry`` out of the queue (False if it already got an account or left)."""
        if entry not in self.entries:
            return False
        self.entries.remove(entry)
        if entry.future is not None and not entry.future.done():
            entry.future.set_result(None)
        return True

    def wanted(self, svc, kind: str | None = None) -> bool:
        """Someone is waiting who could use ``svc`` (only ``kind`` requests, if given): a new
        request mustn't jump in ahead."""
        return any(svc in e.targets and (kind is None or e.kind == kind) for e in self.entries)

    def first_for(self, svc) -> Waiting | None:
        """The request that gets ``svc`` when it frees up: the first one that may use it."""
        for e in list(self.entries):
            if e.future is not None and e.future.done():  # its task went away
                self.entries.remove(e)
                continue
            if svc in e.targets:
                return e
        return None

    def hand(self, entry: Waiting, svc) -> bool:
        """Give ``entry`` the (already reserved) account ``svc`` and take it out of the queue.
        False if it can't take it any more (left, or its task went away): release ``svc``."""
        if entry in self.entries:
            self.entries.remove(entry)
        if entry.future is None or entry.future.done():
            return False
        entry.future.set_result(svc)
        return True


def plan(free_in: dict, entries: list[Waiting]) -> tuple[dict, dict]:
    """Who goes where, and when.

    ``free_in``: {account: seconds until it's free (0: free now), or None if it can't build
    (offline, game closed)}. Walks the queue in order, giving each request whichever of its
    accounts frees up first, as the bot will.

    Returns ({entry: (account, seconds until it starts)}, with (None, None) for a request none
    of whose accounts can build; and {account: seconds until it's free once the queue ahead of
    a new request has gone through}, the wait for a new build on that account)."""
    free = dict(free_in)
    starts = {}
    for e in entries:
        options = [(free[s], i, s) for i, s in enumerate(e.targets) if free.get(s) is not None]
        if not options:
            starts[e] = (None, None)
            continue
        t, _, s = min(options, key=lambda o: (o[0], o[1]))
        starts[e] = (s, t)
        free[s] = t + entry_seconds(e)
    return starts, free
