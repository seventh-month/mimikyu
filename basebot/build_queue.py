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
import itertools
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

# Rough timings, from the six full builds of 2026-12-21 23:25 to 2026-12-24 (walls laid in runs): 1.0-1.5 s
# a piece and 2.7-3.8 min for the fill ("--- timing" in each build.log), and mostly 20-55 s to save and
# share. They lean a little long: better done early than late. Builds got quicker or slower? Change them here.
SECONDS_PER_PIECE = 1.3
SETUP_SECONDS = 90  # getting the game ready (Layout Editor, Remove All, lining up the view); a guess
FILL_MINUTES = 4  # the fill (traps and leftovers into free space) after the layout itself
FILL_PIECES = 54  # what a fill puts down: traps, Hidden Teslas and leftovers (49-63 in those builds)
SHARE_SECONDS = 30  # saving and sharing straight after the build
# An account busy with something other than a build (setting up, saving or sharing).
BUSY_SECONDS = 120
REPLAY_SECONDS = 90  # opening a replay, pausing it and screenshotting the base


def job_seconds(pieces: int, setup: bool = True) -> float:
    """About how long a build of ``pieces`` pieces takes, start to finish."""
    return pieces * SECONDS_PER_PIECE + FILL_MINUTES * 60 + SHARE_SECONDS + (SETUP_SECONDS if setup else 0)


def entry_seconds(e: "Waiting") -> float:
    """About how long a waiting request keeps its account once it gets it."""
    return REPLAY_SECONDS if e.kind == "replay" else job_seconds(e.pieces, setup=True)


_seq = itertools.count(1)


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
    seq: int = field(default_factory=lambda: next(_seq))  # names it in its Leave queue button
    dropped: str = ""  # why the bot took it out of the queue (e.g. its accounts are out of use)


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

    def get(self, user: int, seq: int) -> Waiting | None:
        """``user``'s entry number ``seq``, if it's still waiting."""
        return next((e for e in self.entries if e.user == user and e.seq == seq), None)

    def drop(self, entry: Waiting, why: str) -> bool:
        """The bot takes ``entry`` out of the queue (its wait ends with no account); ``why`` is
        kept on it for the message."""
        entry.dropped = why
        return self.leave(entry)

    def stuck(self) -> list[Waiting]:
        """Entries none of whose accounts can ever take them as things stand: every one is out
        of use (flagged after a failed share) and nobody is using it."""
        return [e for e in self.entries if e.targets and all(getattr(s, "issue", None) is not None
                                                             and not getattr(s, "busy", False) for s in e.targets)]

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


class BuildLedger:
    """What the bot must remember about builds across a restart, kept in one JSON file
    (``path=None``: in memory only, as in tests):

    * ``pending``: builds paid for (a token taken, or covered by the scan's token) that haven't
      started yet: waiting in the queue, or getting the game ready. A restart loses those, so
      their tokens are given back on startup.
    * ``running``: the progress card of each account's running build, so a restart can say the
      build stopped (``/resume`` carries on) instead of leaving it on "building".
    * ``tickets``: paid scans that haven't been built yet (ticket id -> who paid). Their token isn't
      in the balance any more, so forgetting them would lose it.
    * ``payers``: account -> who paid a token for the build in its slot 3 (and where they asked for
      it), until it's saved: given back if the game loses that build in a crash.
    * ``started_by``: account -> who started its newest build (who may cancel, resume and share it).
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.pending: dict[str, dict] = {}
        self.running: dict[str, dict] = {}
        self.started_by: dict[str, int] = {}
        self.tickets: dict[str, int] = {}
        self.payers: dict[str, dict] = {}
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.pending = {str(k): dict(v) for k, v in raw.get("pending", {}).items()}
                self.running = {str(k): dict(v) for k, v in raw.get("running", {}).items()}
                self.started_by = {str(k): int(v) for k, v in raw.get("started_by", {}).items()}
                self.tickets = {str(k): int(v) for k, v in raw.get("tickets", {}).items()}
                self.payers = {str(k): dict(v) for k, v in raw.get("payers", {}).items()}
            except (ValueError, TypeError, AttributeError, OSError):
                pass  # an unreadable file only loses what it remembered; never stop the bot over it

    def paid(self, user: int, title: str = "", channel: int | None = None, ticket: str = "") -> str:
        """A build paid for and not started yet. Returns its key (for ``started`` / ``settled``).
        ``ticket``: the id of the scan's ticket that paid for it, if one did. That's forgotten in the
        same write, so a restart gives the token back once, here, and never as an unbuilt scan too."""
        self.tickets.pop(ticket, None)
        key = f"{int(time.time() * 1000)}-{user}-{next(_seq)}"
        self.pending[key] = {"user": user, "title": title, "channel": channel, "ticket": ticket,
                             "at": time.time()}
        self._save()
        return key

    def settled(self, key: str) -> None:
        """It started (the token is used), or its token was given back: nothing to refund."""
        if key and self.pending.pop(key, None) is not None:
            self._save()

    def note_tickets(self, *tickets) -> None:
        """Remember those of ``tickets`` that are paid and not built, and forget the others, in one write."""
        before = dict(self.tickets)
        for t in tickets:
            if t.paid and not t.built:
                self.tickets[t.id] = t.user
            else:
                self.tickets.pop(t.id, None)
        if self.tickets != before:
            self._save()

    def forget_ticket(self, id_: str) -> None:
        """A paid scan whose buttons stopped working before it was built: its token is used up."""
        if self.tickets.pop(id_, None) is not None:
            self._save()

    def take_pending(self) -> list[dict]:
        """Every build paid for and never started (and forget them): refund these on startup."""
        out = list(self.pending.values())
        if out:
            self.pending.clear()
            self._save()
        return out

    def run(self, account: str, user: int, channel: int | None, message: int | None, title: str) -> None:
        self.running[account] = {"user": user, "channel": channel, "message": message, "title": title}
        self._save()

    def ran(self, account: str) -> None:
        if self.running.pop(account, None) is not None:
            self._save()

    def take_running(self) -> dict[str, dict]:
        out = dict(self.running)
        if out:
            self.running.clear()
            self._save()
        return out

    def starter(self, account: str, user: int) -> None:
        if self.started_by.get(account) != user:
            self.started_by[account] = user
            self._save()

    def payer(self, account: str, user: int | None, channel: int | None = None) -> None:
        """A new build started on ``account``: who paid for it (None: nobody had to)."""
        if user is None:
            self.take_payer(account)
        else:
            self.payers[account] = {"user": user, "channel": channel}
            self._save()

    def take_payer(self, account: str) -> dict | None:
        """Who paid for ``account``'s build, and forget it: its token is given back now, or was used."""
        got = self.payers.pop(account, None)
        if got is not None:
            self._save()
        return got

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"pending": self.pending, "running": self.running,
                                       "started_by": self.started_by, "tickets": self.tickets,
                                       "payers": self.payers}, indent=1),
                           encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass
