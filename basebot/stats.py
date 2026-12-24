"""Numbers for ``/stats``: how builds have gone, read from the run folders the build service
writes (``out/builds[/<account>]/<stamp>/``: report.json, summary.txt, filled.json).

Only full builds count (folders with a report.json); ``-finish`` and ``-leftovers`` folders are
counted on their own (how often sharing had to put leftovers down)."""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .catalogue import get_type

FULL_PIECES = 100  # a build with fewer pieces is a test or a top-up, not a base
RECENT_DAYS = 7  # how far back "how long a build takes now" looks
RECENT_MIN = 3  # builds needed in that time, else the newest RECENT_BUILDS
RECENT_BUILDS = 10
MINUTES = re.compile(r"^Built in (\d+) min: (\d+) of (\d+) on target", re.M)
STAMP = re.compile(r"^(\d{8}-\d{6})")


@dataclass
class Stats:
    builds: int = 0
    minutes: list[float] = field(default_factory=list)
    on_target: int = 0  # pieces
    pieces: int = 0
    perfect: int = 0  # builds with every piece on target
    failed: Counter = field(default_factory=Counter)  # type -> pieces failed or not found
    leftover_runs: int = 0  # shares that had to put leftovers down first
    cancelled: int = 0  # build folders without a report (cancelled or crashed)
    newest: float | None = None
    by_account: Counter = field(default_factory=Counter)
    timed: list[tuple[float | None, float, int]] = field(default_factory=list)  # (when, minutes, pieces) a build
    runs: list[dict] = field(default_factory=list)  # every build: at, account, on_target, pieces (dashboard.py)
    stopped: list[float] = field(default_factory=list)  # when each of the ``cancelled`` ones began

    @property
    def average_minutes(self) -> float | None:
        return sum(self.minutes) / len(self.minutes) if self.minutes else None

    def typical_minutes(self, now: float | None = None) -> float | None:
        """How long a full base takes now: the median of the last ``RECENT_DAYS`` days' full-size
        builds (``FULL_PIECES`` pieces or more), or of the last ``RECENT_BUILDS`` of them if there
        were fewer than ``RECENT_MIN`` lately. Builds have got much quicker, so the all-time average
        (old slow builds, tiny test builds) says far more than a build takes today."""
        now = time.time() if now is None else now
        full = sorted(((w or 0.0, m) for w, m, n in self.timed if n >= FULL_PIECES), key=lambda t: t[0])
        recent = [m for w, m in full if w >= now - RECENT_DAYS * 86400]
        if len(recent) < RECENT_MIN:
            recent = [m for _, m in full[-RECENT_BUILDS:]]
        return statistics.median(recent) if recent else None

    @property
    def on_target_share(self) -> float | None:
        return self.on_target / self.pieces if self.pieces else None


def _when(name: str) -> float | None:
    m = STAMP.match(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").timestamp()
    except ValueError:
        return None


def _runs(root: Path):
    """(account, run folder) for every run under ``root`` (one level of account folders)."""
    if not root.exists():
        return
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if STAMP.match(d.name):
            yield "", d
        else:  # an account's folder
            for r in sorted(d.iterdir()):
                if r.is_dir() and STAMP.match(r.name):
                    yield d.name, r


def collect(roots, days: int | None = None, now: float | None = None) -> Stats:
    """Add up the runs under ``roots`` (paths), the last ``days`` days only if given."""
    now = time.time() if now is None else now
    since = now - days * 86400 if days else None
    st = Stats()
    for root in roots:
        for account, run in _runs(Path(root)):
            when = _when(run.name)
            if since is not None and (when is None or when < since):
                continue
            if run.name.endswith("-leftovers"):
                st.leftover_runs += 1
                continue
            if run.name.endswith("-finish"):
                continue
            report = run / "report.json"
            if not report.exists():
                if (run / "layout.json").exists():
                    st.cancelled += 1
                    if when is not None:
                        st.stopped.append(when)
                continue
            try:
                steps = json.loads(report.read_text(encoding="utf-8")).get("steps", [])
            except (OSError, ValueError):
                continue
            st.builds += 1
            st.by_account[account or "-"] += 1
            if when is not None:
                st.newest = max(st.newest or when, when)
            good = sum(1 for s in steps if s.get("status") in ("placed", "corrected"))
            st.on_target += good
            st.pieces += len(steps)
            st.perfect += good == len(steps)
            if when is not None:
                st.runs.append({"at": when, "account": account, "on_target": good, "pieces": len(steps)})
            for s in steps:
                if s.get("status") in ("failed", "not_found"):
                    st.failed[s.get("type", "?")] += 1
            try:
                m = MINUTES.search((run / "summary.txt").read_text(encoding="utf-8"))
            except OSError:
                m = None
            if m:
                st.minutes.append(float(m.group(1)))
                st.timed.append((when, float(m.group(1)), len(steps)))
    return st


def lines(st: Stats, top: int = 6) -> list[tuple[str, str]]:
    """(field name, value) pairs for the /stats card."""
    if not st.builds:
        return [("Builds", "None yet.")]
    avg = st.average_minutes
    share = st.on_target_share
    out = [
        ("Builds", f"**{st.builds}** ({st.perfect} perfect)"
                   + (f", {st.cancelled} stopped early" if st.cancelled else "")),
        ("Average time", f"**{avg:.0f} min**" if avg is not None else "unknown"),
        ("Full base now", f"**{now:.0f} min** (median of recent full builds)"
         if (now := st.typical_minutes()) is not None else "no full builds yet"),
        ("On target", f"**{share * 100:.1f}%** of {st.pieces} pieces" if share is not None else "unknown"),
    ]
    if st.failed:
        out.append(("Most missed", "\n".join(
            f"{get_type(k).name}: {n}" for k, n in st.failed.most_common(top))))
    out.append(("Leftovers at save", f"{st.leftover_runs} share(s) had to put leftovers down first"))
    if len(st.by_account) > 1:
        out.append(("By account", ", ".join(f"{k}: {n}" for k, n in st.by_account.most_common())))
    return out
