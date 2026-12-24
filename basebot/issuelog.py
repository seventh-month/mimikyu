"""What went wrong, kept so it can be fixed: the bot's log on disk, and members' reports.

* ``data/logs/bot.log``: everything the console shows.
* ``data/logs/errors.jsonl``: warnings and errors only, one JSON object a line, with the traceback
  and (for builds, saves and scans) who it happened to and where. ``/issues`` reads this.
* ``data/reports/reports.json``: what members sent with ``/report``, their screenshots beside it.

The logs roll over at a set size, so they can't fill the disk. A failed share is also recorded in
data/emulator_issues (remote_build.py), with a screenshot of the emulator.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

log = logging.getLogger(__name__)

LOGS_DIR = Path("data/logs")
REPORTS_DIR = Path("data/reports")
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
MAX_BYTES = 5 * 1024 * 1024  # a log file rolls over at this size...
BACKUPS = 4  # ...and this many older ones are kept
MAX_REPORT = 1500  # characters
REPORTS_PER_HOUR = 5  # a member: each one is a DM to the owner


class _Hiding(logging.Formatter):
    """A formatter that never writes the bot's own keys, whatever an error message quotes."""

    def __init__(self, fmt: str | None = None, secrets=()):
        super().__init__(fmt)
        self.secrets = [s for s in secrets if s]

    def hide(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "[hidden]")
        return text

    def format(self, record: logging.LogRecord) -> str:
        return self.hide(super().format(record))


class _JsonLines(_Hiding):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": record.created, "level": record.levelname, "logger": record.name,
                 "what": self.hide(record.getMessage())}
        if record.exc_info and record.exc_info[1] is not None:
            e = record.exc_info[1]
            entry["error_type"], entry["error"] = type(e).__name__, self.hide(str(e))
            entry["traceback"] = self.hide(self.formatException(record.exc_info))
        ctx = getattr(record, "ctx", None)
        if ctx:
            entry["where"] = {k: self.hide(v) if isinstance(v, str) else v for k, v in ctx.items()}
        return json.dumps(entry, default=str)


def start(folder: str | Path = LOGS_DIR, secrets=()) -> bool:
    """Keep the log in ``folder`` as well as on the console. False (and the bot runs on without)
    if it can't be written there."""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        everything = RotatingFileHandler(folder / "bot.log", maxBytes=MAX_BYTES, backupCount=BACKUPS,
                                         encoding="utf-8")
        errors = RotatingFileHandler(folder / "errors.jsonl", maxBytes=MAX_BYTES, backupCount=BACKUPS,
                                     encoding="utf-8")
    except OSError as e:
        log.warning("couldn't open the log files in %s: %s", folder, e)
        return False
    everything.setFormatter(_Hiding(FORMAT, secrets))
    errors.setFormatter(_JsonLines(secrets=secrets))
    errors.setLevel(logging.WARNING)
    for h in (everything, errors):
        logging.getLogger().addHandler(h)

    def crashed(kind, error, tb) -> None:
        if not issubclass(kind, KeyboardInterrupt):
            log.critical("the bot stopped on an error", exc_info=(kind, error, tb))
        else:
            sys.__excepthook__(kind, error, tb)

    def thread_crashed(args) -> None:
        if args.exc_value is not None and not isinstance(args.exc_value, SystemExit):
            log.error("a background thread stopped on an error",
                      exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = crashed
    threading.excepthook = thread_crashed
    return True


def read_errors(folder: str | Path = LOGS_DIR, days: float = 7, now: float | None = None) -> list[dict]:
    """The logged warnings and errors of the last ``days`` days, oldest first."""
    since = (time.time() if now is None else now) - days * 86400
    out = []
    for f in Path(folder).glob("errors.jsonl*"):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:  # a line cut short by a crash is skipped
                e = json.loads(line)
                if float(e["time"]) >= since:
                    out.append(e)
            except (ValueError, KeyError, TypeError):
                continue
    return sorted(out, key=lambda e: e["time"])


@dataclass
class Problem:
    """The same error, however often it happened."""
    last: dict  # its latest entry
    count: int = 0

    @property
    def is_error(self) -> bool:
        return self.last.get("level") != "WARNING"


def _same(entry: dict) -> tuple:
    text = f"{entry.get('what', '')} {entry.get('error', '')}"
    return entry.get("level"), entry.get("error_type"), re.sub(r"\d+", "#", text)  # IDs and counts differ


def group(entries: list[dict]) -> list[Problem]:
    """One Problem per kind of error: errors before warnings, latest first."""
    found: dict[tuple, Problem] = {}
    for e in entries:
        p = found.setdefault(_same(e), Problem(e))
        p.last, p.count = e, p.count + 1
    return sorted(found.values(), key=lambda p: (p.is_error, p.last["time"]), reverse=True)


def when(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def error_file(problems: list[Problem]) -> str:
    """Every problem in full (the latest time it happened), as a text file to work from."""
    parts = []
    for p in problems:
        e = p.last
        lines = [f"=== {e.get('level')} x{p.count}, last {when(e['time'])} ({e.get('logger')})", str(e.get("what"))]
        lines += [f"{k}: {v}" for k, v in (e.get("where") or {}).items()]
        if e.get("traceback"):
            lines.append(e["traceback"])
        elif e.get("error"):
            lines.append(f"{e.get('error_type')}: {e['error']}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


# ---- what members report ------------------------------------------------------------

@dataclass
class Reports:
    """Members' reports, kept in ``folder``/reports.json (None: in memory only). Numbered from 1;
    never deleted."""
    folder: Path | None = REPORTS_DIR
    items: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.folder is None:
            return
        self.folder = Path(self.folder)
        f = self.folder / "reports.json"
        if not f.exists():
            return
        try:
            got = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(got, list) or not all(isinstance(r, dict) and "number" in r for r in got):
                raise ValueError("not a list of reports")
            self.items = got
        except (OSError, ValueError) as e:  # set aside rather than written over
            log.error("couldn't read %s (%s): starting a new one, the old one is kept beside it", f, e)
            try:
                f.replace(f.with_name(f"reports-unreadable-{int(time.time())}.json"))
            except OSError:
                pass

    def _save(self) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        f = self.folder / "reports.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, indent=1, default=str), encoding="utf-8")
        tmp.replace(f)

    def too_many(self, user_id: int, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return sum(r.get("member_id") == user_id and r.get("time", 0) > now - 3600
                   for r in self.items) >= REPORTS_PER_HOUR

    def add(self, text: str, context: dict, picture: bytes | None = None, ext: str = ".png",
            now: float | None = None) -> dict:
        """Keep a report; returns it. OSError if it couldn't be written."""
        number = max((r["number"] for r in self.items), default=0) + 1
        report = {"number": number, "time": time.time() if now is None else now, "text": text[:MAX_REPORT],
                  **context, "done": None}
        if picture and self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            shot = self.folder / f"report-{number}{ext}"
            shot.write_bytes(picture)
            report["screenshot"] = str(shot)
        self.items.append(report)
        try:
            self._save()
        except OSError:
            self.items.remove(report)
            raise
        return report

    def open(self) -> list[dict]:
        """Reports nobody has marked as done, newest first."""
        return [r for r in reversed(self.items) if not r.get("done")]

    def finish(self, number: int, by: str = "") -> dict | None:
        """Mark a report as dealt with. None if there's no open one with that number."""
        r = next((r for r in self.open() if r["number"] == number), None)
        if r is not None:
            r["done"] = {"time": time.time(), "by": by}
            self._save()
        return r
