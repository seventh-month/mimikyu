"""The scans whose buttons still work, kept on disk so a restart doesn't break them.

Each /scan reply has buttons (Build it, Rescan, Edit, layout.json) that work until nobody has
pressed one for ``BUTTON_SECONDS``. What they need (the layout, the title, the pictures, who may
press them, the token's ticket) is kept here meanwhile, in a small SQLite file
(``data/scans.db``), and deleted when the buttons are greyed out. An uploaded screenshot is kept as its Discord
link; only one the bot took itself (a replay) is kept whole. Nothing here touches Discord.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from .layout import Layout

log = logging.getLogger("basebot")

DEFAULT_PATH = Path("data/scans.db")
BUTTON_SECONDS = 6 * 3600  # how long a scan's buttons work after they were last used


@dataclass
class Shot:
    """One picture of a scan: an upload (``url``) or one the bot took (``data``)."""
    filename: str
    size: int = 0
    url: str = ""
    data: bytes | None = None


@dataclass
class KeptScan:
    id: str  # names its buttons
    channel: int
    message: int  # the reply the buttons are under
    owner: int | None
    title: str
    ticket: str  # the id of its Ticket
    shots: list[Shot] = field(default_factory=list)
    layout: Layout | None = None  # None: the scan failed (only Rescan)
    link: str | None = None  # the saved layout's link, if the base was built before
    building: bool = False  # Build it was used
    used_at: float = field(default_factory=time.time)
    base: Layout | None = None  # the ticket's: what a rescan must be of (also under a rescan that failed)


class ScanStore:
    """``path=None`` keeps it in memory only (tests). Whatever goes wrong with the file is logged
    and never raised: losing it only means old buttons stop working after a restart."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        try:
            self.db = self._open(path)
        except (sqlite3.Error, OSError) as e:
            log.error("can't use %s (%s): scan buttons won't work after a restart", path, e)
            self.db = self._open(None)

    @staticmethod
    def _open(path: str | Path | None) -> sqlite3.Connection:
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(path) if path is not None else ":memory:", check_same_thread=False)
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                channel INTEGER NOT NULL,
                message INTEGER NOT NULL,
                owner INTEGER,
                title TEXT NOT NULL,
                ticket TEXT NOT NULL,
                shots TEXT NOT NULL,
                layout_json TEXT,
                link TEXT,
                building INTEGER NOT NULL DEFAULT 0,
                used_at REAL NOT NULL,
                base_json TEXT)""")
            if "base_json" not in {row[1] for row in db.execute("PRAGMA table_info(scans)")}:  # an older file
                db.execute("ALTER TABLE scans ADD COLUMN base_json TEXT")
            db.execute("CREATE TABLE IF NOT EXISTS pictures (scan TEXT, n INTEGER, data BLOB, PRIMARY KEY (scan, n))")
        return db

    def _write(self, *statements: tuple[str, tuple]) -> None:
        try:
            with self.db:  # all or nothing
                for sql, values in statements:
                    self.db.execute(sql, values)
        except sqlite3.Error:
            log.exception("couldn't write to the kept scans")

    def keep(self, s: KeptScan) -> None:
        shots = json.dumps([{"filename": p.filename, "size": p.size, "url": p.url} for p in s.shots])
        self._write(
            ("INSERT OR REPLACE INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
             (s.id, s.channel, s.message, s.owner, s.title, s.ticket, shots,
              s.layout.to_json(indent=None) if s.layout is not None else None, s.link, int(s.building), s.used_at,
              s.base.to_json(indent=None) if s.base is not None else None)),
            *(("INSERT OR REPLACE INTO pictures VALUES (?,?,?)", (s.id, n, p.data))
              for n, p in enumerate(s.shots) if p.data is not None))

    def used(self, id_: str, now: float | None = None) -> None:
        """One of its buttons was pressed: they work for another BUTTON_SECONDS."""
        self._write(("UPDATE scans SET used_at=? WHERE id=?", (time.time() if now is None else now, id_)))

    def building(self, id_: str) -> None:
        self._write(("UPDATE scans SET building=1 WHERE id=?", (id_,)))

    def forget(self, id_: str) -> None:
        self._write(("DELETE FROM scans WHERE id=?", (id_,)), ("DELETE FROM pictures WHERE scan=?", (id_,)))

    def last_used(self, id_: str) -> float | None:
        """When its buttons were last used; None if it isn't kept."""
        try:
            row = self.db.execute("SELECT used_at FROM scans WHERE id=?", (id_,)).fetchone()
        except sqlite3.Error:
            return None
        return row[0] if row else None

    def has_ticket(self, ticket: str) -> bool:
        """Some kept scan (the first one, or a rescan of it) goes on the ticket with this id."""
        try:
            return self.db.execute("SELECT 1 FROM scans WHERE ticket=?", (ticket,)).fetchone() is not None
        except sqlite3.Error:
            return False

    def all(self) -> list[KeptScan]:
        """Every scan kept, oldest first. One that can't be read is left out."""
        out = []
        try:
            rows = self.db.execute("SELECT id, channel, message, owner, title, ticket, shots, layout_json, link, "
                                   "building, used_at, base_json FROM scans ORDER BY used_at").fetchall()
            for id_, channel, message, owner, title, ticket, shots, layout, link, building, used_at, base in rows:
                data = dict(self.db.execute("SELECT n, data FROM pictures WHERE scan=?", (id_,)))
                try:
                    out.append(KeptScan(id_, channel, message, owner, title, ticket,
                                        [Shot(**p, data=data.get(n)) for n, p in enumerate(json.loads(shots))],
                                        Layout.from_json(layout) if layout is not None else None, link,
                                        bool(building), used_at,
                                        Layout.from_json(base) if base is not None else None))
                except (ValueError, TypeError) as e:
                    log.warning("a kept scan can't be read (%s): its buttons stay off", e)
                    self.forget(id_)
        except sqlite3.Error:
            log.exception("couldn't read the kept scans")
        return out
