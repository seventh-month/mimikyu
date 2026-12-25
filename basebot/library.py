"""Saved layouts: every layout the bot built and saved, with its share link, so a later scan of
the same base can hand out the link straight away instead of building it again.

**Save & share** under a finished build records (layout, link). A new scan is compared with
every saved layout: buildings of the same type within a tile of each other count as the same
piece (scans of one base differ by a tile here and there), and a saved layout matches when at
least ``MATCH`` of the larger one's pieces pair up and no more than ``SAME_SWAPPED`` buildings traded
places (else it's a tweak of it, with its own link). Saving a layout that matches one already kept
replaces it, so each base is kept once with its newest link.

Kept in a small SQLite file (``data/saved_layouts.db``), so restarts don't lose them. A layout is
kept for ``KEEP_SECONDS`` (about 5 months) after it was last saved; older ones no longer match and
are deleted when the library opens and on every save.
"""
from __future__ import annotations

import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .layout import Layout

DEFAULT_PATH = Path("data/saved_layouts.db")
MATCH = 0.9  
# More buildings than this traded for another type and it's a tweak of that base (/generate), not the
# same one, though its 350 walls alone make up most of the match. A scan misreads a few types at most.
SAME_SWAPPED = 8
KEEP_SECONDS = 152 * 24 * 3600  


@dataclass
class Saved:
    id: int
    layout: Layout
    link: str
    title: str
    saved_by: int | None
    saved_at: float
    score: float = 1.0  # how closely it matched the scan it was looked up for


def _paired(a: list, b: list, sx: int = 0, sy: int = 0) -> int:
    """How many of ``a``'s pieces, moved by (sx, sy), have a piece of the same type at the same
    tile, or failing that one tile away, in ``b``."""
    left: dict[str, dict[tuple[int, int], int]] = defaultdict(lambda: defaultdict(int))
    for p in b:
        left[p.type][(p.x, p.y)] += 1
    unpaired = []
    paired = 0
    for p in a:  # exact tiles first, so a near miss never takes another piece's exact twin
        spots, at = left[p.type], (p.x + sx, p.y + sy)
        if spots.get(at, 0):
            spots[at] -= 1
            paired += 1
        else:
            unpaired.append((spots, *at))
    for spots, x, y in unpaired:
        for dx in (-1, 0, 1):
            hit = next(((x + dx, y + dy) for dy in (-1, 0, 1) if spots.get((x + dx, y + dy), 0)), None)
            if hit:
                spots[hit] -= 1
                paired += 1
                break
    return paired


def similarity(a: Layout, b: Layout) -> float:
    """0..1: the share of pieces (of the layout with more) that have a piece of the same type at
    the same tile, or failing that one tile away, in the other."""
    if not a.buildings or not b.buildings:
        return 0.0
    return _paired(a.buildings, b.buildings) / max(len(a.buildings), len(b.buildings))


# Two scans of one base may read it quite differently (that's what a rescan is for): pieces missed
# or misread, the whole grid a few tiles off. Different TH19 bases still have at most 0.16 of their
# buildings in common, moved up to 3 tiles; a scan with a third missed and a fifth misread has 0.65.
# Walls tell bases apart badly (0.4 to 0.6 of all pieces pair up between different ones).
SAME_BUILDINGS = 0.3
SAME_PIECES = 0.7  # with too few buildings read to go by: walls too
FEW_BUILDINGS = 10
SHIFT = 3


def same_base(a: Layout, b: Layout) -> bool:
    """Whether two scans are of the same base, even if one of them went badly. Much looser than
    ``MATCH``: that finds a saved link that's right for every piece."""
    pa, pb = ([p for p in lay.buildings if p.type != "wall"] for lay in (a, b))
    need = SAME_BUILDINGS
    if min(len(pa), len(pb)) < FEW_BUILDINGS:
        pa, pb, need = a.buildings, b.buildings, SAME_PIECES
    if not pa or not pb:
        return False
    enough = need * min(len(pa), len(pb))
    shifts = sorted(((x, y) for x in range(-SHIFT, SHIFT + 1) for y in range(-SHIFT, SHIFT + 1)),
                    key=lambda s: abs(s[0]) + abs(s[1]))
    return any(_paired(pa, pb, x, y) >= enough for x, y in shifts)


def swapped(a: Layout, b: Layout) -> int:
    """How many buildings of ``a`` have only another type of building of their size standing on their
    spot (give or take a tile) in ``b``. A building one of them doesn't have isn't counted: scans miss some."""
    at = {(p.x, p.y): p for p in b.buildings if p.type != "wall"}
    n = 0
    for p in a.buildings:
        if p.type == "wall":
            continue
        there = [o for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                 if (o := at.get((p.x + dx, p.y + dy))) is not None and o.size == p.size]
        n += bool(there) and all(o.type != p.type for o in there)
    return n


class LayoutLibrary:
    """Saved layouts and their links. ``path=None`` keeps them in memory only (tests)."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path) if path is not None else ":memory:", check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS saved (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            layout_json TEXT NOT NULL,
            pieces INTEGER NOT NULL,
            link TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            saved_by INTEGER,
            saved_at REAL NOT NULL)""")
        cols = {row[1] for row in self.db.execute("PRAGMA table_info(saved)")}
        if "screenshot" not in cols:  # older files: the in-game screenshot came later
            self.db.execute("ALTER TABLE saved ADD COLUMN screenshot BLOB")
        self.db.commit()
        self.prune()

    def prune(self, now: float | None = None) -> int:
        """Delete layouts saved more than ``KEEP_SECONDS`` ago; returns how many went."""
        now = time.time() if now is None else now
        gone = self.db.execute("DELETE FROM saved WHERE saved_at < ?", (now - KEEP_SECONDS,)).rowcount
        self.db.commit()
        return gone

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM saved").fetchone()[0]

    def find(self, layout: Layout, threshold: float = MATCH, now: float | None = None) -> Saved | None:
        """The saved layout most like ``layout``, if one matches at least ``threshold`` and was saved
        within ``KEEP_SECONDS``."""
        now = time.time() if now is None else now
        n = len(layout.buildings)
        if not n:
            return None
        # A match needs at least threshold * the larger piece count paired, so sizes can't differ much.
        rows = self.db.execute(
            "SELECT id, layout_json, link, title, saved_by, saved_at FROM saved "
            "WHERE pieces BETWEEN ? AND ? AND saved_at >= ?",
            (int(n * threshold), int(n / threshold) + 1, now - KEEP_SECONDS))
        best: Saved | None = None
        for id_, text, link, title, by, at in rows:
            saved = Layout.from_json(text)
            score = similarity(layout, saved)
            if (score >= threshold and (best is None or score > best.score)
                    and swapped(layout, saved) <= SAME_SWAPPED):
                best = Saved(id_, saved, link, title, by, at, score)
        return best

    def all(self, now: float | None = None) -> list[Saved]:
        """Every layout still kept, newest first."""
        now = time.time() if now is None else now
        rows = self.db.execute("SELECT id, layout_json, link, title, saved_by, saved_at FROM saved "
                               "WHERE saved_at >= ? ORDER BY saved_at DESC", (now - KEEP_SECONDS,))
        return [Saved(id_, Layout.from_json(text), link, title, by, at) for id_, text, link, title, by, at in rows]

    def ids(self, now: float | None = None) -> list[int]:
        """The number of every layout still kept, newest first. Quick: it reads no layouts."""
        now = time.time() if now is None else now
        rows = self.db.execute("SELECT id FROM saved WHERE saved_at >= ? ORDER BY saved_at DESC", (now - KEEP_SECONDS,))
        return [id_ for id_, in rows]

    def get(self, id_: int) -> Saved | None:
        row = self.db.execute("SELECT id, layout_json, link, title, saved_by, saved_at FROM saved WHERE id=?",
                              (id_,)).fetchone()
        if row is None:
            return None
        id_, text, link, title, by, at = row
        return Saved(id_, Layout.from_json(text), link, title, by, at)

    def by_link(self, link: str) -> Saved | None:
        """The saved layout with exactly this link, if there is one."""
        row = self.db.execute("SELECT id FROM saved WHERE link=? ORDER BY saved_at DESC", (link,)).fetchone()
        return self.get(row[0]) if row else None

    def remove(self, id_: int) -> bool:
        """Delete saved layout ``id_``; False if there's none."""
        gone = self.db.execute("DELETE FROM saved WHERE id=?", (id_,)).rowcount
        self.db.commit()
        return bool(gone)

    def screenshot(self, id_: int) -> bytes | None:
        """The in-game screenshot (PNG) kept with saved layout ``id_``, if there is one."""
        row = self.db.execute("SELECT screenshot FROM saved WHERE id=?", (id_,)).fetchone()
        return bytes(row[0]) if row and row[0] is not None else None

    def save(self, layout: Layout, link: str, title: str = "", saved_by: int | None = None,
             now: float | None = None, screenshot: bytes | None = None) -> Saved:
        """Keep ``layout`` with ``link`` (and ``screenshot``, a PNG of the built base), replacing a
        saved layout of the same base if there is one."""
        now = time.time() if now is None else now
        self.prune(now)
        text = layout.to_json(indent=None)
        old = self.find(layout, now=now)
        if old is not None:
            self.db.execute("UPDATE saved SET layout_json=?, pieces=?, link=?, title=?, saved_by=?, saved_at=?, "
                            "screenshot=COALESCE(?, screenshot) WHERE id=?",
                            (text, len(layout.buildings), link, title, saved_by, now, screenshot, old.id))
            id_ = old.id
        else:
            id_ = self.db.execute(
                "INSERT INTO saved (layout_json, pieces, link, title, saved_by, saved_at, screenshot) "
                "VALUES (?,?,?,?,?,?,?)", (text, len(layout.buildings), link, title, saved_by, now, screenshot)).lastrowid
        self.db.commit()
        return Saved(id_, layout, link, title, saved_by, now)
