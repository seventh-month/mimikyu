"""The usage and sharing dashboard: one self-contained web page, for the bot's owner.

``/dashboard`` (bot admins) sends it zipped, under a picture of the last 30 days (dashpic.py); ``python -m basebot.cli dashboard`` writes it to
``out/dashboard.html``. The numbers come from what the bot keeps anyway:

* builds: the run folders (stats.py)
* shared bases: ``data/members.json``, one entry for each base saved and shared for a member
* scans, commands and share cards: ``data/usage.jsonl`` (usage.py), from when that log began

It only reads: nothing here changes any of those files. The page holds members' names and links,
so it's only ever sent privately.
"""

from __future__ import annotations

import io
import json
import sqlite3
import time
import zipfile
from contextlib import closing
from pathlib import Path

from . import dashpic, library, stats
from .members import Members
from .usage import UsageLog

TEMPLATE = Path(__file__).resolve().parent.parent / "web" / "dashboard_template.html"
MARK = "/*DATA*/null"  # where the numbers go in the template


def _library_size(path: str | Path) -> int:
    """How many bases ``/bases`` has. Read-only: opening a LayoutLibrary deletes old ones."""
    path = Path(path)
    if not path.exists():
        return 0
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            return db.execute("SELECT COUNT(*) FROM saved WHERE saved_at >= ?",
                              (time.time() - library.KEEP_SECONDS,)).fetchone()[0]
    except sqlite3.Error:
        return 0


def gather(roots, members: Members, usage: UsageLog, bases: int = 0,
           now: float | None = None) -> dict:
    """Everything the page shows. Times are unix seconds; members are keyed by ID, as text
    (JavaScript can't hold a Discord ID as a number)."""
    now = time.time() if now is None else now
    st = stats.collect(roots, now=now)
    events = usage.read()
    known = {e["user"]: e["name"] for e in events if e.get("user") and e.get("name")}  # the newest name
    shares = [{"at": b.at, "user": str(uid), "title": b.title, "link": b.link, "minutes": b.minutes,
               "on_target": b.on_target, "pieces": b.pieces}
              for uid in list(members.data) for b in members.history(uid)]

    def of(kind: str, *keys: str) -> list[dict]:
        return [{"at": e["at"], "user": str(e.get("user") or ""), **{k: e.get(k) for k in keys}}
                for e in events if e["kind"] == kind]
    return {
        "made": now,
        "since": events[0]["at"] if events else None,  # scans and commands are counted from here
        "bases": bases,
        "builds": sorted(st.runs, key=lambda r: r["at"]),
        "stopped": sorted(st.stopped),
        "shares": sorted(shares, key=lambda s: s["at"]),
        "scans": of("scan", "how", "ok"),
        "commands": of("command", "name_of"),
        "cards": of("card"),
        "names": {str(u): n for u, n in known.items()},
    }


def nameless(data: dict, limit: int = 25) -> list[int]:
    """Members on the page whose name isn't known yet, those with the most shared bases first."""
    count: dict[str, int] = {}
    for s in data["shares"]:
        if s["user"] not in data["names"]:
            count[s["user"]] = count.get(s["user"], 0) + 1
    return [int(u) for u in sorted(count, key=count.get, reverse=True)[:limit]]


def headline(data: dict, days: int = 30) -> list[tuple[str, str]]:
    """(name, value) of the last ``days`` days' main numbers, for the message the page comes with."""
    since = dashpic.start(data["made"], days).timestamp()  # whole days, as in the picture and on the page

    def recent(key: str) -> list[dict]:
        return [e for e in data[key] if e["at"] >= since]
    active = {e["user"] for key in ("scans", "commands", "cards", "shares") for e in recent(key)} - {""}
    return [("Scans", str(len(recent("scans")))), ("Builds", str(len(recent("builds")))),
            ("Bases shared", str(len(recent("shares")))), ("Active members", str(len(active)))]


def page(data: dict) -> str:
    """The page with ``data`` in it. Titles and names are typed by members: ``<`` is escaped so none
    can end the script (and the page only ever writes them as text)."""
    text = json.dumps(data).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace(MARK, text, 1)


def zipped(data: dict) -> bytes:
    """The page in a zip: Discord shows a bare .html file as its code."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("dashboard.html", page(data))
    return out.getvalue()


def write(out: str | Path, builds: str | Path = "out/builds", data: str | Path = "data") -> Path:
    """The page from the files on disk, without the bot."""
    data, out = Path(data), Path(out)
    got = gather([builds], Members(data / "members.json"), UsageLog(data / "usage.jsonl"),
                 _library_size(data / "saved_layouts.db"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(got), encoding="utf-8")
    return out
