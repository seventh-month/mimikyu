"""What members do with the bot, kept for ``/dashboard``: one JSON object a line in
``data/usage.jsonl``.

Builds and shared bases are already on disk (the run folders, ``data/members.json``), so only
what nothing else remembers goes in here: scans, commands and share cards.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_PATH = Path("data/usage.jsonl")


class UsageLog:
    """``path=None``: nothing is kept (tests)."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None

    def add(self, kind: str, user=None, now: float | None = None, **details) -> None:
        """Note that ``user`` (a Discord user) did ``kind``: scan | command | card. Never raises:
        a full disk mustn't stop a scan."""
        if self.path is None:
            return
        entry = {"at": round(time.time() if now is None else now, 1), "kind": kind,
                 "user": getattr(user, "id", None),
                 "name": str(getattr(user, "display_name", None) or getattr(user, "name", None) or ""), **details}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except (OSError, TypeError, ValueError) as e:
            log.warning("couldn't note a %s in %s: %s", kind, self.path, e)

    def read(self) -> list[dict]:
        """Every entry, oldest first; a line cut short by a crash is skipped."""
        if self.path is None:
            return []
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                e = json.loads(line)
                out.append({**e, "at": float(e["at"]), "kind": str(e["kind"])})
            except (ValueError, KeyError, TypeError):
                continue
        return sorted(out, key=lambda e: e["at"])


def note(bot, kind: str, user=None, **details) -> None:
    """``add`` on the bot's log, if it has one."""
    kept = getattr(bot, "usage", None)
    if kept is not None:
        kept.add(kind, user, **details)
