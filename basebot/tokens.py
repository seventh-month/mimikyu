"""Build tokens: how many scan + build goes each member has left, managed from Discord with
/tokens and kept in a JSON file.

One token pays for one /scan and one build of what it read: rescans of that scan are free
until its build starts, and a base that was already built (the scan shows its saved link)
still takes the token. /build from a layout.json takes one too; /resume and Save & share are
free. A token is only kept when the scan reads a base or the build starts; otherwise it's
given back.

Being given tokens (even if they run out) is what lets a member use the bot: members without
a /whitelist grant or a .env entry need them. Whitelisted members, BUILD_USER_IDS,
BUILD_ROLE_IDS and WHITELIST_ADMINS never spend any.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path("data/tokens.json")
HISTORY = 1000  # newest changes kept in the file, for "where did my tokens go?"


class Tokens:
    """Member id -> tokens left, saved to ``path`` after every change (``path=None``: kept in
    memory only). A member is "known" once an admin has given them tokens, until removed."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self.balances: dict[int, int] = {}
        self.history: list[dict] = []
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.balances = {int(u): max(0, int(n)) for u, n in raw.get("balances", {}).items()}
                self.history = [h for h in raw.get("history", []) if isinstance(h, dict)][-HISTORY:]
            except (ValueError, TypeError, AttributeError) as e:
                raise SystemExit(f"{self.path} is broken ({e}); fix or delete it") from e

    def known(self, user_id: int) -> bool:
        """Has been given tokens (and not removed): may use the bot while they last."""
        return user_id in self.balances

    def balance(self, user_id: int) -> int:
        return self.balances.get(user_id, 0)

    def give(self, user_id: int, n: int, by: int | None = None) -> int:
        """Add ``n`` (negative: take away, never below 0). Returns the new balance."""
        before = self.balance(user_id)
        return self._change(user_id, max(0, before + n), by, "given" if n >= 0 else "taken")

    def set(self, user_id: int, n: int, by: int | None = None) -> int:
        return self._change(user_id, max(0, n), by, "set")

    def remove(self, user_id: int, by: int | None = None) -> bool:
        """Forget the member: no tokens, and no access through tokens. False if unknown."""
        if user_id not in self.balances:
            return False
        before = self.balances.pop(user_id)
        self._log(user_id, -before, by, "removed")
        self._save()
        return True

    def spend(self, user_id: int, why: str = "scan") -> bool:
        """Take one token; False (and nothing taken) if they have none."""
        if self.balance(user_id) <= 0:
            return False
        self.balances[user_id] -= 1
        self._log(user_id, -1, None, why)
        self._save()
        return True

    def refund(self, user_id: int, why: str = "refund") -> None:
        """Give back a token ``spend`` took (the scan or build didn't happen)."""
        if user_id in self.balances:  # removed in the meantime: stays removed
            self.balances[user_id] += 1
            self._log(user_id, 1, None, why)
            self._save()

    def _change(self, user_id: int, new: int, by: int | None, why: str) -> int:
        before = self.balance(user_id)
        self.balances[user_id] = new
        self._log(user_id, new - before, by, why)
        self._save()
        return new

    def _log(self, user_id: int, change: int, by: int | None, why: str) -> None:
        self.history.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "user": user_id,
                             "change": change, "left": self.balance(user_id), "by": by, "why": why})
        del self.history[:-HISTORY]

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"balances": {str(u): n for u, n in sorted(self.balances.items())},
                                   "history": self.history}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # never leaves a half-written file behind


@dataclass
class Ticket:
    """What one paid /scan covers: its rescans, and one build. Shared by a scan's buttons and
    its rescans."""
    user: int | None = None  # who paid (None: nobody paid yet)
    built: bool = False  # its build has started: the next one costs a new token

    @property
    def paid(self) -> bool:
        return self.user is not None
