"""Who may build, managed from Discord with /whitelist and kept in a JSON file.

Each grant lets one server, member or role build, on one named account or on any of them:

* a **member** grant counts everywhere (any server, and DMs with the bot);
* a **role** grant counts for members who have that role (so only in the role's server);
* a **server** grant lets everyone in that server build.

Grants add up: someone can use every account any of their grants names. The people and
roles in BUILD_USER_IDS / BUILD_ROLE_IDS (and the WHITELIST_ADMINS) are set in .env and
always allowed on every account; the whitelist only adds to them.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

KINDS = ("server", "member", "role")
DEFAULT_PATH = Path("data/whitelist.json")


@dataclass(frozen=True)
class Grant:
    kind: str  # "server", "member" or "role"
    id: int
    account: str | None = None  # None: any account
    guild: int | None = None  # for a role: its server (only used to name it in /whitelist list)

    def same_target(self, other: "Grant") -> bool:
        return self.kind == other.kind and self.id == other.id


class Whitelist:
    """The grants, saved to ``path`` after every change (``path=None``: kept in memory only)."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self.grants: list[Grant] = []
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.grants = [Grant(g["kind"], int(g["id"]), g.get("account"), g.get("guild"))
                               for g in raw.get("grants", []) if g.get("kind") in KINDS]
            except (ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"{self.path} is broken ({e}); fix or delete it") from e

    def add(self, grant: Grant) -> bool:
        """False if it was already there (or a grant for the same target on any account is)."""
        if grant.kind not in KINDS:
            raise ValueError(f"unknown kind {grant.kind!r}")
        if any(g.same_target(grant) and g.account in (None, grant.account) for g in self.grants):
            return False
        if grant.account is None:  # "any account" replaces this target's single-account grants
            self.grants = [g for g in self.grants if not g.same_target(grant)]
        self.grants.append(grant)
        self._save()
        return True

    def remove(self, kind: str, id: int, account: str | None = None) -> int:
        """Drop the target's grant for ``account`` (None: all its grants). Returns how many went."""
        keep = [g for g in self.grants
                if not (g.kind == kind and g.id == id and (account is None or g.account == account))]
        gone = len(self.grants) - len(keep)
        if gone:
            self.grants = keep
            self._save()
        return gone

    def accounts_for(self, user_id: int, role_ids: set[int] | frozenset[int], guild_id: int | None) -> set[str | None]:
        """The accounts this person's grants name here (None in the set: any account)."""
        out: set[str | None] = set()
        for g in self.grants:
            if ((g.kind == "member" and g.id == user_id) or (g.kind == "role" and g.id in role_ids)
                    or (g.kind == "server" and guild_id is not None and g.id == guild_id)):
                out.add(g.account)
        return out

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"grants": [asdict(g) for g in self.grants]}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # never leaves a half-written file behind
