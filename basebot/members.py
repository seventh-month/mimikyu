"""What the bot remembers about each member, beyond their tokens: the bases built for them
(``/mybases``, kept after their channel goes), their Town Hall level (``/townhall``, which
``/bases`` opens on and which new-base alerts follow), today's free scans, and who referred them
(``/refer``).

Kept in a JSON file (``data/members.json``), written after every change.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path("data/members.json")
HISTORY = 200  # newest builds kept per member
TH_MIN, TH_MAX = 1, 19


@dataclass
class Built:
    """One base built for a member."""
    title: str
    link: str
    at: float
    minutes: float | None = None  # how long the build took
    on_target: int | None = None  # pieces on target
    pieces: int | None = None  # pieces in the layout

    @property
    def share(self) -> float | None:
        return self.on_target / self.pieces if self.on_target is not None and self.pieces else None


@dataclass
class Record:
    """What a member has had from the bot so far."""
    bases: int = 0
    minutes: float = 0.0  # time the bot spent building for them
    on_target: int = 0
    pieces: int = 0

    @property
    def share(self) -> float | None:
        return self.on_target / self.pieces if self.pieces else None


def today(now: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).strftime("%Y-%m-%d")


class Members:
    """Member id -> what's kept about them. ``path=None``: memory only (tests)."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self.data: dict[int, dict] = {}
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.data = {int(u): d for u, d in raw.items() if isinstance(d, dict)}
            except (ValueError, TypeError, AttributeError) as e:
                raise SystemExit(f"{self.path} is broken ({e}); fix or delete it") from e

    def _get(self, uid: int) -> dict:
        return self.data.setdefault(uid, {})

    # --- bases built --------------------------------------------------------------------
    def record_build(self, uid: int, title: str, link: str, minutes: float | None = None,
                     on_target: int | None = None, pieces: int | None = None, now: float | None = None) -> None:
        """A base built (and shared) for ``uid``. Sharing the same link again only updates it."""
        builds = self._get(uid).setdefault("builds", [])
        entry = {"title": title, "link": link, "at": time.time() if now is None else now,
                 "minutes": minutes, "on_target": on_target, "pieces": pieces}
        old = next((b for b in builds if b.get("link") == link), None)
        if old is not None:
            # the build's numbers stay if this time there are none (Save & share pressed later)
            old.update({k: v for k, v in entry.items() if v is not None or k not in old})
        else:
            builds.append(entry)
        del builds[:-HISTORY]
        self._save()

    def history(self, uid: int) -> list[Built]:
        """Their builds, newest first."""
        out = [Built(b.get("title", ""), b.get("link", ""), float(b.get("at", 0)), b.get("minutes"),
                     b.get("on_target"), b.get("pieces")) for b in self.data.get(uid, {}).get("builds", [])]
        return sorted(out, key=lambda b: b.at, reverse=True)

    def record(self, uid: int) -> Record:
        r = Record()
        for b in self.history(uid):
            r.bases += 1
            r.minutes += b.minutes or 0
            if b.on_target is not None and b.pieces:
                r.on_target += b.on_target
                r.pieces += b.pieces
        return r

    # --- Town Hall ----------------------------------------------------------------------
    def th(self, uid: int) -> int | None:
        return self.data.get(uid, {}).get("th")

    def set_th(self, uid: int, level: int | None, alerts: bool | None = None) -> None:
        d = self._get(uid)
        if level is None:
            d.pop("th", None)
            d.pop("alerts", None)
        else:
            d["th"] = max(TH_MIN, min(TH_MAX, int(level)))
        if alerts is not None and level is not None:
            d["alerts"] = bool(alerts)
        self._save()

    def alerts(self, uid: int) -> bool:
        return bool(self.data.get(uid, {}).get("alerts")) and self.th(uid) is not None

    def watching(self, th: int) -> list[int]:
        """Members who asked to hear about new bases at Town Hall ``th``."""
        return sorted(u for u in self.data if self.alerts(u) and self.th(u) == th)

    # --- free scans ---------------------------------------------------------------------
    def free_used(self, uid: int, now: float | None = None) -> int:
        f = self.data.get(uid, {}).get("free")
        return int(f.get("n", 0)) if isinstance(f, dict) and f.get("day") == today(now) else 0

    def use_free(self, uid: int, per_day: int, now: float | None = None) -> bool:
        """Take one of today's ``per_day`` free scans; False if none are left."""
        used = self.free_used(uid, now)
        if used >= per_day:
            return False
        self._get(uid)["free"] = {"day": today(now), "n": used + 1}
        self._save()
        return True

    def give_back_free(self, uid: int, now: float | None = None) -> None:
        used = self.free_used(uid, now)
        if used:
            self._get(uid)["free"] = {"day": today(now), "n": used - 1}
            self._save()

    # --- referrals ----------------------------------------------------------------------
    def referrer(self, uid: int) -> int | None:
        return self.data.get(uid, {}).get("referred_by")

    def set_referrer(self, uid: int, by: int) -> None:
        d = self._get(uid)
        d["referred_by"] = by
        d.pop("referral_paid", None)
        self._save()

    def referral_paid(self, uid: int) -> bool:
        return bool(self.data.get(uid, {}).get("referral_paid"))

    def pay_referral(self, uid: int) -> int | None:
        """``uid`` just made their first purchase: who referred them, if they're still owed
        their reward (marked as given, so it's given once)."""
        by = self.referrer(uid)
        if by is None or self.referral_paid(uid):
            return None
        self._get(uid)["referral_paid"] = True
        self._get(by)["referrals"] = int(self._get(by).get("referrals", 0)) + 1
        self._save()
        return by

    def undo_referral(self, by: int) -> None:
        """Someone ``by`` brought in had their first purchase refunded: it doesn't count any more."""
        self._get(by)["referrals"] = max(0, self.referrals(by) - 1)
        self._save()

    def referrals(self, uid: int) -> int:
        """How many people this member brought in (who then bought)."""
        return int(self.data.get(uid, {}).get("referrals", 0))

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({str(u): d for u, d in sorted(self.data.items())}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
