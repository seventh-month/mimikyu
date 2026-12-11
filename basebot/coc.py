"""When the Clash of Clans ranked season ends, from the official API (COC_API_TOKEN).

The API has no "current season" call for ranked, but it lists every finished Legend League
season, newer ones named by when they ended (``v2-2026-11-23T05:00:00Z``). Seasons run back to
back at a fixed length (28 days, ending on a Monday at 05:00 UTC), so the current one ends
at the last finished one's end plus that length (worked out from the list, not assumed).

API keys only work from the IP addresses they were made for (developer.clashofclans.com).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://api.clashofclans.com/v1"
LEGEND_LEAGUE = 29000022
DEFAULT_LENGTH = timedelta(days=28)


class CocError(Exception):
    """The API couldn't be asked (bad key, wrong IP, down): say so, keep the last date."""


def fetch(path: str, token: str) -> dict:
    req = urllib.request.Request(API + path, headers={"Authorization": f"Bearer {token}",
                                                      "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read()).get("message") or e.reason
        except ValueError:
            why = e.reason
        raise CocError(f"Clash of Clans API said {e.code}: {why}") from e
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise CocError(f"couldn't reach the Clash of Clans API: {e}") from e


def season_ends(ids: list[str]) -> list[datetime]:
    """The end times in the API's season ids (only the newer ``v2-...`` ones have them), sorted."""
    out = []
    for i in ids:
        if i.startswith("v2-"):
            try:
                out.append(datetime.strptime(i[3:], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc))
            except ValueError:
                continue
    return sorted(out)


def next_end(ends: list[datetime], now: datetime | None = None) -> datetime:
    """When the season running at ``now`` ends: the last finished one's end plus the season
    length (the gap between the last two), as many times as it takes to pass ``now``."""
    if not ends:
        raise CocError("the API listed no ranked seasons with end times")
    now = now or datetime.now(timezone.utc)
    length = ends[-1] - ends[-2] if len(ends) > 1 else DEFAULT_LENGTH
    if not timedelta(days=7) <= length <= timedelta(days=62):  # something odd: don't trust it
        length = DEFAULT_LENGTH
    end = ends[-1]
    while end <= now:
        end += length
    return end


def ranked_season_end(token: str, now: datetime | None = None) -> datetime:
    """When the current ranked season ends. Blocking (run it in a thread); raises CocError."""
    data = fetch(f"/leagues/{LEGEND_LEAGUE}/seasons?limit=1000", token)
    return next_end(season_ends([s.get("id", "") for s in data.get("items", [])]), now)
