"""The season pass follows the Clash of Clans ranked season (the API faked)."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from basebot import coc

UTC = timezone.utc
IDS = ["2015-07", "2026-06", "v2-2026-10-26T05:00:00Z", "v2-2026-11-23T05:00:00Z", "v2-bad"]


def test_next_ranked_season_end():
    ends = coc.season_ends(IDS)
    assert ends == [datetime(2026, 10, 26, 5, tzinfo=UTC), datetime(2026, 11, 23, 5, tzinfo=UTC)]
    assert coc.next_end(ends, datetime(2026, 12, 10, tzinfo=UTC)) == datetime(2026, 12, 21, 5, tzinfo=UTC)
    # the API hasn't listed the last season yet: still the right one
    assert coc.next_end(ends, datetime(2026, 12, 22, tzinfo=UTC)) == datetime(2027, 1, 18, 5, tzinfo=UTC)
    assert coc.next_end(ends[-1:], datetime(2026, 12, 10, tzinfo=UTC)) == datetime(2026, 12, 21, 5, tzinfo=UTC)
    with pytest.raises(coc.CocError):
        coc.next_end([])


def test_shop_follows_the_ranked_season(tmp_path, monkeypatch, caplog):
    import basebot.buy as buy
    from test_shop import make_shop

    bot, shop, api, guild = make_shop(tmp_path)
    shop.coc_token = "token"
    now = datetime.now(UTC)
    first = now + timedelta(days=5)
    ranked = {"end": first}

    def fake(token):
        if isinstance(ranked["end"], Exception):
            raise ranked["end"]
        return ranked["end"]

    monkeypatch.setattr(buy, "ranked_season_end", fake)
    assert asyncio.run(shop.refresh_season())
    assert shop.store.season_end == first and not shop.store.season_manual
    assert not asyncio.run(shop.refresh_season())  # checked a moment ago: not asked again

    bot.tokens.give_pass(7, first)
    # an admin's date wins for this season, and moves its passes
    assert "moved" in buy.set_season(bot, type("U", (), {"id": 1})(), (now + timedelta(days=9)).strftime("%Y-%m-%d"))
    manual = shop.store.season_end
    assert not asyncio.run(shop.refresh_season(force=True)) and shop.store.season_end == manual
    assert bot.tokens.passes[7] == manual

    # the season ends: the next ranked season comes in, but old passes stay ended
    shop.store.season_end = now - timedelta(minutes=1)
    bot.tokens.passes[7] = shop.store.season_end
    ranked["end"] = now + timedelta(days=28)
    assert asyncio.run(shop.refresh_season())
    assert shop.store.season_end == ranked["end"] and not shop.store.season_manual
    assert not bot.tokens.has_pass(7)

    # the API fails: keep the date, say why
    ranked["end"] = coc.CocError("Clash of Clans API said 403: wrong IP")
    assert not asyncio.run(shop.refresh_season(force=True))
    assert shop.store.season_end == now + timedelta(days=28) and "wrong IP" in caplog.text
