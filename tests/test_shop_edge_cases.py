"""Edge cases in the shop: Stripe polling, refunds, referrals, channels and spots (ISSUES.md, section A)."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from basebot.buy import CLOSE_AFTER, PayView, RefundView
from basebot.shop import ShopStore, StripeAPI, now_ts
from test_shop import ADMIN, ALICE, BOB, BUY, PASS, TEN, buyer, make_shop
from test_topup import Clicker, with_inboxes


def run(coro):
    return asyncio.run(coro)


def buy(shop, api, guild, uid, price=TEN, amount=500):
    s = run(shop.checkout(buyer(uid, guild), shop.packs[price]))
    api.pay(s["id"], amount)
    run(shop.poll())
    return s["id"]


def event(api, kind, sid, refunded=None, amount=500):
    """A refund (``refunded`` so far, in all) or a chargeback, as Stripe reports it."""
    obj = {"payment_intent": f"pi_{sid}", "amount": amount}
    if refunded is not None:
        obj["amount_refunded"] = refunded
    api.event_list.append({"id": f"evt_{len(api.event_list) + 1}", "type": kind, "created": now_ts(),
                           "data": {"object": obj}})


REFUND, DISPUTE = "charge.refunded", "charge.dispute.created"


# --- 5: one bad checkout ------------------------------------------------------------------

def test_a_checkout_stripe_fails_on_doesnt_stop_the_others(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    bad = run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))["id"]
    good = run(shop.checkout(buyer(BOB, guild), shop.packs[TEN]))["id"]
    api.pay(good, 500)
    real = api.checkout

    def checkout(sid):
        if sid == bad:
            raise RuntimeError("Stripe is having a moment")
        return real(sid)

    api.checkout = checkout
    run(shop.poll_pending())
    assert bot.tokens.balance(BOB) == 10 and bad in shop.store.pending  # tried again later

    shop.store.spot_limit = 5
    assert shop.reserving() == {ALICE}
    shop.store.pending[bad]["expires"] = now_ts() - 600
    assert not shop.reserving()  # can't be paid any more: no spot held, even while Stripe fails
    event(api, REFUND, good, 500)
    run(shop.poll())  # the poll gets to refunds too
    assert bot.tokens.balance(BOB) == 0


def test_a_checkout_stripe_doesnt_know_is_forgotten(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    sid = run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))["id"]
    api.sessions[sid]["status"] = "missing"
    assert run(shop.check(sid)) == "expired"
    run(shop.poll_pending())
    assert not shop.store.pending


def test_stripe_api_says_a_checkout_is_missing():
    class InvalidRequestError(Exception):
        def __init__(self, code):
            self.code = code

    def retrieve(sid, api_key=None):
        raise InvalidRequestError("resource_missing" if sid == "cs_old" else "rate_limit")

    api = StripeAPI.__new__(StripeAPI)
    api.key = "sk_test_x"
    api.stripe = SimpleNamespace(InvalidRequestError=InvalidRequestError,
                                 checkout=SimpleNamespace(Session=SimpleNamespace(retrieve=retrieve)))
    assert api.checkout("cs_old")["status"] == "missing"
    with pytest.raises(InvalidRequestError):
        api.checkout("cs_other")


def test_an_event_that_fails_is_tried_again_and_doesnt_stop_the_others(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    a, b = buy(shop, api, guild, ALICE), buy(shop, api, guild, BOB)
    event(api, REFUND, a, 500)
    event(api, REFUND, b, 500)
    api.event_list[0]["created"] -= 3600
    real, broken = shop._on_event, True

    async def on_event(e):
        if broken and e["id"] == "evt_1":
            raise RuntimeError("boom")
        await real(e)

    shop._on_event = on_event
    run(shop.poll())
    assert bot.tokens.balance(BOB) == 0 and bot.tokens.balance(ALICE) == 10
    assert shop.store.events_since <= api.event_list[0]["created"]  # still asked for
    broken = False
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 0


# --- 6: a price taken off sale ------------------------------------------------------------

def test_a_price_taken_off_sale_still_gives_what_was_paid_for(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    sid = run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))["id"]
    api.pay(sid, 500)
    del shop.packs[TEN]
    assert run(shop.check(sid)) == "done"
    assert bot.tokens.balance(ALICE) == 10 and not shop.store.pending
    assert shop._pack_name(shop.store.purchases[sid]) == "10 tokens"


def test_an_unknown_price_tells_the_buyer_and_the_admins_once(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    people = with_inboxes(bot)
    bot.status_dm_ids = {ADMIN}
    s = run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))
    for key in ("tokens", "pack"):  # a checkout from before they were on it
        del api.sessions[s["id"]]["metadata"][key]
    api.pay(s["id"], 500)
    pack = shop.packs.pop(TEN)

    async def press():
        who = Clicker(ALICE, guild)
        await PayView(shop, s, pack).paid(who)
        return who.replies[-1][0]

    assert "An admin has been told" in run(press())
    run(shop.poll())
    assert len(people[ADMIN].dms) == 1 and s["id"] in people[ADMIN].dms[0][0]
    assert not shop.store.pending and not bot.tokens.known(ALICE)
    shop.packs[TEN] = pack  # back in STRIPE_PRICES: given by itself
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 10
