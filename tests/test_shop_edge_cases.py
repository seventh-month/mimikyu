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


# --- 7: partial refunds -------------------------------------------------------------------

def test_a_partial_refund_takes_its_share_and_later_ones_still_count(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    sid = buy(shop, api, guild, ALICE)  # 10 tokens for £5
    ch = guild.channels[shop.store.channels[ALICE]]
    event(api, REFUND, sid, 40)  # 40p is under one token (50p): nothing to take
    run(shop.poll())
    p = shop.store.purchases[sid]
    assert bot.tokens.balance(ALICE) == 10 and p["status"] == "paid" and p["refunded"] == 40
    event(api, REFUND, sid, 190)  # £1.90 in all: 3.8 tokens, rounded down
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 7 and "partly refunded: 3 unused tokens removed" in ch.sent[-1][0]
    assert shop.store.refund_quote(sid, 7) == (310, 7)  # never more than what's left of the payment
    event(api, REFUND, sid, 190)  # the same total again: nothing new
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 7
    event(api, DISPUTE, sid)
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 0 and p["status"] == "disputed" and p["tokens_removed"] == 10


def test_a_partial_refund_only_takes_unused_tokens(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    sid = buy(shop, api, guild, ALICE)
    bot.tokens.set(ALICE, 2)  # 8 used
    event(api, REFUND, sid, 250)  # half: 5 tokens, but only 2 are left
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 0
    event(api, REFUND, sid, 500)
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 0 and shop.store.purchases[sid]["status"] == "refunded"


def test_a_partial_refund_keeps_a_season_pass_and_a_full_one_ends_it(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    shop.store.season_end = datetime.now(timezone.utc) + timedelta(days=20)
    sid = buy(shop, api, guild, BOB, PASS, 2000)
    event(api, REFUND, sid, 500, amount=2000)
    run(shop.poll())
    assert bot.tokens.has_pass(BOB)
    event(api, REFUND, sid, 2000, amount=2000)
    run(shop.poll())
    assert not bot.tokens.has_pass(BOB) and shop.store.purchases[sid]["status"] == "refunded"


# --- 8: referral rewards ------------------------------------------------------------------

def referred(tmp_path):
    """Alice (a customer) referred Bob, who just made his first purchase."""
    from basebot.bot import refer_text

    bot, shop, api, guild = make_shop(tmp_path)
    bot.referral_tokens = 1
    buy(shop, api, guild, ALICE)
    refer_text(bot, guild.get_member(BOB), guild.get_member(ALICE))
    sid = buy(shop, api, guild, BOB)
    assert bot.tokens.balance(ALICE) == 11 and bot.members.referrals(ALICE) == 1
    return bot, shop, api, guild, sid


@pytest.mark.parametrize("kind", [REFUND, DISPUTE])
def test_a_refunded_first_purchase_takes_the_referral_tokens_back(tmp_path, kind):
    bot, shop, api, guild, sid = referred(tmp_path)
    if kind == REFUND:
        event(api, REFUND, sid, 250)  # only part of it: a real purchase, the reward stays
        run(shop.poll())
        assert bot.tokens.balance(ALICE) == 11
    event(api, kind, sid, 500 if kind == REFUND else None)
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 10 and bot.members.referrals(ALICE) == 0
    assert "taken back" in guild.channels[shop.store.channels[ALICE]].sent[-1][0]
    event(api, DISPUTE, sid)
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 10  # once
    buy(shop, api, guild, BOB)
    assert bot.tokens.balance(ALICE) == 10  # and buying again doesn't earn it a second time


def test_slash_refund_then_chargeback_takes_the_referral_tokens_back(tmp_path):
    bot, shop, api, guild, sid = referred(tmp_path)
    bot.tokens.spend(BOB)  # one used: /refund gives back £4.50, so the purchase still counts

    async def press():
        who = Clicker(ADMIN, guild)

        async def edit(**kw):
            pass

        who.response.edit_message = who.edit_original_response = edit
        await RefundView(shop, sid, BOB, 450).go.callback(who)

    run(press())
    assert bot.tokens.balance(BOB) == 0 and bot.tokens.balance(ALICE) == 11
    event(api, REFUND, sid, 450)  # Stripe reports that same refund: nothing new
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 11
    event(api, DISPUTE, sid)
    run(shop.poll())
    assert bot.tokens.balance(ALICE) == 10 and shop.store.purchases[sid]["status"] == "disputed"


# --- 9: tokens from an admin come with a channel ------------------------------------------

def give(bot, uid, n=3, how="give"):
    from basebot.bot import tokens_change

    asker = SimpleNamespace(user=SimpleNamespace(id=ADMIN))
    return run(tokens_change(bot, asker, how, SimpleNamespace(id=uid, roles=[], guild=None), n))


def not_found():
    import discord

    return discord.NotFound(SimpleNamespace(status=404, reason="Not Found"), {"code": 10007, "message": "Unknown Member"})


class Gone:
    """Makes a guild's fetch_member say these members aren't in it."""

    def __init__(self, guild, *uids):
        self.uids, real = set(uids), guild.fetch_member

        async def fetch_member(uid):
            if uid in self.uids:
                raise not_found()
            return await real(uid)

        guild.fetch_member = fetch_member


def test_tokens_give_opens_a_channel(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    text = give(bot, ALICE)
    ch = guild.channels[shop.store.channels[ALICE]]
    assert f"Opened {ch.mention}" in text and ALICE in ch.perms
    embed = ch.sent[-1][1]
    assert "You have **3 tokens**" in embed.description and "purchase" not in embed.description
    assert "Opened" not in give(bot, ALICE) and len(guild.channels) == 2  # has one now

    del guild.channels[ch.id]  # deleted by hand: a new one
    assert "Opened" in give(bot, ALICE, how="set")
    assert shop.store.channels[ALICE] in guild.channels

    Gone(guild, BOB)
    assert "aren't in the shop's server" in give(bot, BOB) and BOB not in shop.store.channels


def test_joining_the_waitlist_with_tokens_but_no_channel_opens_it(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    shop.store.spot_limit = 1
    bot.tokens.give(ALICE, 2)  # given before channels came with them
    on, text = run(shop.join_waitlist(guild.get_member(ALICE)))
    assert not on and "in your channel" in text and shop.channel_of(ALICE) is not None


# --- 10: topping up to keep the channel ---------------------------------------------------

def test_the_closing_notice_doesnt_promise_a_spot(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    with_inboxes(bot)
    buy(shop, api, guild, ALICE)
    ch = guild.channels[shop.store.channels[ALICE]]
    bot.tokens.set(ALICE, 0)
    run(shop.wind_down(ALICE))
    assert "Top up below to keep it." in ch.sent[-1][1].description
    shop.store.spot_limit = 1
    run(shop.wind_down(ALICE))
    text = ch.sent[-1][1].description
    assert "while a spot is free" in text and "/waitlist join" in text


# --- 11: members who leave ----------------------------------------------------------------

def leave(bot, guild, uid):
    run(bot.on_member_remove(SimpleNamespace(id=uid, guild=guild)))


def test_leaving_frees_the_spot_and_closes_the_channel_but_keeps_the_tokens(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    shop.store.spot_limit = 1
    buy(shop, api, guild, ALICE)
    ch = guild.channels[shop.store.channels[ALICE]]
    run(bot.on_member_remove(SimpleNamespace(id=ALICE, guild=SimpleNamespace(id=1))))  # another server
    assert shop.full
    leave(bot, guild, ALICE)
    assert shop.spots_free() == 1 and bot.tokens.balance(ALICE) == 10
    now = now_ts()
    assert run(shop.close_due(now)) == [] and not ch.deleted
    assert run(shop.close_due(now + CLOSE_AFTER + 5)) == [ALICE] and ch.deleted

    run(bot.on_member_join(SimpleNamespace(id=ALICE, guild=guild)))  # back: their tokens still count
    assert shop.full and shop.channel_of(ALICE) is not None and not shop.store.left


def test_a_leavers_channel_waits_for_the_build_in_it(tmp_path):
    from basebot.bot import build_ledger

    bot, shop, api, guild = make_shop(tmp_path)
    buy(shop, api, guild, ALICE)
    ch = guild.channels[shop.store.channels[ALICE]]
    leave(bot, guild, ALICE)
    late = now_ts() + 10 * CLOSE_AFTER
    build_ledger(bot).run("main", ADMIN, ch.id, 1, "someone else's build, in her channel")
    assert run(shop.close_due(late)) == [] and not ch.deleted
    build_ledger(bot).ran("main")
    key = build_ledger(bot).paid(ALICE, "her build, getting ready", ch.id)
    assert run(shop.close_due(late)) == []
    build_ledger(bot).settled(key)
    assert run(shop.close_due(late)) == [ALICE]


def test_the_hourly_check_finds_who_left_and_who_came_back(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    buy(shop, api, guild, ALICE)
    buy(shop, api, guild, BOB)
    gone = Gone(guild, ALICE)
    shop.left_due = 0
    run(shop.sweep())
    assert set(shop.store.left) == {ALICE} and shop.holders() == {BOB}
    gone.uids.clear()
    run(shop.sweep())
    assert ALICE in shop.store.left  # not looked at again yet
    shop.left_due = 0
    run(shop.sweep())
    assert not shop.store.left and ALICE not in shop.store.closing

    st = ShopStore(tmp_path / "s.json")
    st.left[ALICE] = 5
    st.save()
    assert ShopStore(tmp_path / "s.json").left == {ALICE: 5}


# --- 12: channels that never closed, and checkouts holding spots --------------------------

def test_channels_close_after_tokens_remove_and_when_a_pass_runs_out(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    people = with_inboxes(bot)
    shop.store.season_end = datetime.now(timezone.utc) + timedelta(days=5)
    buy(shop, api, guild, ALICE)
    buy(shop, api, guild, BOB, PASS, 2000)
    run(shop.sweep())
    assert not shop.store.closing  # both still have something
    bot.tokens.passes[BOB] = datetime.now(timezone.utc) - timedelta(seconds=1)
    give(bot, ALICE, 0, how="remove")
    run(shop.sweep())
    assert set(shop.store.closing) == {ALICE, BOB} and not people
    said = {u: guild.channels[shop.store.channels[u]].sent[-1][1].description for u in (ALICE, BOB)}
    assert "access to building" in said[ALICE] and "season pass has ended" in said[BOB]
    assert sorted(run(shop.close_due(now_ts() + CLOSE_AFTER + 5))) == [ALICE, BOB]


def test_the_sweep_leaves_whitelisted_members_and_builds_getting_ready_alone(tmp_path):
    from basebot.bot import build_ledger

    bot, shop, api, guild = make_shop(tmp_path)
    buy(shop, api, guild, ALICE)
    buy(shop, api, guild, ADMIN)
    bot.tokens.set(ALICE, 0)
    bot.tokens.set(ADMIN, 0)
    key = build_ledger(bot).paid(ALICE, "her last token", 0)  # taken; the game's being got ready
    run(shop.sweep())
    assert not shop.store.closing
    build_ledger(bot).settled(key)
    shop.sweep_due = 0
    run(shop.sweep())
    assert set(shop.store.closing) == {ALICE}


def test_a_channel_isnt_deleted_while_its_owner_is_at_the_checkout(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    with_inboxes(bot)
    buy(shop, api, guild, ALICE)
    bot.tokens.set(ALICE, 0)
    run(shop.wind_down(ALICE, now=1000))
    s = run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))
    assert run(shop.close_due()) == []
    api.sessions[s["id"]]["status"] = "expired"  # never paid
    run(shop.poll_pending())  # and its spot is free as soon as Stripe says so
    assert not shop.store.pending and run(shop.close_due()) == [ALICE]
