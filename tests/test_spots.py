"""The shop's spot limit and waitlist: full shops swap their buy buttons for Join Waitlist, and
the waitlist is told all at once (a role ping or DMs) when a spot opens."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from basebot.buy import ShopFull, full_text, set_notify, set_spot_limit, spots_text
from basebot.shop import ShopStore
from test_shop import ADMIN, ALICE, BOB, BUY, TEN, FrontChannel, buyer, make_shop

CAROL = 4
ROLE = 1585371734410788994


class Role:
    def __init__(self, rid):
        self.id = rid


class Person:
    """A member with roles, and a DM inbox."""

    def __init__(self, uid):
        self.id, self.name, self.mention = uid, f"user{uid}", f"<@{uid}>"
        self.roles, self.dms = [], []

    async def add_roles(self, role, reason=None):
        self.roles.append(role)

    async def remove_roles(self, role, reason=None):
        self.roles.remove(role)

    async def send(self, text=None, **kw):
        self.dms.append(text)


def make(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    people, role = {}, Role(ROLE)
    guild.get_member = lambda uid: people.setdefault(uid, Person(uid))
    guild.get_role = lambda rid: role if rid == ROLE else None
    bot.get_user = guild.get_member
    shop.waitlist_role_id = ROLE
    front = guild.channels[BUY] = FrontChannel(BUY, guild)
    return bot, shop, api, guild, people, role, front


def posts(front):
    """What the bot posted in the buy channel besides the shop message."""
    return [m for m in front.messages.values() if m.embed is None]


def run(coro):
    return asyncio.run(coro)


def test_spots_are_counted_and_saved(tmp_path):
    bot, shop, api, guild, *_ = make(tmp_path)
    assert shop.spots_free() is None and not shop.full  # no limit by default
    shop.store.spot_limit = 2
    bot.tokens.give(ALICE, 3)
    bot.tokens.give(BOB, 1)
    assert shop.holders() == {ALICE, BOB} and shop.full
    bot.tokens.spend(BOB)  # out of tokens: his spot is free
    assert shop.holders() == {ALICE} and shop.spots_free() == 1
    bot.tokens.give_pass(BOB, datetime.now(timezone.utc) + timedelta(days=3))  # a pass holds one too
    assert shop.full
    bot.tokens.passes[BOB] = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert shop.spots_free() == 1

    st = ShopStore(tmp_path / "s.json")
    st.spot_limit, st.notify = 5, "dm"
    assert st.join_waitlist(CAROL, role_given=True) and not st.join_waitlist(CAROL)
    again = ShopStore(tmp_path / "s.json")
    assert again.spot_limit == 5 and again.notify == "dm" and again.waitlist[CAROL]["role"]


def test_a_full_shop_turns_newcomers_to_the_waitlist(tmp_path):
    bot, shop, api, guild, people, role, front = make(tmp_path)
    shop.store.spot_limit = 1
    s = run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))  # her open checkout holds the spot
    assert shop.full and shop.has_spot(ALICE)
    with pytest.raises(ShopFull):
        run(shop.checkout(buyer(BOB, guild), shop.packs[TEN]))
    api.pay(s["id"], 500)
    run(shop.check(s["id"]))
    run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))  # she can still top up
    assert "Join the waitlist" in full_text(shop)

    run(shop.update_front())  # the shop message: no packs, just Join Waitlist
    msg = front.messages[shop.store.shop_message]
    assert [c.custom_id for c in msg.view.children] == ["shop:waitlist", "shop:me"]
    assert msg.view.children[0].label == "Join Waitlist"
    assert any("Sold out" in f.name for f in msg.embed.fields)


def test_joining_and_leaving_the_waitlist(tmp_path):
    bot, shop, api, guild, people, role, front = make(tmp_path)
    on, text = run(shop.join_waitlist(people.setdefault(BOB, Person(BOB))))
    assert not on and "no waitlist" in text  # no limit
    shop.store.spot_limit = 1
    on, text = run(shop.join_waitlist(people[BOB]))
    assert not on and "free right now" in text  # a spot's free: just buy
    bot.tokens.give(ALICE, 1)
    on, text = run(shop.join_waitlist(guild.get_member(ALICE)))
    assert not on and "already have a spot" in text
    on, text = run(shop.join_waitlist(people[BOB]))
    assert on and BOB in shop.store.waitlist and role in people[BOB].roles and f"<@&{ROLE}>" in text
    assert run(shop.join_waitlist(people[BOB]))[1].startswith("You're already")

    pre = Person(CAROL)
    pre.roles.append(role)  # had the role already: the bot never takes it away
    people[CAROL] = pre
    run(shop.join_waitlist(pre))
    assert run(shop.leave_waitlist(CAROL)) and role in pre.roles
    assert run(shop.leave_waitlist(BOB)) and role not in people[BOB].roles
    assert not run(shop.leave_waitlist(BOB))


def test_an_open_spot_pings_the_role_once(tmp_path):
    bot, shop, api, guild, people, role, front = make(tmp_path)
    shop.store.spot_limit = 1
    bot.tokens.give(ALICE, 1)
    run(shop.join_waitlist(guild.get_member(BOB)))
    run(shop.check_spots())
    assert not posts(front)  # still full
    bot.tokens.spend(ALICE)  # her last token: the spot opens
    run(shop.check_spots())
    assert [m.text for m in posts(front)] and posts(front)[0].text.startswith(f"<@&{ROLE}>")
    assert "A spot just opened" in posts(front)[0].text
    run(shop.check_spots())
    assert len(posts(front)) == 1  # told once

    s = run(shop.checkout(buyer(BOB, guild), shop.packs[TEN]))  # first to buy gets it
    api.pay(s["id"], 500)
    run(shop.check(s["id"]))
    assert BOB not in shop.store.waitlist and role not in people[BOB].roles
    run(shop.check_spots())
    assert shop.full and shop.store.announced_free == 0


def test_dm_mode_messages_everyone_waiting(tmp_path):
    bot, shop, api, guild, people, role, front = make(tmp_path)
    admin = SimpleNamespace(id=ADMIN)
    assert "Only bot admins" in set_spot_limit(bot, SimpleNamespace(id=BOB), 1)
    assert "shop is full" not in set_spot_limit(bot, admin, 1)
    bot.tokens.give(ALICE, 1)
    run(shop.join_waitlist(guild.get_member(BOB)))
    run(shop.join_waitlist(guild.get_member(CAROL)))
    assert "DM" in set_notify(bot, admin, "dm") and shop.store.notify == "dm"
    assert "2** on the waitlist" in spots_text(shop, SimpleNamespace(id=BOB))
    assert "<@3>, <@4>" in spots_text(shop, admin)

    assert "1 has a spot now: 1 free" in set_spot_limit(bot, admin, 2)  # raised: a spot opens
    run(shop.check_spots())
    assert not posts(front) and all("A spot just opened" in people[u].dms[0] for u in (BOB, CAROL))

    set_spot_limit(bot, admin, 0)  # no limit: everyone's told and the waitlist empties
    run(shop.check_spots())
    assert "open again" in people[BOB].dms[-1] and not shop.store.waitlist


def test_spot_commands_are_registered(tmp_path):
    bot, *_ = make(tmp_path)
    names = {c.qualified_name for c in bot.tree.walk_commands()}
    assert {"spots limit", "spots notify", "spots status", "waitlist join", "waitlist leave"} <= names
