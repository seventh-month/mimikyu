"""The Stripe shop: buying, channels, refunds, chargebacks, season passes (Stripe and Discord faked)."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import discord
import pytest

from basebot.shop import Pack, ShopStore, now_ts, parse_prices
from basebot.tokens import Tokens

ADMIN, ALICE, BOB = 1, 2, 3
BUY = 900
TEN, PASS = "price_ten", "price_pass"


def test_parse_prices():
    packs = parse_prices("price_a=10, price_b=season")
    assert packs["price_a"].tokens == 10 and packs["price_b"].season
    with pytest.raises(SystemExit):
        parse_prices("prod_x=10")
    with pytest.raises(SystemExit):
        parse_prices("price_x=lots")
    assert Pack("p", 10, amount=500).cost == "£5.00"


def test_refunds_only_give_back_what_wasnt_used(tmp_path):
    st = ShopStore(tmp_path / "s.json")
    ten = Pack(TEN, 10, amount=500)
    assert st.record("cs_1", ALICE, ten, 500, "gbp", "pi_1")
    assert not st.record("cs_1", ALICE, ten, 500, "gbp", "pi_1")  # once only
    st.purchases["cs_1"]["at"] -= 10  # older
    st.record("cs_2", ALICE, ten, 500, "gbp", "pi_2")
    # 13 tokens left of 20: the newest pack is whole, 3 of the older one are left
    assert st.unused_tokens(ALICE, 13) == {"cs_2": 10, "cs_1": 3}
    assert st.refund_quote("cs_2", 13) == (500, 10)
    assert st.refund_quote("cs_1", 13) == (150, 3)
    st.settle("cs_2", "refunded", 500, 10)
    assert st.refund_quote("cs_2", 3) == (0, 0) and st.unused_tokens(ALICE, 3) == {"cs_1": 3}

    now = datetime.now(timezone.utc)
    st.record("cs_3", BOB, Pack(PASS, season=True, amount=2000), 2000, "gbp", "pi_3", until=now + timedelta(days=30))
    st.purchases["cs_3"]["at"] = int((now - timedelta(days=30)).timestamp())  # half the season gone
    money, tokens = st.refund_quote("cs_3", 0, now)
    assert tokens == 0 and 990 <= money <= 1000
    assert st.refund_quote("cs_3", 0, now + timedelta(days=31)) == (0, 0)  # season over: nothing left

    st.save()
    again = ShopStore(tmp_path / "s.json")
    assert again.purchases == st.purchases and again.by_payment("pi_3")[0] == "cs_3"


def test_season_pass_means_no_tokens(tmp_path):
    from basebot.bot import BaseBot, pays

    tokens = Tokens(None)
    bot = BaseBot(None, None, None, admin_ids=frozenset({ADMIN}), tokens=tokens)
    alice = SimpleNamespace(id=ALICE, roles=[], guild=None)
    tokens.give(ALICE, 1)
    assert pays(bot, alice)
    end = datetime.now(timezone.utc) + timedelta(days=5)
    tokens.give_pass(ALICE, end)
    assert not pays(bot, alice)
    tokens.passes[ALICE] = datetime.now(timezone.utc) - timedelta(seconds=1)  # ended
    assert pays(bot, alice)
    tokens.give_pass(BOB, end)
    assert tokens.known(BOB) and tokens.balance(BOB) == 0  # a pass alone lets them in
    assert tokens.move_passes(end, end + timedelta(days=3)) == 1 and tokens.passes[BOB] == end + timedelta(days=3)


# --- the Discord side, with fakes --------------------------------------------------------

class FakeAPI:
    APP = "basebot"

    def __init__(self):
        self.sessions, self.event_list, self.refunds = {}, [], []

    def price(self, pid):
        return {"active": True, "type": "one_time", "unit_amount": 2000 if pid == PASS else 500,
                "currency": "gbp", "product": {"name": "Season pass" if pid == PASS else "10x Tokens"}}

    def create_checkout(self, **params):
        sid = f"cs_{len(self.sessions) + 1}"
        self.sessions[sid] = {"id": sid, "url": f"https://checkout.stripe.test/{sid}", "status": "open",
                              "payment_status": "unpaid", "metadata": params["metadata"],
                              "expires_at": params["expires_at"], "amount_total": None, "currency": "gbp",
                              "payment_intent": None, "params": params}
        return dict(self.sessions[sid])

    def pay(self, sid, amount):
        self.sessions[sid].update(status="complete", payment_status="paid", amount_total=amount,
                                  payment_intent=f"pi_{sid}")

    def checkout(self, sid):
        return dict(self.sessions[sid])

    def completed_checkouts(self, since):
        return [dict(s) for s in self.sessions.values() if s["status"] == "complete"]

    def events(self, since):
        return list(self.event_list)

    def refund(self, pi, amount, metadata):
        self.refunds.append((pi, amount))
        return {"id": "re_1"}


class Member:
    """Hashable, like a real discord.Member (overwrites are keyed by it)."""

    def __init__(self, uid):
        self.id, self.name, self.mention = uid, f"user{uid}", f"<@{uid}>"


class Channel:
    def __init__(self, cid, name, guild):
        self.id, self.name, self.guild = cid, name, guild
        self.mention = f"<#{cid}>"
        self.sent, self.perms, self.deleted = [], {}, False

    async def send(self, text=None, embed=None, **kw):
        self.sent.append((text, embed))

    async def set_permissions(self, target, overwrite=None, reason=None):
        self.perms[target.id] = overwrite

    async def delete(self, reason=None):
        self.deleted = True
        self.guild.channels.pop(self.id, None)


class Guild:
    def __init__(self):
        self.id = 50
        self.channels = {}
        self.categories = []
        self.default_role = Member(50)
        self.me = Member(99)
        self.me.guild_permissions = discord.Permissions.all()
        self.channels[BUY] = Channel(BUY, "buy", self)

    def get_channel(self, cid):
        return self.channels.get(cid)

    def get_member(self, uid):
        return Member(uid)

    async def fetch_member(self, uid):
        return self.get_member(uid)

    async def create_category(self, name, overwrites=None, reason=None):
        cat = SimpleNamespace(name=name, permissions_for=lambda me: discord.Permissions.all())
        self.categories.append(cat)
        return cat

    async def create_text_channel(self, name, category=None, overwrites=None, topic=None, reason=None):
        ch = Channel(1000 + len(self.channels), name, self)
        ch.perms = {getattr(k, "id", None): v for k, v in (overwrites or {}).items()}
        self.channels[ch.id] = ch
        return ch


def make_shop(tmp_path):
    from basebot.bot import BaseBot, register_shop
    from basebot.buy import Shop

    tokens = Tokens(None)
    bot = BaseBot(None, None, None, admin_ids=frozenset({ADMIN}), tokens=tokens)
    guild = Guild()
    bot.get_channel = guild.get_channel
    api = FakeAPI()
    shop = Shop(bot, api, ShopStore(None), parse_prices(f"{TEN}=10, {PASS}=season"), BUY, "Mimikyu", 77)
    register_shop(bot, shop)
    asyncio.run(shop.load_packs())
    return bot, shop, api, guild


def buyer(uid, guild):
    return SimpleNamespace(user=guild.get_member(uid), guild=guild, guild_id=guild.id)


def test_buying_tokens_opens_a_channel(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    names = {c.name for c in bot.tree.get_commands()}
    assert {"season", "refund"} <= names and "buy" not in names
    assert shop.packs[TEN].name == "10x Tokens" and shop.packs[TEN].cost == "£5.00"

    s = asyncio.run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))
    assert "channel" not in s["metadata"] and len(guild.channels) == 1  # no channel until she's paid
    assert s["params"]["success_url"] == f"https://discord.com/channels/{guild.id}/{BUY}"
    assert s["params"]["allow_promotion_codes"] is True  # discount codes from the Stripe Dashboard
    assert asyncio.run(shop.check(s["id"])) == "unpaid" and bot.tokens.balance(ALICE) == 0
    assert len(guild.channels) == 1 and not guild.categories

    api.pay(s["id"], 500)
    assert asyncio.run(shop.check(s["id"])) == "done"
    ch = guild.channels[shop.store.channels[ALICE]]
    assert ch.name == f"user{ALICE}-scan" and ADMIN in ch.perms
    assert guild.categories[0].name == "Mimikyu"
    assert bot.tokens.balance(ALICE) == 10 and ALICE in ch.perms and shop.store.channels[ALICE] == ch.id
    assert "Welcome to Mimikyu" in ch.sent[-1][1].title and "<@77>" in str(ch.sent[-1][1].to_dict())
    asyncio.run(shop.poll())  # the poll sees the same payment: not counted again
    assert asyncio.run(shop.check(s["id"])) == "done" and bot.tokens.balance(ALICE) == 10

    s2 = asyncio.run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))  # buying again: the same channel
    assert int(s2["metadata"]["channel"]) == ch.id
    assert s2["params"]["success_url"] == f"https://discord.com/channels/{guild.id}/{ch.id}"
    api.pay(s2["id"], 500)
    asyncio.run(shop.poll())  # found by the poll, no button pressed
    assert bot.tokens.balance(ALICE) == 20 and "Thanks!" in ch.sent[-1][0]


def test_unpaid_checkouts_never_get_a_channel(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    s = asyncio.run(shop.checkout(buyer(BOB, guild), shop.packs[TEN]))
    assert len(guild.channels) == 1  # just the buy channel
    shop.store.pending[s["id"]]["expires"] = now_ts() - 600
    api.sessions[s["id"]]["status"] = "expired"
    asyncio.run(shop.poll())
    assert len(guild.channels) == 1 and not shop.store.pending and not bot.tokens.known(BOB)


def test_refund_command_and_chargebacks(tmp_path):
    from basebot.buy import RefundView, refund_quote

    bot, shop, api, guild = make_shop(tmp_path)
    s = asyncio.run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))
    api.pay(s["id"], 500)
    asyncio.run(shop.poll())
    bot.tokens.spend(ALICE)
    bot.tokens.spend(ALICE)  # 8 of 10 left
    sid, money, text = refund_quote(shop, ALICE)
    assert money == 400 and "8 of 10 tokens unused" in text and "£4.00" in text

    edits = []

    class Response:
        async def edit_message(self, **kw):
            edits.append(kw.get("content"))

        async def send_message(self, text, **kw):
            edits.append(text)

    async def press():
        view = RefundView(shop, sid, ALICE, money)
        i = SimpleNamespace(user=SimpleNamespace(id=ADMIN), response=Response())

        async def edit_original_response(content=None, **kw):
            edits.append(content)
        i.edit_original_response = edit_original_response
        await view.go.callback(i)

    asyncio.run(press())
    assert api.refunds == [(f"pi_{s['id']}", 400)] and bot.tokens.balance(ALICE) == 0
    assert "Refunded £4.00" in edits[-1] and shop.store.purchases[sid]["status"] == "refunded"
    assert refund_quote(shop, ALICE) is None
    # Stripe then reports that refund as an event: already settled, nothing more happens
    api.event_list.append({"id": "evt_1", "type": "charge.refunded", "created": now_ts(),
                           "data": {"object": {"payment_intent": f"pi_{s['id']}", "amount_refunded": 400}}})
    asyncio.run(shop.poll())
    assert bot.tokens.balance(ALICE) == 0 and shop.store.seen("evt_1")

    # a chargeback on a season pass ends the pass
    shop.store.season_end = datetime.now(timezone.utc) + timedelta(days=20)
    s = asyncio.run(shop.checkout(buyer(BOB, guild), shop.packs[PASS]))
    api.pay(s["id"], 2000)
    asyncio.run(shop.poll())
    assert bot.tokens.has_pass(BOB)
    api.event_list.append({"id": "evt_2", "type": "charge.dispute.created", "created": now_ts(),
                           "data": {"object": {"payment_intent": f"pi_{s['id']}"}}})
    asyncio.run(shop.poll())
    assert not bot.tokens.has_pass(BOB) and shop.store.purchases[s["id"]]["status"] == "disputed"


def test_season_rules(tmp_path):
    from basebot.buy import ShopError, set_season

    bot, shop, api, guild = make_shop(tmp_path)
    with pytest.raises(ShopError, match="No season"):
        asyncio.run(shop.checkout(buyer(BOB, guild), shop.packs[PASS]))
    admin, bob = SimpleNamespace(id=ADMIN), SimpleNamespace(id=BOB)
    assert "Only bot admins" in set_season(bot, bob, "2099-01-31")
    assert "isn't a date" in set_season(bot, admin, "31/01/2099")
    assert "already over" in set_season(bot, admin, "2000-01-01")
    assert "now ends" in set_season(bot, admin, "2099-01-31")
    s = asyncio.run(shop.checkout(buyer(BOB, guild), shop.packs[PASS]))
    api.pay(s["id"], 2000)
    asyncio.run(shop.poll())
    assert bot.tokens.passes[BOB] == datetime(2099, 2, 1, tzinfo=timezone.utc)
    assert "1 season pass moved" in set_season(bot, admin, "2099-02-28")
    assert bot.tokens.passes[BOB] == datetime(2099, 3, 1, tzinfo=timezone.utc)
    with pytest.raises(ShopError, match="already have"):
        asyncio.run(shop.checkout(buyer(BOB, guild), shop.packs[PASS]))


def test_customer_channels_and_the_buy_channel(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    shop.store.channels[ALICE] = 555

    def where(uid, channel, command="scan"):
        return SimpleNamespace(user=SimpleNamespace(id=uid), guild_id=guild.id, channel_id=channel,
                               channel=SimpleNamespace(), command=SimpleNamespace(qualified_name=command))

    assert bot.channel_allowed(where(ALICE, 555))  # her channel
    assert not bot.channel_allowed(where(ALICE, 123))  # elsewhere in the shop's server
    assert bot.channel_allowed(where(BOB, BUY, "help")) and bot.channel_allowed(where(BOB, BUY, "tokens balance"))
    assert not bot.channel_allowed(where(BOB, BUY, "scan"))
    assert bot.channel_allowed(where(ADMIN, 123))
    assert bot.where_to_use(where(ALICE, 123)) == "Use me in your channel, <#555>."
    assert f"Buy tokens in <#{BUY}>" in bot.where_to_use(where(BOB, 123))


def test_missing_permissions_are_named(tmp_path, caplog):
    from basebot.buy import ShopError

    bot, shop, api, guild = make_shop(tmp_path)
    guild.me.guild_permissions = discord.Permissions(view_channel=True, manage_channels=True, send_messages=True)
    with pytest.raises(ShopError, match="haven't been charged"):
        asyncio.run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))
    assert "Manage Roles" in caplog.text and "Embed Links" in caplog.text
    assert not api.sessions and len(guild.channels) == 1  # no checkout, no channel

    guild.me.guild_permissions = discord.Permissions.all()
    blocked = SimpleNamespace(name="Mimikyu", permissions_for=lambda me: discord.Permissions(view_channel=True))
    guild.categories.append(blocked)  # made by hand, and it shuts the bot out
    with pytest.raises(ShopError):
        asyncio.run(shop.checkout(buyer(ALICE, guild), shop.packs[TEN]))
    assert "category blocks the bot" in caplog.text


def test_stripe_api_converts_stripe_objects():
    """Real Stripe objects (stripe 17) have no .get(): StripeAPI must call .to_dict() first."""
    from basebot.shop import StripeAPI

    class Obj:
        def __init__(self, d):
            self._d = d

        def to_dict(self):
            return dict(self._d)

        def __getattr__(self, name):
            raise AttributeError(f"{name!r} is a dict method, but this is not a dict")

    class Listing:
        def __init__(self, items):
            self.items = items

        def auto_paging_iter(self):
            return iter(self.items)

    sessions = [Obj({"id": "cs_1", "metadata": {"app": "basebot"}}), Obj({"id": "cs_2", "metadata": {}}),
                Obj({"id": "cs_3", "metadata": None})]
    events = [Obj({"id": "evt_2", "created": 20}), Obj({"id": "evt_1", "created": 10})]
    fake = SimpleNamespace(
        checkout=SimpleNamespace(Session=SimpleNamespace(
            list=lambda **kw: Listing(sessions), retrieve=lambda sid, **kw: Obj({"id": sid}),
            create=lambda **kw: Obj({"id": "cs_new"}))),
        Event=SimpleNamespace(list=lambda **kw: Listing(events)),
        Price=SimpleNamespace(retrieve=lambda pid, **kw: Obj({"id": pid})),
        Refund=SimpleNamespace(create=lambda **kw: Obj({"id": "re_1"})))
    api = StripeAPI.__new__(StripeAPI)
    api.stripe, api.key = fake, "rk_test_x"
    assert [s["id"] for s in api.completed_checkouts(0)] == ["cs_1"]
    assert [e["id"] for e in api.events(0)] == ["evt_1", "evt_2"]
    assert api.checkout("cs_9") == {"id": "cs_9"} and api.price("price_a") == {"id": "price_a"}
    assert api.create_checkout(mode="payment")["id"] == "cs_new"
    assert api.refund("pi_1", 100, {})["id"] == "re_1"


class Message:
    def __init__(self, mid, channel, embed=None, view=None):
        self.id, self.channel, self.embed, self.view, self.pinned = mid, channel, embed, view, False

    async def edit(self, embed=None, view=None):
        self.embed, self.view = embed, view
        self.channel.edits += 1

    async def pin(self, reason=None):
        self.pinned = True


class FrontChannel(Channel):
    def __init__(self, cid, guild):
        super().__init__(cid, "buy", guild)
        self.messages, self.edits = {}, 0

    async def send(self, text=None, embed=None, view=None, **kw):
        m = Message(500 + len(self.messages), self, embed, view)
        m.text = text
        self.messages[m.id] = m
        return m

    async def fetch_message(self, mid):
        if mid not in self.messages:
            raise discord.NotFound(SimpleNamespace(status=404, reason="gone"), "Unknown Message")
        return self.messages[mid]


def test_the_shop_message_stays_up_to_date(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    front = guild.channels[BUY] = FrontChannel(BUY, guild)

    asyncio.run(shop.update_front())
    assert len(front.messages) == 1
    msg = front.messages[shop.store.shop_message]
    assert msg.pinned and "Mimikyu" in msg.embed.title
    buttons = {c.custom_id: c for c in msg.view.children}
    assert set(buttons) == {f"shop:buy:{TEN}", f"shop:buy:{PASS}", "shop:me"}
    assert buttons[f"shop:buy:{PASS}"].disabled  # no season running: the pass can't be bought
    assert msg.view.timeout is None  # persistent: works after restarts

    asyncio.run(shop.update_front())  # nothing changed: left alone
    assert front.edits == 0 and len(front.messages) == 1
    shop.store.season_end = datetime.now(timezone.utc) + timedelta(days=9)
    asyncio.run(shop.update_front())  # a season started: edited in place
    assert front.edits == 1 and not {c.custom_id: c for c in msg.view.children}[f"shop:buy:{PASS}"].disabled
    assert any(f.name == "This season ends" for f in msg.embed.fields)

    front.messages.clear()  # someone deleted it: a new one goes up
    asyncio.run(shop.update_front(force=True))
    assert len(front.messages) == 1 and shop.store.shop_message in front.messages


def test_paying_turns_the_pay_message_into_a_channel_link(tmp_path):
    from basebot.buy import start_purchase

    bot, shop, api, guild = make_shop(tmp_path)
    shown = []

    class Followup:
        async def send(self, text=None, embed=None, view=None, ephemeral=False):
            shown.append(("sent", embed.title if embed else text, view))

    class Response:
        async def defer(self, **kw):
            pass

        async def send_message(self, text, **kw):
            shown.append(("said", text, None))

    async def edit_original_response(embed=None, view=None):
        shown.append(("edited", embed.title, view))

    i = SimpleNamespace(user=guild.get_member(ALICE), guild=guild, guild_id=guild.id, response=Response(),
                        followup=Followup(), edit_original_response=edit_original_response)
    asyncio.run(start_purchase(shop, i, shop.packs[TEN]))
    kind, title, view = shown[-1]
    assert kind == "sent" and "10x Tokens" in title
    assert [c.label for c in view.children][0] == "Pay £5.00"
    sid = next(iter(shop.store.pending))

    asyncio.run(shop.poll_pending())  # not paid yet
    assert shown[-1][0] == "sent"
    api.pay(sid, 500)
    asyncio.run(shop.poll_pending())  # paid: picked up without pressing anything
    kind, title, view = shown[-1]
    ch = shop.store.channels[ALICE]
    assert kind == "edited" and "you're in" in title and view.children[0].url.endswith(f"/{ch}")
    assert bot.tokens.balance(ALICE) == 10 and not shop.waiting

    other = SimpleNamespace(**{**vars(i), "guild_id": 12345})  # some other server
    asyncio.run(start_purchase(shop, other, shop.packs[TEN]))
    assert shown[-1] == ("said", f"Buy in <#{BUY}>.", None)


def test_no_season_pass_on_sale_hides_seasons(tmp_path, monkeypatch):
    import basebot.buy as buy
    from basebot.bot import BaseBot, register_shop

    bot = BaseBot(None, None, None, admin_ids=frozenset({ADMIN}), tokens=Tokens(None))
    guild = Guild()
    front = guild.channels[BUY] = FrontChannel(BUY, guild)
    bot.get_channel = guild.get_channel
    shop = buy.Shop(bot, FakeAPI(), ShopStore(None), parse_prices(f"{TEN}=10"), BUY, "Mimikyu", 77, "coc-token")
    register_shop(bot, shop)
    asyncio.run(shop.load_packs())
    assert not shop.sells_pass
    assert "season" not in {c.name for c in bot.tree.get_commands()}

    asked = []
    monkeypatch.setattr(buy, "ranked_season_end", lambda token: asked.append(token))
    assert not asyncio.run(shop.refresh_season(force=True)) and not asked  # no pass: no need to know

    shop.store.season_end = datetime.now(timezone.utc) + timedelta(days=9)
    asyncio.run(shop.update_front())
    msg = front.messages[shop.store.shop_message]
    assert not any("season" in f.name.lower() for f in msg.embed.fields)
    assert {c.custom_id for c in msg.view.children} == {f"shop:buy:{TEN}", "shop:me"}
    assert "season pass" not in str(buy.welcome_embed(shop, guild.get_member(ALICE), shop.packs[TEN]).to_dict())


def test_shop_messages_say_to_ping_the_support_role(tmp_path):
    from basebot import buy

    bot, shop, api, guild = make_shop(tmp_path)
    member = guild.get_member(ALICE)
    assert "<@77>" in str(buy.front_embed(shop).to_dict())  # no role set: the support member
    shop.support_role_id = 1520801080185983146
    for e in (buy.front_embed(shop), buy.welcome_embed(shop, member, shop.packs[TEN])):
        text = str(e.to_dict())
        assert "<@&1520801080185983146>" in text and "<@77>" not in text
