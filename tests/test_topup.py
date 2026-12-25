"""Topping up from a customer's own channel: Top up buttons on its messages, and a reminder
there when they're down to their last token."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from basebot.buy import TopUpView
from test_shop import ALICE, BOB, PASS, TEN, buyer, make_shop


def run(coro):
    return asyncio.run(coro)


def paid_customer(tmp_path, uid=ALICE):
    bot, shop, api, guild = make_shop(tmp_path)
    s = run(shop.checkout(buyer(uid, guild), shop.packs[TEN]))
    api.pay(s["id"], 500)
    run(shop.check(s["id"]))
    return bot, shop, api, guild, guild.channels[shop.store.channels[uid]]


class Clicker:
    """An interaction for pressing a button: records what the bot replies."""

    def __init__(self, uid, guild):
        self.user, self.guild, self.guild_id = guild.get_member(uid), guild, guild.id
        self.replies = []

        async def defer(**kw):
            pass

        async def send(text=None, **kw):
            self.replies.append((text, kw))

        self.response = SimpleNamespace(defer=defer, send_message=send)
        self.followup = SimpleNamespace(send=send)


def test_customer_channels_get_top_up_buttons(tmp_path):
    bot, shop, api, guild, ch = paid_customer(tmp_path)
    welcome = ch.sent[-1]
    assert "Top up" in str(welcome[1].to_dict())
    view = TopUpView(shop)
    assert [b.custom_id for b in view.children] == [f"shop:topup:{TEN}"]  # no season running: no pass
    assert view.timeout is None  # persistent: works after restarts
    assert {b.custom_id for b in TopUpView(shop, every=True).children} == {f"shop:topup:{TEN}", f"shop:topup:{PASS}"}
    shop.store.season_end = datetime.now(timezone.utc) + timedelta(days=5)
    assert len(TopUpView(shop).children) == 2

    press = Clicker(ALICE, guild)
    run(view.children[0].callback(press))  # Top up: her own Stripe link, privately
    assert "Gives you" in press.replies[-1][1]["embed"].description
    assert len(shop.store.pending) == 1


def test_top_up_when_the_shop_is_full_offers_the_waitlist(tmp_path):
    bot, shop, api, guild, ch = paid_customer(tmp_path)
    shop.store.spot_limit = 1
    bot.tokens.set(ALICE, 0)  # she ran out, and Bob took the spot
    bot.tokens.give(BOB, 1)
    press = Clicker(ALICE, guild)
    run(TopUpView(shop).children[0].callback(press))
    text, kw = press.replies[-1]
    assert "spots are taken" in text and kw["view"].children[0].label == "Join Waitlist"


def test_last_token_reminder(tmp_path):
    bot, shop, api, guild, ch = paid_customer(tmp_path)
    assert not run(shop.remind_low(ALICE))  # 10 left: nothing to say
    bot.tokens.set(ALICE, 1)
    before = len(ch.sent)
    assert run(shop.remind_low(ALICE))
    text, embed = ch.sent[-1]
    assert len(ch.sent) == before + 1 and text == f"<@{ALICE}>" and "1 token left" in embed.title
    assert "waitlist" not in embed.description
    shop.store.spot_limit = 5
    run(shop.remind_low(ALICE))
    assert "your spot goes to the waitlist" in ch.sent[-1][1].description

    bot.tokens.give_pass(ALICE, datetime.now(timezone.utc) + timedelta(days=3))
    assert not run(shop.remind_low(ALICE))  # a season pass: tokens don't matter
    bot.tokens.give(BOB, 1)
    assert not run(shop.remind_low(BOB))  # no channel of his own to remind him in


def test_spending_the_second_last_token_reminds_them(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, shop, api, guild, ch = paid_customer(tmp_path)
    monkeypatch.setattr(botmod, "LOW_REMINDER_DELAY", 0)
    bot.tokens.set(ALICE, 2)

    async def spend_and_wait():
        bot.tokens.spend(ALICE)
        botmod.remind_if_low(bot, ALICE)
        await asyncio.gather(*bot.reminders)

    before = len(ch.sent)
    run(spend_and_wait())
    assert len(ch.sent) == before + 1 and "1 token left" in ch.sent[-1][1].title


def test_out_of_tokens_offers_top_up_in_the_shops_server(tmp_path):
    from basebot.bot import out_of_tokens, top_up_buttons

    bot, shop, api, guild, ch = paid_customer(tmp_path)
    here = SimpleNamespace(guild_id=guild.id)
    assert isinstance(top_up_buttons(bot, here), TopUpView)
    assert top_up_buttons(bot, SimpleNamespace(guild_id=None)) is None  # a DM: no shop there
    assert "top up below" in out_of_tokens(bot, top_up=True)
    assert "buy more in <#" in out_of_tokens(bot)


class Inbox:
    """A member's DMs."""

    def __init__(self, uid):
        self.id, self.dms = uid, []

    async def send(self, text=None, **kw):
        self.dms.append((text, kw))


def with_inboxes(bot):
    people = {}
    bot.get_user = lambda uid: people.setdefault(uid, Inbox(uid))
    return people


def test_last_build_done_thanks_them_and_closes_the_channel_later(tmp_path):
    from basebot.buy import CLOSE_AFTER
    from basebot.tokens import Ticket

    bot, shop, api, guild, ch = paid_customer(tmp_path)
    people = with_inboxes(bot)
    bot.tokens.set(ALICE, 0)
    ticket = Ticket(ALICE)
    bot.open_tickets[ticket.id] = ticket  # her last token paid for a scan she hasn't built yet
    assert not run(shop.wind_down(ALICE, now=1000))
    assert not people.get(ALICE, Inbox(ALICE)).dms and ALICE not in shop.store.closing

    ticket.built = True  # built it: that was the last of it
    assert run(shop.wind_down(ALICE, now=1000))
    [(text, kw)] = people[ALICE].dms
    assert "Thanks for using Mimikyu" in text and "/mybases" in text and "`/bases`" not in text and "any time" in text
    assert f"<t:{1000 + CLOSE_AFTER}:R>" in text and kw["view"].children[0].label == "Go to the shop"
    ping, embed = ch.sent[-1]
    assert ping == f"<@{ALICE}>" and "closes soon" in embed.title and f"<t:{1000 + CLOSE_AFTER}:R>" in embed.description
    assert shop.store.closing == {ALICE: 1000 + CLOSE_AFTER}

    assert run(shop.wind_down(ALICE, now=2000))  # a /resume finished later: countdown restarts, no second DM
    assert len(people[ALICE].dms) == 1 and shop.store.closing[ALICE] == 2000 + CLOSE_AFTER

    assert run(shop.close_due(now=2000 + CLOSE_AFTER - 1)) == []  # not yet
    assert run(shop.close_due(now=2000 + CLOSE_AFTER)) == [ALICE]
    assert ch.deleted and ALICE not in shop.store.channels and not shop.store.closing


def test_buying_again_keeps_the_channel(tmp_path):
    bot, shop, api, guild, ch = paid_customer(tmp_path)
    with_inboxes(bot)
    bot.tokens.set(ALICE, 0)
    assert run(shop.wind_down(ALICE, now=1000))
    bot.tokens.give(ALICE, 5)
    assert run(shop.close_due(now=10 ** 9)) == []
    assert not ch.deleted and ALICE in shop.store.channels and not shop.store.closing


def test_no_countdown_while_they_have_tokens_or_a_pass(tmp_path):
    bot, shop, api, guild, ch = paid_customer(tmp_path)
    people = with_inboxes(bot)
    assert not run(shop.wind_down(ALICE))  # tokens left
    bot.tokens.set(ALICE, 0)
    bot.tokens.give_pass(ALICE, datetime.now(timezone.utc) + timedelta(days=3))
    assert not run(shop.wind_down(ALICE))  # a season pass
    assert not run(shop.wind_down(BOB))  # never bought
    assert not people and not shop.store.closing

    shop.store.spot_limit = 3
    assert "as soon as a spot is free" in shop.out_text() and "/waitlist" in shop.out_text()


def test_bases_is_for_bot_admins_only(tmp_path):
    from basebot.bot import GLOBAL_COMMANDS, help_embed
    from test_shop import ADMIN

    bot, shop, api, guild, ch = paid_customer(tmp_path)
    cmd = bot.tree.get_command("bases")
    assert cmd.default_permissions.administrator and cmd.guild_only and "bases" not in GLOBAL_COMMANDS
    looked = []
    bot.library = SimpleNamespace(all=lambda: looked.append(1) or [])

    def ask(uid):
        sent = []

        async def send_message(text=None, **kw):
            sent.append((text, kw))

        # a server administrator, but that alone doesn't make them a bot admin
        user = SimpleNamespace(id=uid, guild_permissions=SimpleNamespace(administrator=True))
        run(cmd.callback(SimpleNamespace(user=user, guild_id=guild.id,
                                         response=SimpleNamespace(send_message=send_message))))
        [(text, kw)] = sent
        assert kw["ephemeral"]
        return text

    for uid in (ALICE, BOB):  # a paying customer, and someone who never bought
        assert "Only bot admins" in ask(uid)
    assert not looked
    assert "No bases saved yet" in ask(ADMIN) and looked
    assert "`/bases`" not in str(help_embed(bot, SimpleNamespace(id=BOB, roles=[])).to_dict())
