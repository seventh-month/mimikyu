"""Making the bot personal and worth paying for: free screenshot scans (a token builds), each
member's history (/mybases), Town Hall level (/townhall) and new-base alerts, referrals
(/refer), the share card, and the shop message's proof, picture and try-it line."""

import asyncio
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from basebot import brag, stats, voice
from basebot.layout import Building, Layout
from basebot.members import Members
from test_shop import ALICE, BOB, TEN, buyer, make_shop
from test_tokens import ADMIN, Attachment, Replies, Scanner, base, interaction, make_bot, user

TH16 = "https://link.clashofclans.com/en?action=OpenLayout&id=TH16%3AHV%3AAAAA"
TH17 = "https://link.clashofclans.com/en?action=OpenLayout&id=TH17%3AHV%3ABBBB"


def run(coro):
    return asyncio.run(coro)


def png(w=800, h=600) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), "#3a6b2a").save(out, format="PNG")
    return out.getvalue()


# --- what's kept about a member ----------------------------------------------------------

def test_members_keep_history_town_hall_free_scans_and_referrals(tmp_path):
    path = tmp_path / "m.json"
    m = Members(path)
    m.record_build(ALICE, "Ring base", TH16, minutes=12, on_target=95, pieces=100, now=1000)
    m.record_build(ALICE, "Anti-3", TH17, minutes=8, on_target=50, pieces=50, now=2000)
    m.record_build(ALICE, "Ring base", TH16, now=3000)  # Save & share again later: keeps the build's numbers
    [newest, older] = m.history(ALICE)
    assert newest.link == TH16 and newest.at == 3000 and newest.minutes == 12 and newest.share == 0.95
    assert older.title == "Anti-3"
    r = m.record(ALICE)
    assert (r.bases, r.minutes, r.on_target, r.pieces) == (2, 20, 145, 150)

    m.set_th(ALICE, 16, alerts=True)
    m.set_th(BOB, 16)
    assert m.th(ALICE) == 16 and m.alerts(ALICE) and not m.alerts(BOB) and m.watching(16) == [ALICE]
    m.set_th(BOB, 99)
    assert m.th(BOB) == 19  # kept to real levels

    assert m.use_free(BOB, 2, now=0) and m.use_free(BOB, 2, now=0) and not m.use_free(BOB, 2, now=0)
    m.give_back_free(BOB, now=0)
    assert m.free_used(BOB, now=0) == 1 and m.free_used(BOB, now=86400) == 0  # a new day

    m.set_referrer(BOB, ALICE)
    assert m.pay_referral(BOB) == ALICE and m.pay_referral(BOB) is None  # once
    assert m.referrals(ALICE) == 1

    again = Members(path)
    assert again.history(ALICE) == m.history(ALICE) and again.th(ALICE) == 16 and again.referrals(ALICE) == 1
    m.set_th(ALICE, None)
    assert m.th(ALICE) is None and not m.alerts(ALICE)
    path.write_text("{oops")
    with pytest.raises(SystemExit, match="broken"):
        Members(path)


def test_track_record_reads_well():
    assert voice.track_record(0, 0, None) == ""
    assert voice.track_record(1, 0.4, None) == "**1** base copied"
    assert voice.track_record(6, 95, 0.971) == ("**6** bases copied · **1 h 35 min** of building done for you · "
                                                "**97%** of pieces on target")
    assert voice.hours(120) == "2 h" and voice.hours(59) == "59 min"
    assert voice.scanned(lambda lines: lines[0]) == voice.SCANNED[0]


# --- free scans, for members without tokens ------------------------------------------------------------

def free_bot(tmp_path, monkeypatch, per_day=2):
    import basebot.bot as botmod

    scanner = Scanner()
    bot, main = make_bot(tmp_path, scanner)
    bot.free_scans = per_day
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    return bot, main, scanner


def scan(bot, u):
    import basebot.bot as botmod

    i = interaction(u)
    run(botmod.scan_command(bot, i, Attachment()))
    return i


def test_every_scan_takes_a_token_even_with_free_scans_on(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main, scanner = free_bot(tmp_path, monkeypatch)
    bot.tokens.give(ALICE, 3)
    assert not botmod.on_trial(bot, user(ALICE))
    for left in (2, 1):  # built or not, each new scan takes one
        i = scan(bot, user(ALICE))
        assert bot.tokens.balance(ALICE) == left and f"**{left}** left" in i.response.sent[-1]
        assert "Build it" in i.response.sent[-1]
    assert bot.members.free_used(ALICE) == 0

    async def fake_start(bot_, interaction_, layout, title, resume=None, service=None):
        bot_.started_by[main] = interaction_.user.id
        return True

    monkeypatch.setattr(botmod, "_start_build", fake_start)
    i = interaction(user(ALICE))
    assert run(botmod.start_build(bot, i, base(), "t", ticket=None))
    assert bot.tokens.balance(ALICE) == 0 and "Used 1 token" in i.response.sent[-1]

    # a replay link scan takes one too
    bot.tokens.give(ALICE, 1)
    ticket, charged = run(botmod.pay_for_scan(bot, interaction(user(ALICE)), replay=True))
    assert charged and ticket.user == ALICE and bot.tokens.balance(ALICE) == 0
    again, charged = run(botmod.pay_for_scan(bot, interaction(user(ALICE)), ticket))  # its rescan: still covered
    assert again is ticket and not charged

    # out of tokens now, new screenshots in her Rescan are free and aren't one of today's free scans
    async def new_shots():
        modal = botmod.RescanModal(bot, Attachment(), "t", ALICE, ticket)
        modal.upload = SimpleNamespace(values=[Attachment()])
        modal.name = SimpleNamespace(value="t")
        await modal.on_submit(interaction(user(ALICE)))
    run(new_shots())
    assert bot.members.free_used(ALICE) == 0 and bot.tokens.balance(ALICE) == 0

    bot.free_scans = 0  # off: the same for members with tokens
    bot.tokens.give(ALICE, 1)
    _, charged = run(botmod.pay_for_scan(bot, interaction(user(ALICE))))
    assert charged


def test_people_without_tokens_get_a_few_free_scans_a_day(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main, scanner = free_bot(tmp_path, monkeypatch)
    assert botmod.on_trial(bot, user(BOB)) and not bot.may_scan(user(BOB))
    i = scan(bot, user(BOB))
    assert "Free scan" in i.response.sent[-1] and "1 left today" in i.response.sent[-1]
    scanner.fail = True
    scan(bot, user(BOB))  # read nothing: doesn't count
    assert bot.members.free_used(BOB) == 1
    scanner.fail = False
    scan(bot, user(BOB))
    i = scan(bot, user(BOB))
    assert "used today's 2 free scans" in i.response.sent[-1] and bot.members.free_used(BOB) == 2

    i = interaction(user(BOB))  # replay links aren't free
    assert not run(botmod.replay_scan(bot, i, "https://link.clashofclans.com/en?action=OpenReplay&id=x"))
    assert "Free scans are for screenshots" in i.response.sent[-1]

    # Build it on a free scan: points at the shop
    bot.shop = SimpleNamespace(buy_channel_id=900, _shop_link=lambda: "https://discord.com/channels/5/900",
                               spots_line=lambda: "Only **2** of 5 spots left.", guild=lambda: None)
    i = interaction(user(BOB))
    assert not run(botmod.start_build(bot, i, base(), "t"))
    assert "takes a token" in i.response.sent[-1] and "<#900>" in i.response.sent[-1]
    assert "2** of 5 spots" in i.response.sent[-1]

    assert not botmod.on_trial(bot, user(ADMIN))  # admins and the whitelist never need free scans
    bot.free_scans = 0
    assert not botmod.on_trial(bot, user(BOB))


# --- history, share card -------------------------------------------------------------------

def test_a_saved_build_goes_in_the_members_history_with_a_share_card(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    run(botmod.remember_link(bot, base(), TH16, "Ring", ALICE, None, botmod.BuildNumbers(11.0, 9, 10)))
    [b] = bot.members.history(ALICE)
    assert (b.title, b.link, b.minutes, b.on_target, b.pieces) == ("Ring", TH16, 11.0, 9, 10)
    e = botmod.mybases_embed(bot, user(ALICE))
    text = str(e.to_dict())
    assert "Ring" in text and TH16 in text and "90% on target" in text and "/townhall" in text
    assert "Nothing built" in str(botmod.mybases_embed(bot, user(BOB)).to_dict())

    async def make():
        return botmod.ResultView(bot, TH16, "Ring", png(), botmod.BuildNumbers(11.0, 9, 10))

    view = run(make())
    assert [getattr(c, "label", None) for c in view.children] == ["Share card", "Open in Clash of Clans"]
    got = []

    class Followup:
        async def send(self, text=None, ephemeral=False, file=None, **kw):
            got.append((text, file))

    async def defer(**kw):
        pass

    bot.share_url = "https://discord.gg/mimikyu"
    i = SimpleNamespace(user=user(ALICE), response=SimpleNamespace(defer=defer), followup=Followup())
    run(view.card.callback(i))
    [(text, file)] = got
    assert TH16 in text and "discord.gg/mimikyu" in text and file.filename.endswith(".png")

    async def no_picture():  # a build with no picture: no card
        return botmod.ResultView(bot, TH16, "t", b"")

    assert [getattr(c, "label", None) for c in run(no_picture()).children] == ["Open in Clash of Clans"]


def test_share_card_is_the_build_with_a_band_under_it():
    card = Image.open(io.BytesIO(brag.card_png(png(800, 600), "Ring base", 12.4, 95, 100, "https://discord.gg/x")))
    assert card.width == brag.WIDTH and card.height == 900 + 190
    plain = Image.open(io.BytesIO(brag.card_png(png(1600, 1200), "")))  # no numbers or link: still fine
    assert plain.width == brag.WIDTH


# --- Town Hall ------------------------------------------------------------------------------

def library_with_two_levels(bot):
    a = bot.library.save(Layout(buildings=[Building("cannon", 1, 1)]), TH16, "Sixteen", ADMIN)
    b = bot.library.save(Layout(buildings=[Building("archer_tower", 20, 20)]), TH17, "Seventeen", ADMIN)
    return a, b


def test_bases_opens_on_your_town_hall(tmp_path):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    a, b = library_with_two_levels(bot)
    every = bot.library.all()
    assert botmod.base_th(a) == 16 and botmod.base_th(b) == 17
    assert botmod.bases_for(bot, ALICE, every) == (every, "")  # nothing set: all of them
    assert "Town Hall **16** set" in botmod.townhall_text(bot, ALICE, 16, None, False)
    shown, note = botmod.bases_for(bot, ALICE, every)
    assert [s.title for s in shown] == ["Sixteen"] and "TH16" in note
    assert botmod.bases_for(bot, ALICE, every, every=True)[0] == every
    assert [s.title for s in botmod.bases_for(bot, ALICE, every, th=17)[0]] == ["Seventeen"]
    assert botmod.bases_for(bot, ALICE, every, th=12)[0] == []
    bot.members.set_th(ALICE, 12)
    assert botmod.bases_for(bot, ALICE, every)[0] == every  # none at hers: all, saying so
    assert "alerts **off**" in botmod.townhall_text(bot, ALICE, None, None, False)
    assert "Forgotten" in botmod.townhall_text(bot, ALICE, None, None, True) and bot.members.th(ALICE) is None


def test_new_bases_alert_the_members_who_asked(tmp_path):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    inboxes = {}

    class Inbox:
        def __init__(self):
            self.dms = []

        async def send(self, text=None, **kw):
            self.dms.append(text)

    bot.get_user = lambda uid: inboxes.setdefault(uid, Inbox())
    bot.members.set_th(ALICE, 16, alerts=True)
    bot.members.set_th(BOB, 16)  # no alerts asked for
    a, b = library_with_two_levels(bot)
    assert run(botmod.alert_new_bases(bot, [a, b])) == 1
    [dm] = inboxes[ALICE].dms
    assert "New TH16 base" in dm and "Sixteen" in dm and TH16 in dm and "Seventeen" not in dm
    assert BOB not in inboxes


# --- referrals and the shop message ------------------------------------------------------------

def buy(shop, api, guild, uid):
    s = run(shop.checkout(buyer(uid, guild), shop.packs[TEN]))
    api.pay(s["id"], 500)
    run(shop.check(s["id"]))


def test_referrer_gets_a_token_when_their_friend_first_buys(tmp_path):
    from basebot.bot import refer_text

    bot, shop, api, guild = make_shop(tmp_path)
    bot.referral_tokens = 1
    alice, bob = guild.get_member(ALICE), guild.get_member(BOB)
    assert "hasn't bought" in refer_text(bot, bob, alice)  # only buyers earn rewards
    buy(shop, api, guild, ALICE)
    assert "yourself" in refer_text(bot, alice, alice)
    assert "first purchase" in refer_text(bot, alice, bob)  # she's bought already
    assert "Got it" in refer_text(bot, bob, alice)
    buy(shop, api, guild, BOB)
    assert bot.tokens.balance(ALICE) == 11 and bot.members.referrals(ALICE) == 1
    ch = guild.channels[shop.store.channels[ALICE]]
    assert any("free token" in (text or "") for text, _ in ch.sent)
    buy(shop, api, guild, BOB)  # his second purchase: no second reward
    assert bot.tokens.balance(ALICE) == 11


def test_shop_message_sells_it(tmp_path):
    from basebot import buy as shopmod

    bot, shop, api, guild = make_shop(tmp_path)
    e = shopmod.front_embed(shop)
    text = str(e.to_dict())
    assert "never touched" in text and "So far" not in text and "Try it free" not in text and "refer" not in text
    shop.proof = stats.Stats(builds=4)
    assert "So far" not in str(shopmod.front_embed(shop).to_dict())  # too few to boast about
    import time
    t = time.time()
    shop.proof = stats.Stats(builds=1234, minutes=[60.0, 12.0, 14.0, 13.0], on_target=970, pieces=1000,
                             timed=[(t - 30 * 86400, 60.0, 440), (t, 12.0, 440), (t, 14.0, 440), (t, 13.0, 440)])
    shop.library_size = 40
    bot.free_scans, bot.try_channel_id, bot.referral_tokens = 3, 777, 1
    text = str(shopmod.front_embed(shop).to_dict())
    assert "**1,234** bases built" in text and "**97%**" in text and "about **13 min**" in text
    assert "<#777>" in text and "3 free scans a day" in text and "/refer" in text and "**40**" in text
    assert "image" not in shopmod.front_embed(shop).to_dict()
    picture = tmp_path / "demo.png"
    picture.write_bytes(png())
    shop.image = str(picture)
    assert shopmod.front_embed(shop).to_dict()["image"]["url"] == "attachment://shop.png"
    assert shop.image_file().filename == "shop.png"
    shop.image = "https://example.com/demo.png"
    assert shopmod.front_embed(shop).to_dict()["image"]["url"] == "https://example.com/demo.png"
    assert shop.image_file() is None
    shop.store.spot_limit = 50
    assert "Only **50** of 50" in shop.spots_line()


def test_returning_buyers_are_welcomed_back_with_their_record(tmp_path):
    from basebot import buy as shopmod

    bot, shop, api, guild = make_shop(tmp_path)
    member = guild.get_member(ALICE)
    first = shopmod.welcome_embed(shop, member, shop.packs[TEN], pick=lambda lines: lines[0])
    assert first.title == "Welcome to Mimikyu \N{GHOST}" and voice.WELCOME[0] in first.description
    bot.members.record_build(ALICE, "Ring", TH16, minutes=30, on_target=9, pieces=10)
    back = shopmod.welcome_embed(shop, member, shop.packs[TEN], pick=lambda lines: lines[0])
    assert back.title.startswith("Welcome back") and "**1** base copied" in back.description
    assert "/mybases" in shop.out_text(uid=ALICE) and "**1** base copied" in shop.out_text(uid=ALICE)


def test_build_time_is_how_long_a_full_base_takes_now():
    day = 86400
    now = 100 * day
    old_and_slow = [(now - 30 * day, m, 440) for m in (45.0, 60.0, 65.0, 35.0)]
    tests = [(now, 5.0, 0), (now, 6.0, 3)]  # tiny test builds don't count
    st = stats.Stats(timed=old_and_slow + tests + [(now - day, 12.0, 440), (now, 17.0, 440), (now, 13.0, 445)])
    assert st.typical_minutes(now) == 13.0  # last week's full builds only
    st = stats.Stats(timed=old_and_slow + [(now - 20 * day, 20.0, 440)])  # nothing lately: the newest few
    assert st.typical_minutes(now) == 45.0
    assert stats.Stats(timed=tests).typical_minutes(now) is None
