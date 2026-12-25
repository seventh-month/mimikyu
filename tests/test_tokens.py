"""/tokens: one token is one scan + build, for members who aren't whitelisted."""

import asyncio
from types import SimpleNamespace

import pytest

from basebot.layout import Building, Layout
from basebot.remote_build import BuildNotReady, BuildPool, BuildService
from basebot.tokens import Ticket, Tokens
from basebot.whitelist import Grant, Whitelist

ADMIN, ALICE, BOB, WL = 1, 2, 3, 4


def user(uid):
    return SimpleNamespace(id=uid, roles=[], guild=None, mention=f"<@{uid}>")


class Replies:
    def __init__(self):
        self.sent = []

    async def send_message(self, text=None, ephemeral=False, **kw):
        self.sent.append(text)

    async def defer(self, **kw):
        pass

    async def send(self, text=None, ephemeral=False, embed=None, **kw):
        self.sent.append(text if text is not None else embed.title)


def interaction(u):
    r = Replies()
    return SimpleNamespace(user=u, guild_id=None, response=r, followup=r)


def test_tokens_are_saved(tmp_path):
    path = tmp_path / "t.json"
    t = Tokens(path)
    assert not t.known(ALICE) and t.balance(ALICE) == 0 and not t.spend(ALICE)
    assert t.give(ALICE, 2, by=ADMIN) == 2
    assert t.spend(ALICE) and t.spend(ALICE) and not t.spend(ALICE)
    assert t.known(ALICE) and t.balance(ALICE) == 0  # out of tokens, still known
    t.refund(ALICE)
    assert t.give(ALICE, -5) == 0  # never below 0
    assert t.set(BOB, 3) == 3

    again = Tokens(path)
    assert again.balances == {ALICE: 0, BOB: 3}
    assert [h["why"] for h in again.history] == ["given", "scan", "scan", "refund", "taken", "set"]
    assert again.remove(BOB) and not again.remove(BOB) and not again.known(BOB)
    again.refund(BOB)  # removed: a late refund doesn't bring them back
    assert not again.known(BOB)

    path.write_text("{not json")
    with pytest.raises(SystemExit, match="broken"):
        Tokens(path)


def make_bot(tmp_path, scanner=None, **kw):
    from basebot.bot import BaseBot

    wl = Whitelist(None)
    wl.add(Grant("member", WL))
    tokens = Tokens(None)
    main = BuildService(out_root=tmp_path / "a", name="main")
    return BaseBot(scanner, None, main, admin_ids=frozenset({ADMIN}), whitelist=wl, tokens=tokens, **kw), main


def test_who_pays(tmp_path):
    from basebot.bot import mine, pays, usable

    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    bot.tokens.give(WL, 1)
    assert pays(bot, user(ALICE)) and not pays(bot, user(WL)) and not pays(bot, user(ADMIN))
    assert not pays(bot, user(BOB))  # no tokens: no access at all
    assert bot.may_scan(user(ALICE)) and not bot.may_scan(user(BOB))
    assert usable(bot, user(ALICE)) == [main] and usable(bot, user(BOB)) == []
    assert mine(bot, user(ALICE)) == []  # can't touch builds she didn't start
    bot.started_by[main] = ALICE
    assert mine(bot, user(ALICE)) == [main]
    bot.tokens.spend(ALICE)
    assert bot.may_scan(user(ALICE)) and usable(bot, user(ALICE)) == [main]  # out, but still known


def base():
    return Layout(buildings=[Building("gold_mine", 10, 10)])


class Scanner:
    corner_model = None

    def __init__(self):
        self.fail = False

    def scan(self, path, title):
        from basebot.grid import GridNotFound

        if self.fail:
            raise GridNotFound("no grid")
        return SimpleNamespace(layout=base(), notes=[])


class Attachment:
    filename, size = "a.png", 10

    async def read(self):
        return b"png"


def test_a_scan_takes_a_token_and_covers_its_build(tmp_path, monkeypatch):
    import basebot.bot as botmod

    scanner = Scanner()
    bot, main = make_bot(tmp_path, scanner)
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    bot.tokens.give(ALICE, 2)

    def scan(u, ticket=None):
        i = interaction(u)
        paid = asyncio.run(botmod.pay_for_scan(bot, i, ticket))
        if paid is None:
            return i, None
        asyncio.run(botmod.send_scan(bot, i, Attachment(), "t", None, *paid))
        return i, paid[0]

    scanner.fail = True
    i, ticket = scan(user(ALICE))
    assert bot.tokens.balance(ALICE) == 2 and "Your token was given back." in i.response.sent  # couldn't read it
    scanner.fail = False
    i, ticket = scan(user(ALICE))
    assert bot.tokens.balance(ALICE) == 1 and ticket.user == ALICE and any("Used 1 token" in (t or "") for t in i.response.sent)
    i, again = scan(user(ALICE), ticket)  # a rescan of it: free
    assert again is ticket and bot.tokens.balance(ALICE) == 1
    first = ticket
    i, ticket = scan(user(ALICE))  # a new scan before building the last: takes a token of its own
    assert ticket is not first and ticket.user == ALICE and bot.tokens.balance(ALICE) == 0
    assert first.user == ALICE and not first.built  # the old scan's Build it is still paid for
    i, free = scan(user(WL))  # whitelisted: never pays
    assert free is not None and not free.paid

    # Build it on the paid scan: covered by its ticket, no token needed
    started = []

    async def fake_start(bot_, interaction_, layout, title, resume=None, service=None):
        started.append(interaction_.user.id)
        bot_.started_by[main] = interaction_.user.id
        return True

    monkeypatch.setattr(botmod, "_start_build", fake_start)
    assert asyncio.run(botmod.start_build(bot, interaction(user(ALICE)), base(), "t", ticket=ticket))
    assert ticket.built and started == [ALICE] and bot.tokens.balance(ALICE) == 0
    i = interaction(user(ALICE))  # Build again: the ticket's used, and she has none left
    assert not asyncio.run(botmod.start_build(bot, i, base(), "t", ticket=ticket))
    assert "out of tokens" in i.response.sent[-1] and started == [ALICE]
    i, t2 = scan(user(ALICE), ticket)  # rescanning a built scan is still free, but building it again isn't
    assert t2 is ticket and ticket.built and bot.tokens.balance(ALICE) == 0
    i, t3 = scan(user(ALICE))  # and a new scan takes one
    assert t3 is None and "out of tokens" in i.response.sent[-1]
    assert asyncio.run(botmod.start_build(bot, interaction(user(ALICE)), base(), "t", ticket=first))
    assert started == [ALICE, ALICE] and not bot.open_tickets  # the first scan's own token paid for this one


def test_take_token_and_refund_for_other_commands(tmp_path):
    from basebot.bot import refund_ticket, take_token

    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 2)

    def take(uid):
        i = interaction(user(uid))
        return i, asyncio.run(take_token(bot, i, "leak"))

    (_, one), (_, two) = take(ALICE), take(ALICE)  # never reuses the first one's token
    assert one.paid and two.paid and one is not two and bot.tokens.balance(ALICE) == 0
    assert bot.tokens.history[-1]["why"] == "leak"
    i, none = take(ALICE)
    assert none is None and "out of tokens" in i.response.sent[-1]
    assert refund_ticket(bot, one, "leak failed") and not refund_ticket(bot, one, "leak failed")  # once
    assert bot.tokens.balance(ALICE) == 1 and list(bot.open_tickets) == [two.id]
    two.built = True
    assert not refund_ticket(bot, two, "leak failed") and bot.tokens.balance(ALICE) == 1
    _, free = take(WL)  # whitelisted: nothing taken, nothing to give back
    assert not free.paid and not refund_ticket(bot, free, "leak failed")


def test_a_refunded_scan_isnt_paid_for(tmp_path, monkeypatch):
    import basebot.bot as botmod

    scanner = Scanner()
    bot, main = make_bot(tmp_path, scanner)
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    bot.tokens.give(ALICE, 1)
    scanner.fail = True
    i = interaction(user(ALICE))
    ticket, charged = asyncio.run(botmod.pay_for_scan(bot, i))
    asyncio.run(botmod.send_scan(bot, i, Attachment(), "t", None, ticket, charged))
    assert bot.tokens.balance(ALICE) == 1 and not ticket.paid and not bot.open_tickets
    scanner.fail = False
    i = interaction(user(ALICE))
    ticket, charged = asyncio.run(botmod.pay_for_scan(bot, i))  # the next scan pays normally
    assert charged and bot.tokens.balance(ALICE) == 0


def test_build_takes_a_token_given_back_if_it_cant_start(tmp_path):
    from basebot.bot import start_build

    class Service(BuildService):
        def preflight(self):
            raise BuildNotReady("emulator off")

    from basebot.bot import BaseBot
    svc = Service(out_root=tmp_path, name="main")
    tokens = Tokens(None)
    tokens.give(ALICE, 2)
    bot = BaseBot(None, None, BuildPool([svc]), admin_ids=frozenset({ADMIN}), tokens=tokens)
    i = interaction(user(ALICE))
    assert not asyncio.run(start_build(bot, i, base(), "x"))  # /build from a layout.json
    # a member sees a plain "problem on the bot's side", not the emulator's details
    assert "on its side" in i.response.sent[-2] and "emulator" not in i.response.sent[-2]
    assert tokens.balance(ALICE) == 2  # given back
    assert i.response.sent[-1] == "Your token was given back."
    assert tokens.history[-1]["why"] == "build didn't start"


def test_tokens_command(tmp_path):
    from basebot.bot import balance_text, tokens_change, tokens_text

    bot, main = make_bot(tmp_path)
    assert "tokens" in {c.name for c in bot.tree.get_commands()}

    def run(by, how, who, n=0):
        return asyncio.run(tokens_change(bot, interaction(user(by)), how, user(who), n))

    assert run(ALICE, "give", ALICE, 5) == "Only bot admins can hand out tokens."
    assert "now has **5** tokens" in run(ADMIN, "give", ALICE, 5)
    assert "now has **3** tokens" in run(ADMIN, "take", ALICE, 2)
    assert "has no tokens" in run(ADMIN, "take", BOB, 1)
    assert "now has **1** token." in run(ADMIN, "set", BOB, 1)
    assert "never spend tokens" in run(ADMIN, "give", WL, 1)
    assert f"<@{ALICE}>: **3**" in tokens_text(bot)
    assert "You have **3** tokens" in balance_text(bot, user(ALICE), user(ALICE))
    assert "don't need tokens" in balance_text(bot, user(ADMIN), user(ADMIN))
    assert "Removed" in run(ADMIN, "remove", BOB) and "no tokens to remove" in run(ADMIN, "remove", BOB)
    assert "no tokens" in balance_text(bot, user(BOB), user(BOB))


def test_token_members_only_handle_their_own_builds(tmp_path):
    from basebot.bot import CancelView, share_layout

    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    bot.tokens.give(BOB, 1)
    bot.started_by[main] = ALICE
    assert main.reserve()
    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append(text)

        async def edit_message(self, **kw):
            pass

    class Followup:
        async def send(self, text, ephemeral=False):
            pass

    async def press(uid):
        view = CancelView(bot, main)
        await view.cancel.callback(SimpleNamespace(user=user(uid), response=Response(), followup=Followup()))

    asyncio.run(press(BOB))
    assert "Only whoever started it" in sent[-1] and not main.cancelling
    asyncio.run(press(ALICE))
    assert main.cancelling
    main.release()

    i = interaction(user(BOB))
    assert not asyncio.run(share_layout(bot, i, save=True, service=main))
    assert "haven't started one" in i.response.sent[-1]


def test_a_scans_token_comes_back_if_its_build_cant_start(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path, Scanner())
    bot.tokens.give(ALICE, 1)
    i = interaction(user(ALICE))
    ticket, charged = asyncio.run(botmod.pay_for_scan(bot, i))
    assert charged and bot.tokens.balance(ALICE) == 0

    async def wont_start(*a, **kw):
        return False

    monkeypatch.setattr(botmod, "_start_build", wont_start)
    i = interaction(user(ALICE))
    assert not asyncio.run(botmod.start_build(bot, i, base(), "t", ticket=ticket))
    assert bot.tokens.balance(ALICE) == 1 and i.response.sent[-1] == "Your token was given back."
    assert not ticket.paid and not bot.open_tickets  # the token's back in her balance instead


def test_a_build_that_fails_before_placing_anything_gives_the_token_back(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path, Scanner())
    bot.tokens.give(ALICE, 2)
    edits = []

    class Status:
        async def edit(self, **kw):
            edits.append(kw["embed"].description)

    def run(placed, error):
        def build(*a, **kw):
            main.current = SimpleNamespace(done=placed, total=10, finished=False)
            raise error

        monkeypatch.setattr(main, "build", build)
        payment = botmod.Payment(ALICE, charged=True)
        bot.tokens.spend(ALICE, "build")
        mark = botmod.BUILD_PAYMENT.set(payment)
        try:
            asyncio.run(botmod._run_build(bot, main, Status(), base(), "t", None, user(ALICE)))
        finally:
            botmod.BUILD_PAYMENT.reset(mark)

    run(0, ValueError("game crashed"))  # nothing placed: back
    assert bot.tokens.balance(ALICE) == 2 and "given back" in edits[-1]
    run(0, RuntimeError("no layout slot"))  # "Didn't start": back too
    assert bot.tokens.balance(ALICE) == 2 and "given back" in edits[-1]
    run(4, ValueError("game crashed"))  # part built: kept, /resume carries on for free
    assert bot.tokens.balance(ALICE) == 1 and "given back" not in edits[-1]


def test_a_finished_build_is_saved_and_shared_without_a_button(tmp_path, monkeypatch):
    import basebot.bot as botmod
    from basebot.autobuild import BuildReport, StepResult
    from basebot.remote_build import BuildOutcome

    bot, main = make_bot(tmp_path, Scanner())
    sent, edits, shares = [], [], []
    link = "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AAAAA"

    class Channel:
        async def send(self, *a, **kw):
            sent.append(kw)

    class Status:
        channel = Channel()

        async def edit(self, **kw):
            edits.append(kw["embed"].title)

    outcome = BuildOutcome(BuildReport([StepResult("cannon", 10, 10, "placed")]), "summary", tmp_path, b"", b"", 11.0)
    monkeypatch.setattr(main, "build", lambda *a, **kw: outcome)

    def share(save=False, context=None):
        shares.append(save)
        main.last_leftovers = ["Bomb"]
        return link

    monkeypatch.setattr(main, "share", share)
    bot.auto_share = True
    asyncio.run(botmod._run_build(bot, main, Status(), base(), "t", None, user(ALICE)))
    assert shares == [True]
    assert any("Saving & sharing" in t for t in edits)
    assert link in sent[-1]["embeds"][0].description
    assert [b.url for b in sent[-1]["view"].children] == [link]  # straight into the game, no Save & share

    # Saving fails: the result says why, with the button to try again.
    def fails(save=False):
        main.last_leftovers = []
        raise BuildNotReady("The spanner menu didn't open.")

    monkeypatch.setattr(main, "share", fails)
    asyncio.run(botmod._run_build(bot, main, Status(), base(), "t", None, user(ALICE)))
    view = sent[-1]["view"]
    assert isinstance(view, botmod.SaveShareView) and view.save_share.label == "Try Save & share again"
    assert "Not saved yet" in [f.name.split(" ", 1)[1] for f in sent[-1]["embeds"][0].fields][0]

    # Switched off: the old button, and nothing saved.
    bot.auto_share = False
    shares.clear()
    monkeypatch.setattr(main, "share", share)
    asyncio.run(botmod._run_build(bot, main, Status(), base(), "t", None, user(ALICE)))
    assert shares == [] and sent[-1]["view"].save_share.label == "Save & share"
