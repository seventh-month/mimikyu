"""Edge cases in paying for, queueing, resuming and sharing builds (ISSUES.md, section C)."""

import asyncio
import json
import threading
from types import SimpleNamespace

import discord
import numpy as np
import pytest

from basebot.build_queue import BuildLedger
from basebot.layout import Building, Layout
from basebot.remote_build import SLOT_GONE, BuildNotReady, BuildPool, BuildService
from basebot.tokens import Ticket, Tokens

ADMIN, ALICE, BOB = 1, 2, 3
ROLE = SimpleNamespace(id=500)  # BUILD_ROLE_IDS: members who build for free (like the whitelist)


def base(n=3):
    return Layout(buildings=[Building("gold_mine", 3 + 3 * i, 3) for i in range(n)])


class Said:
    """Everything said to a member: private replies, follow-ups and posts in the channel."""

    def __init__(self):
        self.text, self.views, self.posts = [], [], []

    @property
    def last(self):
        return self.text[-1] if self.text else None


class Channel:
    id = 555

    def __init__(self, said):
        self.said = said

    async def send(self, content=None, **kw):
        self.said.posts.append(content)
        return SimpleNamespace(edit=_noop, channel=self, id=777)


async def _noop(**kw):
    pass


def ask(uid, said, roles=()):
    async def reply(text=None, ephemeral=False, view=None, **kw):
        said.text.append(text)
        said.views.append(view)

    async def edit_message(content=None, **kw):
        said.text.append(content)

    member = SimpleNamespace(id=uid, mention=f"<@{uid}>", name=f"u{uid}", display_name=f"u{uid}",
                             display_avatar=None, roles=list(roles))
    return SimpleNamespace(user=member, channel=Channel(said), channel_id=555, message=None,
                           response=SimpleNamespace(send_message=reply, defer=lambda **kw: asyncio.sleep(0),
                                                    edit_message=edit_message),
                           followup=SimpleNamespace(send=reply))


def paying_bot(tmp_path, *services, admins=frozenset({ADMIN})):
    tokens = Tokens(tmp_path / "tokens.json")
    tokens.give(ALICE, 1)
    bot = __import__("basebot.bot", fromlist=["BaseBot"]).BaseBot(
        None, None, BuildPool(list(services)), admin_ids=admins, tokens=tokens)
    bot.build_state = BuildLedger(tmp_path / "build_state.json")
    return bot, tokens


class NoSetup(BuildService):
    """Records each setup and stops there (nothing is built in these tests)."""
    started: list

    def preflight(self):
        self.started.append(self.name)
        raise BuildNotReady("stopped for the test")

    def preflight_resume(self, resume):
        if resume.gone:
            raise BuildNotReady(resume.gone)
        self.started.append(self.name)
        raise BuildNotReady("stopped for the test")


def service(tmp_path, name="main", cls=NoSetup, **kw):
    svc = cls(out_root=tmp_path / "builds" / name, name=name, **kw)
    svc.started = []
    return svc


def stopped_run(svc, name="20260101-000000", finished=False):
    """A build that stopped part way on ``svc`` (what /resume carries on with)."""
    d = svc.out_root / name
    d.mkdir(parents=True)
    Layout(buildings=[Building("wall", 1, 1), Building("wall", 2, 1)], title="Mine").save(d / "layout.json")
    (d / "build.log").write_text("[1/2] wall -> (1, 1): placed\n")
    (d / "start.png").write_bytes(b"")
    if finished:
        (d / "report.json").write_text(json.dumps({"steps": [
            {"type": "wall", "x": 1, "y": 1, "status": "placed", "note": ""},
            {"type": "wall", "x": 2, "y": 1, "status": "placed", "note": ""}]}))
        (d / "final.png").write_bytes(b"\x89PNG fake")
        (d / "outcome.json").write_text(json.dumps({"minutes": 12.0}))
    return d


# ---- 1. Build it pressed twice ------------------------------------------------------------

def test_build_it_pressed_twice_while_queued_never_gives_a_free_token(tmp_path):
    from basebot.bot import pay_for_scan, start_build

    svc = service(tmp_path)
    bot, tokens = paying_bot(tmp_path, svc)
    said = Said()

    async def scenario():
        ticket, charged = await pay_for_scan(bot, ask(ALICE, said))  # the scan takes her one token
        assert charged and tokens.balance(ALICE) == 0
        assert svc.reserve()  # busy with someone else's build
        first = asyncio.create_task(start_build(bot, ask(ALICE, said), base(), "mine", ticket=ticket))
        await asyncio.sleep(0.05)
        assert len(bot.queue) == 1 and ticket.built  # the scan's token is reserved for this build
        # Pressed again while it waits: refused, nothing taken or given back.
        assert await start_build(bot, ask(ALICE, said), base(), "mine", ticket=ticket) is False
        assert "already" in said.last and tokens.balance(ALICE) == 0 and ticket.paid
        # A new /scan meanwhile doesn't get the waiting build's token either: it costs one.
        assert await pay_for_scan(bot, ask(ALICE, said)) is None
        assert len(bot.build_state.pending) == 1  # kept on disk until the build starts
        svc.release()
        from basebot.bot import kick
        kick(bot)
        assert await asyncio.wait_for(first, 5) is False  # got the account; setup then failed
        return ticket

    ticket = asyncio.run(scenario())
    assert tokens.balance(ALICE) == 1 and not ticket.paid and not ticket.built  # back, once
    assert not bot.build_state.pending


def test_build_it_pressed_twice_with_two_free_accounts_builds_once(tmp_path):
    from basebot.bot import pay_for_scan, start_build

    gate, entered = threading.Event(), threading.Event()

    class Slow(NoSetup):
        def preflight(self):
            self.started.append(self.name)
            entered.set()
            gate.wait(5)
            raise BuildNotReady("stopped for the test")

    online = lambda: ("online", "")  # noqa: E731
    a, b = service(tmp_path, "a", Slow, probe=online), service(tmp_path, "b", Slow, probe=online)
    bot, tokens = paying_bot(tmp_path, a, b)
    said = Said()

    async def scenario():
        ticket, _ = await pay_for_scan(bot, ask(ALICE, said))
        first = asyncio.create_task(start_build(bot, ask(ALICE, said), base(), "mine", ticket=ticket))
        await asyncio.to_thread(entered.wait, 5)
        assert await start_build(bot, ask(ALICE, said), base(), "mine", ticket=ticket) is False
        assert said.last == "That build is already starting (or waiting in the queue)."
        gate.set()
        return await first

    assert asyncio.run(scenario()) is False
    assert a.started + b.started == ["a"]  # one setup only
    assert tokens.balance(ALICE) == 1  # the build didn't start: her token back, once


# ---- 2. A restart -----------------------------------------------------------------------

def test_a_restart_gives_back_the_tokens_of_builds_that_never_started(tmp_path):
    from basebot.bot import BaseBot, CancelView, LeaveQueueButton, recover_builds, start_build

    svc = service(tmp_path)
    bot, tokens = paying_bot(tmp_path, svc)
    tokens.give(BOB, 1)
    said = Said()

    async def before_the_restart():
        assert svc.reserve()  # Bob's build is running on it
        bot.started_by[svc] = BOB
        bot.build_state.starter(svc.key, BOB)
        bot.build_state.run(svc.key, BOB, 555, 4242, "Bob's base")
        waiting = asyncio.create_task(start_build(bot, ask(ALICE, said), base(), "Alice's base"))
        await asyncio.sleep(0.05)
        assert len(bot.queue) == 1 and tokens.balance(ALICE) == 0  # paid on joining
        # ...the bot stops here. What's on disk is all a new start knows.
        saved = json.loads((tmp_path / "build_state.json").read_text())
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return saved

    saved = asyncio.run(before_the_restart())
    assert len(saved["pending"]) == 1 and saved["running"] and saved["started_by"] == {"main": BOB}
    (tmp_path / "build_state.json").write_text(json.dumps(saved))  # as it was when the bot stopped
    tokens_file = json.loads((tmp_path / "tokens.json").read_text())
    tokens_file["balances"][str(ALICE)] = 0
    (tmp_path / "tokens.json").write_text(json.dumps(tokens_file))

    svc2 = service(tmp_path)
    again = BaseBot(None, None, BuildPool([svc2]), admin_ids=frozenset({ADMIN}), tokens=Tokens(tmp_path / "tokens.json"))
    again.build_state = BuildLedger(tmp_path / "build_state.json")
    posts, edits = [], []

    class Card:
        async def edit(self, **kw):
            edits.append(kw)

    class Room:
        async def send(self, text):
            posts.append(text)

        def get_partial_message(self, mid):
            assert mid == 4242
            return Card()
    again.get_channel = lambda cid: Room() if cid == 555 else None
    asyncio.run(recover_builds(again))
    assert again.tokens.balance(ALICE) == 1  # her queued build never started: token back
    assert posts == [f"<@{ALICE}> The bot restarted before your build of **Alice's base** could start. "
                     "Your token was given back. Start it again when you're ready.",
                     f"<@{BOB}> The bot restarted during your build of **Bob's base**. `/resume` carries on from where "
                     "it got to."]
    assert "restarted during this build" in edits[0]["embed"].description and edits[0]["view"] is None
    assert again.started_by[svc2] == BOB  # Bob can still /resume and share his build
    assert not again.build_state.pending and not again.build_state.running
    asyncio.run(recover_builds(again))  # once only
    assert again.tokens.balance(ALICE) == 1 and len(posts) == 2

    # The old buttons answer instead of failing.
    said = Said()
    asyncio.run(LeaveQueueButton(ALICE, 1, again).callback(ask(ALICE, said)))
    assert "not in the queue any more" in said.last and "the bot restarted" in said.last
    view = CancelView(again, svc2, restored=True)
    asyncio.run(view.cancel.callback(ask(BOB, said)))
    assert said.last.startswith("That build isn't running any more") and not svc2.cancelling


def restarted(tmp_path):
    """The bot after a restart: all it knows is what's on disk."""
    from basebot.bot import BaseBot, restore_tickets

    bot = BaseBot(None, None, BuildPool([service(tmp_path)]), admin_ids=frozenset({ADMIN}),
                  tokens=Tokens(tmp_path / "tokens.json"))
    bot.build_state = BuildLedger(tmp_path / "build_state.json")
    restore_tickets(bot)
    return bot


def test_a_paid_scan_that_wasnt_built_survives_a_restart(tmp_path):
    from basebot.bot import has_build_left, pay_for_scan

    bot, tokens = paying_bot(tmp_path, service(tmp_path))
    said = Said()
    first, charged = asyncio.run(pay_for_scan(bot, ask(ALICE, said)))
    assert charged and tokens.balance(ALICE) == 0

    bot = restarted(tmp_path)
    assert has_build_left(bot, ALICE)  # so her channel isn't closed
    again, charged = asyncio.run(pay_for_scan(bot, ask(ALICE, said)))
    assert not charged and again.carried and again.user == ALICE  # the token moved to the new scan
    assert list(bot.build_state.tickets) == [again.id] and again.id != first.id  # and only there

    bot = restarted(tmp_path)  # restarts don't multiply it, or use it up
    assert list(bot.build_state.tickets) == [again.id] and bot.open_tickets[ALICE].id == again.id
    assert bot.tokens.balance(ALICE) == 0


def test_a_restart_never_gives_a_used_or_refunded_token_back_again(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, tokens = paying_bot(tmp_path, service(tmp_path))
    said = Said()

    async def scan():
        return (await botmod.pay_for_scan(bot, ask(ALICE, said)))[0]

    ticket = asyncio.run(scan())  # a scan that read nothing: refunded
    botmod.refund_scan(bot, ticket)
    assert tokens.balance(ALICE) == 1 and not restarted(tmp_path).open_tickets

    ticket = asyncio.run(scan())  # its build doesn't start: refunded
    assert not asyncio.run(botmod.start_build(bot, ask(ALICE, said), base(), "t", ticket=ticket))
    assert tokens.balance(ALICE) == 1 and not restarted(tmp_path).open_tickets

    async def starts(*a, **kw):
        return True
    monkeypatch.setattr(botmod, "_start_build", starts)
    ticket = asyncio.run(scan())  # built: used
    assert asyncio.run(botmod.start_build(bot, ask(ALICE, said), base(), "t", ticket=ticket))
    assert tokens.balance(ALICE) == 0 and not restarted(tmp_path).open_tickets


def test_a_restart_while_a_scans_build_is_queued_gives_one_token_back(tmp_path):
    from basebot.bot import pay_for_scan, recover_builds, start_build

    svc = service(tmp_path)
    bot, tokens = paying_bot(tmp_path, svc)
    said = Said()

    async def before_the_restart():
        ticket, _ = await pay_for_scan(bot, ask(ALICE, said))
        assert svc.reserve()
        waiting = asyncio.create_task(start_build(bot, ask(ALICE, said), base(), "t", ticket=ticket))
        await asyncio.sleep(0.05)
        assert len(bot.queue) == 1
        disk = {f: (tmp_path / f).read_text() for f in ("build_state.json", "tokens.json")}
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return disk

    for name, text in asyncio.run(before_the_restart()).items():  # as it was when the bot stopped
        (tmp_path / name).write_text(text)
    bot = restarted(tmp_path)
    bot.get_channel = lambda cid: Channel(said)
    assert not bot.open_tickets  # the build has the token now...
    asyncio.run(recover_builds(bot))
    assert bot.tokens.balance(ALICE) == 1  # ...and gives it back, once


def test_build_buttons_have_stable_ids(tmp_path):
    from basebot.bot import BaseBot, CancelView, QueueView, SaveShareButton, SaveShareView

    svc = service(tmp_path)
    bot = BaseBot(None, None, BuildPool([svc]), frozenset({ALICE}))
    assert CancelView(bot, svc).cancel.custom_id == "build:cancel:main"
    entry = bot.queue.add(ALICE, "t", 3, [svc])
    assert QueueView(bot, entry).leave.item.custom_id == f"build:leave:{ALICE}:{entry.seq}"
    view = SaveShareView(bot, svc, base(), "t", None, run="20260101-000000")
    cid = view.save_share.custom_id
    assert cid == "build:save:20260101-000000:main" and len(cid) <= 100
    m = SaveShareButton.__discord_ui_compiled_template__.fullmatch(cid)
    assert m["run"] == "20260101-000000" and m["account"] == "main"


# ---- 13. /resume with nothing to resume ----------------------------------------------------

def test_resume_with_nothing_to_resume_never_starts_an_empty_build(tmp_path):
    from basebot.bot import resume_build, start_build

    svc = service(tmp_path)
    bot, tokens = paying_bot(tmp_path, svc)
    said = Said()
    # A paying member who never built (or whose build was before a restart): used to start Layout().
    assert asyncio.run(resume_build(bot, ask(ALICE, said))) is False
    assert said.last.startswith("You don't have a build to carry on with")
    assert svc.started == [] and tokens.balance(ALICE) == 1 and not svc.busy
    # And no empty layout is ever built, however it gets to start_build.
    assert asyncio.run(start_build(bot, ask(ALICE, said), Layout(), "empty")) is False
    assert said.last == "There's nothing to build: the layout is empty." and svc.started == []
    assert tokens.balance(ALICE) == 1


# ---- 14. /resume while the build is still running -------------------------------------------

def test_resume_while_the_build_is_running_doesnt_queue_a_second_go(tmp_path):
    from basebot.bot import resume_build

    svc = service(tmp_path)
    bot, _ = paying_bot(tmp_path, svc)
    d = stopped_run(svc)  # the running build's folder: no report.json yet
    bot.started_by[svc] = ALICE
    assert svc.reserve()
    svc.live_run = d
    assert svc.last_stopped() is None  # running, not stopped
    said = Said()
    assert asyncio.run(resume_build(bot, ask(ALICE, said))) is False
    assert "try again once it's done" in said.last and not len(bot.queue)
    svc.live_run = None
    svc.release()
    assert svc.last_stopped() is not None  # once it has stopped, /resume can carry on


# ---- 15. /resume after slot 3 was disturbed --------------------------------------------------

def test_resume_after_slot_3_was_disturbed_is_refused(tmp_path, monkeypatch):
    from basebot import layout_link
    from basebot.bot import resume_build

    svc = service(tmp_path, device_factory=lambda: SimpleNamespace(screenshot=lambda: np.zeros((4, 4, 3), np.uint8)))
    bot, _ = paying_bot(tmp_path, svc)
    stopped_run(svc)
    bot.started_by[svc] = ALICE
    assert svc.last_stopped().gone == ""  # nothing recorded yet: the newest run is taken to be there

    # A layout link was opened on the account: its edit mode was cancelled, the pieces are gone.
    monkeypatch.setattr(layout_link, "capture_layout_link", lambda device, link, log=None: np.zeros((4, 4, 3)))
    svc.capture_layout("https://link.clashofclans.com/en?action=OpenLayout&id=TH17%3AHV%3AAAA")
    stopped = svc.last_stopped()
    assert stopped is not None and stopped.gone == SLOT_GONE
    with pytest.raises(BuildNotReady, match="aren't in the game any more"):
        svc.preflight_resume(stopped)  # also checked when a queued resume gets the account
    said = Said()
    assert asyncio.run(resume_build(bot, ask(ALICE, said))) is False
    assert said.last == SLOT_GONE and svc.started == [] and not len(bot.queue)


def test_a_saved_build_survives_a_replay_but_not_a_new_build(tmp_path):
    svc = service(tmp_path)
    d = stopped_run(svc, finished=True)
    svc._set_slot(d.name)
    svc._mark_slot_saved()
    svc.disturb_slot("a replay was opened")  # cancelling edit mode keeps what was saved
    assert svc.holds(d.name)
    svc.disturb_slot("cleared for a new build")  # Remove All
    assert not svc.holds(d.name)


class ClosedGame:
    """An emulator whose game is closed; ``opened`` counts the times it was launched."""

    def __init__(self):
        self.opened = 0

    def _run(self, *args, **kw):
        self.opened += "monkey" in args


def test_a_closed_game_puts_the_unsaved_build_in_doubt(tmp_path, monkeypatch):
    """The game sometimes keeps unsaved pieces: they're looked for (test_slotcheck.py), not given up."""
    from basebot import remote_build
    from basebot.bot import _heal

    monkeypatch.setattr(remote_build.time, "sleep", lambda s: None)
    game = ClosedGame()
    svc = service(tmp_path, device_factory=lambda: game, probe=lambda: ("online", ""))
    bot, _ = paying_bot(tmp_path, svc)
    d = stopped_run(svc)  # nothing recorded for slot 3 yet: the newest run is taken to be there
    asyncio.run(_heal(bot, svc, "no_game", "the game isn't open"))  # the watchdog opens it again
    assert game.opened == 1 and svc.slot()["check"] and svc.holds(d.name)
    assert service(tmp_path).slot()["check"]  # remembered across a restart
    svc.disturb_slot("a replay was opened")  # that does end it
    assert svc.last_stopped().gone == SLOT_GONE
    svc.heal("no_game")  # and a closed game doesn't bring it back
    assert not svc.holds(d.name)


def test_a_closed_game_is_noted_even_if_it_wont_open(tmp_path):
    from basebot.device import DeviceError

    def unreachable():
        raise DeviceError("gone")
    svc = service(tmp_path, device_factory=unreachable)
    svc._set_slot(stopped_run(svc).name)
    assert svc.heal("no_game") is False and svc.slot()["check"]


def test_healing_keeps_a_saved_build_and_a_game_that_stayed_open(tmp_path, monkeypatch):
    from basebot import navigate, remote_build

    monkeypatch.setattr(remote_build.time, "sleep", lambda s: None)
    monkeypatch.setattr(navigate, "reload_if_disconnected", lambda device, **kw: False)
    svc = service(tmp_path, device_factory=ClosedGame)
    d = stopped_run(svc, finished=True)
    svc._set_slot(d.name)
    svc.heal("online")  # nothing was wrong: the unsaved build is still there
    assert svc.holds(d.name) and not svc.slot()["check"]
    svc._mark_slot_saved()
    svc.heal("no_game")  # saved in the game: still there once it's open again
    assert svc.holds(d.name) and not svc.slot()["check"]


# ---- 16. An old Save & share button ---------------------------------------------------------

def test_an_old_save_and_share_button_never_saves_another_base(tmp_path, monkeypatch):
    from basebot.bot import BaseBot, SaveShareButton

    svc = service(tmp_path)
    bot = BaseBot(None, None, BuildPool([svc]), frozenset({ALICE}))
    bot.started_by[svc] = ALICE
    kept = []
    monkeypatch.setattr(bot.library, "save", lambda layout, link, title, uid, screenshot=None: kept.append(
        (title, link, screenshot)))
    monkeypatch.setattr(svc, "share", lambda save=False, context=None: "https://link.example/new")
    old = stopped_run(svc, "20260101-000000", finished=True)
    (old / "title.txt").write_text("Alice's base")
    svc._set_slot(old.name)
    said = Said()
    button = SaveShareButton(old.name, svc.key, bot=bot)
    i = ask(ALICE, said)
    asyncio.run(button.callback(i))  # slot 3 still holds it: saved, with its own layout, title and picture
    assert kept == [("Alice's base", "https://link.example/new", b"\x89PNG fake")]

    newer = stopped_run(svc, "20260102-000000", finished=True)
    svc._set_slot(newer.name)  # another build since
    kept.clear()
    asyncio.run(SaveShareButton(old.name, svc.key, bot=bot).callback(ask(ALICE, said)))
    assert "isn't in the game any more" in said.last and kept == [] and not svc.busy


# ---- 17. A layout problem doesn't take the account out of use -------------------------------

def test_no_room_for_leftovers_doesnt_take_the_account_out_of_use(tmp_path, monkeypatch):
    from basebot import share
    from basebot.bot import BaseBot, share_layout
    from basebot.remote_build import LayoutNotFinished
    from basebot.share import NotFinished

    def full(device, log=print):
        raise NotFinished("still something in the tray")

    monkeypatch.setattr(share, "save_layout", full)
    svc = BuildService(out_root=tmp_path / "b", name="main", device_factory=lambda: object(),
                       issues_dir=tmp_path / "issues")
    monkeypatch.setattr(svc, "place_leftovers", lambda device: [])  # no room
    with pytest.raises(LayoutNotFinished, match="no room"):
        svc.share(save=True)
    assert svc.issue is None and svc.reserve()  # still in use
    svc.release()

    bot = BaseBot(None, None, BuildPool([svc]), frozenset({ALICE}), admin_ids=frozenset({ADMIN}))
    bot.started_by[svc] = BOB
    told = []

    async def tell(bot_, text):
        told.append(text)
    monkeypatch.setattr("basebot.bot.tell_admins", tell)
    said = Said()
    assert asyncio.run(share_layout(bot, ask(ALICE, said), save=True, service=svc, title="Base")) is False
    assert "no room left for it" in said.last and "tray" not in said.last  # members: plain words
    assert told and "still in use" in told[0] and svc.issue is None


def test_queued_members_are_told_and_refunded_when_their_account_goes_out_of_use(tmp_path):
    from basebot.bot import pump_queue, start_build

    svc = service(tmp_path)
    bot, tokens = paying_bot(tmp_path, svc)
    said = Said()

    async def scenario():
        assert svc.reserve()  # a build is running, then its share fails
        waiting = asyncio.create_task(start_build(bot, ask(ALICE, said), base(), "mine"))
        await asyncio.sleep(0.05)
        assert tokens.balance(ALICE) == 0 and len(bot.queue) == 1
        svc.flag_issue("share failed")
        svc.release()
        await pump_queue(bot)
        return await asyncio.wait_for(waiting, 5)

    assert asyncio.run(scenario()) is False
    assert tokens.balance(ALICE) == 1 and not len(bot.queue)
    assert said.posts[-1] == (f"<@{ALICE}> The bot can't do that right now (it's being fixed), so your build has "
                              "left the queue. Try again later. Your token was given back.")
    assert said.text.count("Your token was given back.") == 0  # said once, in the channel
    assert svc.started == []


# ---- 19. The progress card or channel deleted mid-build --------------------------------------

class Gone(discord.NotFound):
    def __init__(self):
        self.status, self.code, self.text = 404, 10008, "Unknown Message"


def test_the_result_still_reaches_the_member_if_the_card_or_channel_is_deleted(tmp_path, monkeypatch):
    import basebot.bot as botmod
    from basebot.autobuild import BuildReport, StepResult
    from basebot.remote_build import BuildOutcome

    svc = BuildService(out_root=tmp_path, name="main")
    bot = botmod.BaseBot(None, None, BuildPool([svc]), frozenset({ALICE}))
    outcome = BuildOutcome(BuildReport([StepResult("cannon", 10, 10, "placed")]), "summary", tmp_path, b"", b"", 3.0)
    dms = []

    class Member:
        id, mention = ALICE, f"<@{ALICE}>"

        async def send(self, content=None, **kw):
            dms.append(kw)

    class Deleted:
        async def send(self, *a, **kw):
            raise Gone()

    class Status:
        channel = Deleted()

        async def edit(self, **kw):
            raise Gone()

    monkeypatch.setattr(svc, "build", lambda *a, **kw: outcome)
    asyncio.run(botmod._run_build(bot, svc, Status(), base(), "t", None, Member()))
    assert len(dms) == 1 and "files" in dms[0]  # the result (and its Save & share button), by DM
    assert isinstance(dms[0]["view"], botmod.SaveShareView)

    def fails(*a, **kw):
        raise ValueError("game crashed")
    monkeypatch.setattr(svc, "build", fails)
    asyncio.run(botmod._run_build(bot, svc, Status(), base(), "t", None, Member()))
    assert len(dms) == 2 and "Stopped" in dms[-1]["embed"].title  # how it ended


# ---- 22. Whitelisted members and each other's builds ------------------------------------------

def test_free_members_only_cancel_resume_and_share_their_own_builds(tmp_path, monkeypatch):
    from basebot.bot import BaseBot, CancelView, resume_build, share_layout

    svc = service(tmp_path)
    bot = BaseBot(None, None, BuildPool([svc]), build_role_ids=frozenset({ROLE.id}), admin_ids=frozenset({ADMIN}))
    bot.started_by[svc] = ALICE
    stopped_run(svc)
    monkeypatch.setattr(svc, "share", lambda save=False, context=None: pytest.fail("shared someone else's build"))
    said = Said()

    assert svc.reserve()
    asyncio.run(CancelView(bot, svc).cancel.callback(ask(BOB, said, [ROLE])))
    assert said.last.startswith("Only whoever started it") and not svc.cancelling
    svc.release()
    assert asyncio.run(resume_build(bot, ask(BOB, said, [ROLE]))) is False
    assert said.last.startswith("You don't have a build to carry on with") and svc.started == []
    assert asyncio.run(share_layout(bot, ask(BOB, said, [ROLE]), save=True, service=svc)) is False
    assert "your own builds" in said.last

    # Whoever started it, and bot admins, still can.
    assert svc.reserve()
    view = CancelView(bot, svc)
    asyncio.run(view.cancel.callback(ask(ALICE, said, [ROLE])))
    assert svc.cancelling
    svc.release()
    assert svc.reserve()
    asyncio.run(CancelView(bot, svc).cancel.callback(ask(ADMIN, said)))
    assert svc.cancelling
    svc.release()
    assert asyncio.run(resume_build(bot, ask(ADMIN, said))) is False  # allowed: NoSetup stops it at setup
    assert svc.started == ["main"]
