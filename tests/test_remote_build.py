"""The bot-side build service, run against the simulated layout editor."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from basebot.layout import Building, Layout
from basebot.remote_build import BuildNotReady, BuildService
from basebot.tray import IconLibrary, find_tray

from test_autobuild import LABELS, FakeEditor, make_library  # noqa: F401  (fixtures below)
from test_autobuild import blank_editor, edit_mode, grid  # noqa: F401

ONE = Layout(buildings=[Building("gold_mine", 3, 3)])  # something to build (an empty layout is refused)


def test_builds_and_summarises(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path / "icons", edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                        drop=(-1.4, -0.9))
    layout = Layout(buildings=[Building("x_bow", 14, 12), Building("wall", 10, 30), Building("cannon", 30, 30)])
    service = BuildService(icons_dir=tmp_path / "icons", out_root=tmp_path / "builds", device_factory=lambda: editor, fill=False)
    lines = []
    outcome = service.build(layout, on_line=lines.append, prepared=(editor, lib, grid, blank))
    assert not service.busy
    assert service.current.finished and service.current.placed == 2
    assert "2 of 3 on target" in outcome.summary
    assert "Cannon at (30, 30)" in outcome.summary  # no labelled icon: left by hand
    assert "no Town Hall" in outcome.summary and "saves nothing" in outcome.summary
    for name in ("layout.json", "build.log", "report.json", "final.png", "final_overlay.png", "summary.txt"):
        assert (outcome.out_dir / name).exists(), name
    assert outcome.final_png[:4] == b"\x89PNG"


def test_preflight_explains_what_to_fix(tmp_path, edit_mode):
    class Screen:
        def __init__(self, frame):
            self.frame = frame

        def screenshot(self):
            return self.frame

    (tmp_path / "icons").mkdir()
    service = BuildService(icons_dir=tmp_path / "icons", device_factory=lambda: Screen(edit_mode))
    with pytest.raises(BuildNotReady, match="labelled"):
        service.preflight()
    make_library(tmp_path / "icons", edit_mode, LABELS)
    blank = np.zeros_like(edit_mode)
    service.device_factory = lambda: Screen(blank)
    with pytest.raises(BuildNotReady, match="tray"):
        service.preflight()


def test_only_allowed_users_can_build(tmp_path):
    from basebot.bot import BaseBot, start_build

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append((text, ephemeral))

    bot = SimpleNamespace(builder=BuildService(out_root=tmp_path), build_user_ids=frozenset({42}))
    bot.may_build = lambda user: BaseBot.may_build(bot, user)
    stranger = SimpleNamespace(user=SimpleNamespace(id=7), response=Response())
    assert asyncio.run(start_build(bot, stranger, Layout(), "x")) is False
    assert sent == [("You can't build bases yet: ask an admin for tokens.", True)]


class HangingEditor(FakeEditor):
    """Stops showing the tray once ``hang_after`` buildings are down, until ``hung`` is cleared."""

    def __init__(self, *args, hang_after=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.hang_after, self.hung, self.shots = hang_after, False, 0

    def screenshot(self):
        out = super().screenshot()
        if self.hang_after and len(self.placed) >= self.hang_after:
            self.shots += 1  # the drop's own check still sees the game, then it hangs
            if self.shots > 1:
                self.hung, self.hang_after = True, 0
        return np.zeros_like(out) if self.hung else out


def test_resumes_a_stopped_build(tmp_path, edit_mode, grid, blank_editor):
    blank, tray = blank_editor
    lib = make_library(tmp_path / "icons", edit_mode, LABELS)
    editor = HangingEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                           drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)}, hang_after=2)
    layout = Layout(buildings=[Building("town_hall", 20, 20), Building("x_bow", 14, 12),
                               Building("x_bow", 28, 16), Building("wall", 10, 30), Building("wall", 11, 30)])
    service = BuildService(icons_dir=tmp_path / "icons", out_root=tmp_path / "builds", device_factory=lambda: editor, fill=False)
    assert service.last_stopped() is None
    with pytest.raises(Exception):
        service.build(layout, prepared=(editor, lib, grid, blank))
    stopped = service.last_stopped()
    assert stopped is not None and len(stopped.done) == 2 and len(stopped.layout.buildings) == 5

    editor.hung = False  # sorted out in the game
    outcome = service.build(stopped.layout, resume=stopped)
    assert sorted(tuple(b) for b in editor.placed) == sorted((b.type, b.x, b.y) for b in layout.buildings)
    assert len(outcome.report.steps) == 3
    assert service.last_stopped() is None  # finished, and the stopped run is marked resumed
    log = (outcome.out_dir / "build.log").read_text(encoding="utf-8")
    assert log.count(": placed") == 5  # the earlier lines are kept for any later resume


def test_never_resumes_a_build_older_than_the_last(tmp_path):
    for name, finished in (("20260101-000000", False), ("20260102-000000", True)):
        d = tmp_path / name
        d.mkdir()
        Layout(buildings=[Building("wall", 1, 1)]).save(d / "layout.json")
        (d / "build.log").write_text("[1/1] wall -> (1, 1): placed\n")
        (d / "start.png").write_bytes(b"")
        if finished:
            (d / "report.json").write_text("{}")
    assert BuildService(out_root=tmp_path).last_stopped() is None


def test_resume_command_with_nothing_stopped(tmp_path):
    from basebot.bot import BaseBot, resume_build

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append((text, ephemeral))

    bot = SimpleNamespace(builder=BuildService(out_root=tmp_path), build_user_ids=frozenset({42}))
    bot.may_build = lambda user: BaseBot.may_build(bot, user)
    owner = SimpleNamespace(user=SimpleNamespace(id=42), response=Response())
    assert asyncio.run(resume_build(bot, owner)) is False
    assert sent == [("Nothing to carry on with: the last build finished and placed everything it could.", True)]
    stranger = SimpleNamespace(user=SimpleNamespace(id=7), response=Response())
    assert asyncio.run(resume_build(bot, stranger)) is False
    assert sent[-1] == ("You can't build bases yet: ask an admin for tokens.", True)


def test_resumes_a_finished_build_that_left_pieces(tmp_path):
    def run(name, steps):
        d = tmp_path / name
        d.mkdir()
        Layout(buildings=[Building("wall", 1, 1), Building("wall", 2, 1), Building("multi_mortar", 5, 5)]).save(
            d / "layout.json")
        (d / "build.log").write_text("[1/2] wall -> (1, 1): placed\n")
        (d / "start.png").write_bytes(b"")
        (d / "report.json").write_text(json.dumps({"steps": steps}))
        return d

    no_icon = {"type": "multi_mortar", "x": 5, "y": 5, "status": "not_found", "note": "no labelled icon"}
    placed = {"type": "wall", "x": 1, "y": 1, "status": "placed", "note": ""}
    run("20260101-000000", [no_icon, placed, {**placed, "x": 2}])
    assert BuildService(out_root=tmp_path).last_stopped() is None  # only icon-less pieces left
    run("20260102-000000", [no_icon, placed, {"type": "wall", "x": 2, "y": 1, "status": "not_found",
                                               "note": "none left in the tray"}])
    r = BuildService(out_root=tmp_path).last_stopped()
    assert r is not None and r.finished and r.run_dir.name == "20260102-000000"
    assert [d[:3] for d in r.done] == [("wall", 1, 1)]


def test_summary_reports_the_fill_pass():
    from basebot.autobuild import BuildReport, StepResult
    from basebot.autobuild import BuildReport
    from basebot.remote_build import summarise

    report = BuildReport([StepResult("cannon", 3, 4, "placed"), StepResult("wall", 9, 9, "failed")])
    filled = [StepResult("bomb", 20, 20, "placed"), StepResult("bomb", 22, 20, "placed"),
              StepResult("wall", 15, 15, "placed"), StepResult("giant_bomb", -1, -1, "not_found", note="no free space")]
    text, left = summarise(Layout(buildings=[Building("town_hall", 1, 1)]), report, None, 3.0, filled)
    assert "Bomb ×2" in text and "Wall" in text
    assert "No room left for: Giant Bomb" in text
    assert left == ["Wall (meant for (9, 9)): put in free space, move it"]


def test_a_second_request_during_setup_is_turned_away(tmp_path):
    """Setup before a build (navigating, Remove All) used to not count as busy."""
    import threading

    from basebot.bot import BaseBot, share_layout, start_build

    gate, entered = threading.Event(), threading.Event()

    class SlowService(BuildService):
        def preflight(self):
            entered.set()
            gate.wait(5)
            raise BuildNotReady("stopped for the test")

        def share(self, save=False):
            raise AssertionError("must not touch the game while a build is being set up")

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append(text)

        async def defer(self, **kw):
            pass

    class Followup:
        async def send(self, text, ephemeral=False):
            sent.append(text)

    def who():
        return SimpleNamespace(user=SimpleNamespace(id=42), response=Response(), followup=Followup())

    bot = SimpleNamespace(builder=SlowService(out_root=tmp_path), build_user_ids=frozenset({42}))
    bot.may_build = lambda user: BaseBot.may_build(bot, user)

    async def scenario():
        first = asyncio.create_task(start_build(bot, who(), ONE, "a"))
        await asyncio.to_thread(entered.wait, 5)
        assert bot.builder.busy
        assert await start_build(bot, who(), ONE, "b") is False
        assert await share_layout(bot, who(), save=True) is False
        gate.set()
        assert await first is False
        return bot.builder.busy

    assert asyncio.run(scenario()) is False  # released once the first request ended
    assert sum("The bot is busy right now" in t for t in sent) == 2
    assert sent[-1] == "Can't start yet: stopped for the test"


def test_help_explains_the_bot_within_discord_limits(tmp_path):
    from basebot.bot import BaseBot, help_embed

    for builder, ids in ((None, frozenset()), (BuildService(out_root=tmp_path), frozenset({42}))):
        bot = BaseBot(None, None, builder, ids)
        names = {c.name for c in bot.tree.get_commands()}
        assert {"help", "scan"} <= names and not {"info", "replay"} & names
        for uid in (42, 7):
            e = help_embed(bot, SimpleNamespace(id=uid))
            assert len(e) <= 6000 and all(len(f.value) <= 1024 for f in e.fields)
            text = e.description + " ".join(f.name + f.value for f in e.fields) + (e.footer.text or "")
            assert "/scan" in text
            assert ("/resume" in text) == (builder is not None)
        if builder is not None:
            assert "You can start builds" in help_embed(bot, SimpleNamespace(id=42)).footer.text
            assert "limited to the bot's owner" in help_embed(bot, SimpleNamespace(id=7)).footer.text


def test_members_of_a_whitelisted_role_can_build(tmp_path):
    from basebot.bot import BaseBot

    role = lambda i: SimpleNamespace(id=i)  # noqa: E731
    bot = BaseBot(None, None, BuildService(out_root=tmp_path), build_role_ids=frozenset({500}))
    assert bot.builder is not None  # a role alone switches building on
    assert bot.may_build(SimpleNamespace(id=7, roles=[role(1), role(500)]))
    assert not bot.may_build(SimpleNamespace(id=7, roles=[role(1)]))
    assert not bot.may_build(SimpleNamespace(id=7))  # in DMs there are no roles
    both = BaseBot(None, None, BuildService(out_root=tmp_path), frozenset({42}), frozenset({500}))
    assert both.may_build(SimpleNamespace(id=42, roles=[]))
    assert not BaseBot(None, None, None, frozenset(), frozenset({500})).may_build(
        SimpleNamespace(id=7, roles=[role(500)]))  # building switched off


def test_accounts_config():
    from basebot.config import _accounts

    assert _accounts("") == ()
    assert _accounts("main=mumu:0, alt = 127.0.0.1:16416;third=mumu:2") == (
        ("main", "mumu:0"), ("alt", "127.0.0.1:16416"), ("third", "mumu:2"))
    with pytest.raises(SystemExit):
        _accounts("a=mumu:0,a=mumu:1")


def test_pool_keeps_each_account_apart(tmp_path):
    from basebot.remote_build import BuildPool

    one = BuildPool.from_accounts([("main", "mumu:0")], out_root=tmp_path / "builds")
    assert one.services[0].out_root == tmp_path / "builds"  # a single account keeps the old folders
    pool = BuildPool.from_accounts([("main", "mumu:0"), ("alt", "mumu:1")], out_root=tmp_path / "builds",
                                   data_root=tmp_path / "accounts")
    main, alt = pool.services
    assert pool.multi and pool.get("alt") is alt and pool.get("nope") is None
    assert main.out_root != alt.out_root and main.ref_frame != alt.ref_frame

    assert pool.reserve_free() is main and pool.reserve_free() is alt  # a free account each time
    assert pool.busy and pool.reserve_free() is None
    main.release()
    assert not pool.busy and pool.reserve_free() is main

    def run(svc, name, finished):
        d = svc.out_root / name
        d.mkdir(parents=True)
        Layout(buildings=[Building("wall", 1, 1), Building("wall", 2, 1)]).save(d / "layout.json")
        (d / "build.log").write_text("[1/2] wall -> (1, 1): placed\n")
        (d / "start.png").write_bytes(b"")
        if finished:
            (d / "report.json").write_text(json.dumps({"steps": []}))

    run(main, "20260101-000000", False)
    run(alt, "20260102-000000", True)
    svc, stopped = pool.last_stopped()  # alt's newer build finished, so main's is the one to carry on
    assert svc is main and stopped.run_dir.name == "20260101-000000"
    assert pool.last_built() is alt  # /share's default: the newest build


def test_builds_go_to_a_free_account(tmp_path):
    from basebot.bot import BaseBot, accounts_text, busy_message, help_embed, start_build
    from basebot.remote_build import BuildPool

    started = []

    class Service(BuildService):
        def preflight(self):
            started.append(self.name)
            raise BuildNotReady("stopped for the test")

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append(text)

        async def defer(self, **kw):
            pass

    class Followup:
        async def send(self, text, ephemeral=False):
            sent.append(text)

    def who():
        return SimpleNamespace(user=SimpleNamespace(id=42), response=Response(), followup=Followup())

    online = lambda: ("online", "")  # noqa: E731 - both emulators up, as far as the bot can tell
    main = Service(out_root=tmp_path / "a", name="main", probe=online)
    alt = Service(out_root=tmp_path / "b", name="alt", probe=online)
    bot = BaseBot(None, None, BuildPool([main, alt]), frozenset({42}))
    assert {"accounts", "share", "resume"} <= {c.name for c in bot.tree.get_commands()}
    assert main.reserve()  # main is busy with something else
    assert asyncio.run(start_build(bot, who(), ONE, "x")) is False
    assert started == ["alt"] and sent[-1] == "Can't start yet: stopped for the test"  # no account named
    assert not alt.busy  # released after the failed setup
    assert "**main**: busy" in accounts_text(bot) and "**alt**: free" in accounts_text(bot)
    assert alt.reserve()
    bot.queue = None  # no queue: a busy bot turns the build away
    assert asyncio.run(start_build(bot, who(), ONE, "y")) is False
    assert sent[-1].startswith("The bot is busy with other builds")
    assert "account" not in busy_message(bot, main)
    text = " ".join(f.name + f.value for f in help_embed(bot, SimpleNamespace(id=42)).fields)
    assert "/accounts" not in text and "account" not in text.lower() and "emulator" not in text.lower()
    bot.admin_ids = frozenset({42})
    text = " ".join(f.name + f.value for f in help_embed(bot, SimpleNamespace(id=42)).fields)
    assert "/accounts" in text  # bot admins still see it


def test_resume_and_share_name_an_unknown_account(tmp_path):
    from basebot.bot import BaseBot, resume_build
    from basebot.remote_build import BuildPool

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append(text)

    bot = BaseBot(None, None, BuildPool([BuildService(out_root=tmp_path / "a", name="main"),
                                         BuildService(out_root=tmp_path / "b", name="alt")]), frozenset({42}))
    who = SimpleNamespace(user=SimpleNamespace(id=42), response=Response())
    assert asyncio.run(resume_build(bot, who, "nope")) is False
    assert sent == ["Leave `account` empty: it's only for bot admins."]  # members don't hear the names
    bot.admin_ids = frozenset({42})
    assert asyncio.run(resume_build(bot, who, "nope")) is False
    assert sent[-1] == "No account called 'nope'. Accounts: main, alt."


def test_cancel_stops_a_build_before_its_next_piece(tmp_path, edit_mode, grid, blank_editor):
    from basebot.autobuild import BuildCancelled

    blank, tray = blank_editor
    lib = make_library(tmp_path / "icons", edit_mode, LABELS)
    editor = FakeEditor(blank, grid, tray, {i: LABELS.get(i, "unknown") for i in range(len(tray.cards))},
                        drop={1: (-1.4, -0.9), 0: (-1.4, -1.45)})
    layout = Layout(buildings=[Building("town_hall", 20, 20), Building("x_bow", 14, 12), Building("x_bow", 28, 16)])
    service = BuildService(icons_dir=tmp_path / "icons", out_root=tmp_path / "builds", device_factory=lambda: editor)
    assert not service.cancel()  # nothing running

    def on_line(line):
        if line.startswith("[1/"):
            assert service.cancel()

    with pytest.raises(BuildCancelled):
        service.build(layout, on_line=on_line, prepared=(editor, lib, grid, blank))
    assert len(editor.placed) == 1 and not service.busy  # no fill pass either
    stopped = service.last_stopped()  # /resume can carry on from it
    assert stopped is not None and len(stopped.done) == 1
    assert service.reserve() and not service.cancelling  # a new request starts uncancelled
    service.release()


def test_cancel_button_is_for_builders_only(tmp_path):
    from basebot.bot import BaseBot, CancelView

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append(text)

        async def edit_message(self, **kw):
            sent.append(("edited", kw["view"].children[0].label))

    class Followup:
        async def send(self, text, ephemeral=False):
            sent.append(text)

    svc = BuildService(out_root=tmp_path)
    bot = BaseBot(None, None, svc, frozenset({42}))

    async def press(uid):
        view = CancelView(bot, svc)
        await view.cancel.callback(SimpleNamespace(user=SimpleNamespace(id=uid), response=Response(),
                                                   followup=Followup()))
        return view

    asyncio.run(press(7))
    assert sent[-1] == "Only the bot's owner can cancel builds."
    asyncio.run(press(42))
    assert sent[-1] == "That build has already finished."
    assert svc.reserve()
    view = asyncio.run(press(42))
    assert svc.cancelling and view.cancelled_by.id == 42 and ("edited", "Cancelling…") in sent
    svc.release()


def test_rescan_button_scans_again(tmp_path):
    from basebot.bot import BaseBot, RescanModal, ScanView, send_scan
    from basebot.grid import GridNotFound

    scanned = []

    class Scanner:
        corner_model = None

        def scan(self, path, title):
            scanned.append((path.suffix, title))
            raise GridNotFound("no grid")

    class Attachment:
        def __init__(self, name):
            self.filename, self.size = name, 10

        async def read(self):
            return b"png"

    sent = []

    class Followup:
        async def send(self, text=None, view=None, embed=None, **kw):
            sent.append((text or embed.title, view))  # errors come as a card (embed) now

    class Response:
        async def defer(self, **kw):
            pass

    for builder in (None, BuildService(out_root=tmp_path)):
        bot = BaseBot(Scanner(), None, builder, frozenset({42}) if builder else frozenset())
        labels = [c.label for c in ScanView(bot, Attachment("a.png"), "t", Layout()).children]
        assert labels == (["Build it", "Rescan", "layout.json"] if builder else ["Rescan", "layout.json"])
    assert [c.label for c in ScanView(bot, Attachment("a.png"), "t").children] == ["Rescan"]  # failed scan

    who = SimpleNamespace(response=Response(), followup=Followup())
    asyncio.run(send_scan(bot, who, Attachment("a.png"), "first"))
    text, view = sent[-1]
    assert "Couldn't find the base in that picture" in text and [c.label for c in view.children] == ["Rescan"]

    modal = RescanModal(bot, Attachment("a.png"), "first")
    asyncio.run(modal.on_submit(who))  # nothing uploaded: the same file again
    modal.upload._values = [Attachment("b.webp")]  # noqa: SLF001
    modal.name._value = "second"  # noqa: SLF001
    asyncio.run(modal.on_submit(who))
    assert scanned == [(".png", "first"), (".png", "first"), (".webp", "second")]  # the title is kept unless changed


def test_scan_whitelist_and_button_owner():
    from basebot.bot import BaseBot, ScanView
    from basebot.whitelist import Grant, Whitelist

    role = lambda i: SimpleNamespace(id=i)  # noqa: E731
    open_bot = BaseBot(None, None)
    assert open_bot.may_scan(SimpleNamespace(id=7))  # nothing set up: anyone

    wl = Whitelist(None)
    wl.add(Grant("member", 8, "alt"))
    wl.add(Grant("server", 900))
    bot = BaseBot(None, None, None, frozenset({42}), frozenset({500}), frozenset({1}), wl)
    assert bot.may_scan(SimpleNamespace(id=42))
    assert bot.may_scan(SimpleNamespace(id=1))  # admin
    assert bot.may_scan(SimpleNamespace(id=7, roles=[role(500)]))
    assert bot.may_scan(SimpleNamespace(id=8))  # granted on one account is enough
    assert bot.may_scan(SimpleNamespace(id=7, roles=[], guild=SimpleNamespace(id=900)))
    assert not bot.may_scan(SimpleNamespace(id=7, roles=[role(3)], guild=SimpleNamespace(id=901)))
    assert not bot.may_scan(SimpleNamespace(id=7))

    sent = []

    class Response:
        async def send_message(self, text, **kw):
            sent.append(text)

    view = ScanView(bot, SimpleNamespace(filename="a.png"), "t", Layout(), owner=42)
    check = lambda uid: asyncio.run(view.interaction_check(  # noqa: E731
        SimpleNamespace(user=SimpleNamespace(id=uid), response=Response())))
    assert check(42) and check(1)  # the scanner, an admin
    assert not check(8) and "Only whoever ran this scan" in sent[-1]  # whitelisted, but not theirs


def test_commands_only_work_in_each_servers_allowed_channel():
    import discord

    from basebot.bot import BaseBot

    sent = []

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append((text, ephemeral))

    def used_in(guild_id, channel_id, parent_id=None, user_id=7):
        return SimpleNamespace(user=SimpleNamespace(id=user_id), guild_id=guild_id, channel_id=channel_id,
                               channel=SimpleNamespace(parent_id=parent_id), response=Response(),
                               type=discord.InteractionType.application_command)

    async def run():
        # Server 10 allows channel 100, server 20 allows 200; server 30 has none listed.
        bot = BaseBot(None, None, allowed_channel_ids=frozenset({100, 200, 999}), admin_ids=frozenset({1}))
        servers = {100: 10, 200: 20}  # 999: a channel the bot can't see
        bot.get_channel = lambda c: SimpleNamespace(guild=SimpleNamespace(id=servers[c])) if c in servers else None
        check = bot.tree.interaction_check
        assert await check(used_in(10, 100))
        assert await check(used_in(20, 200))
        assert await check(used_in(10, 555, parent_id=100))  # a thread in the allowed channel
        assert await check(used_in(30, 300))  # no channel listed for this server
        assert await check(used_in(None, None))  # DM
        assert await check(used_in(10, 101, user_id=1))  # admins: anywhere
        assert not sent
        assert not await check(used_in(10, 101))
        assert not await check(used_in(10, 200))  # another server's channel doesn't count
        assert sent == [("Use me in <#100>.", True)] * 2
        assert await BaseBot(None, None).tree.interaction_check(used_in(10, 101))  # no limit set
        await bot.close()

    asyncio.run(run())


def test_accounts_check_each_emulator(tmp_path):
    from basebot.bot import BaseBot, account_rows, accounts_text, check_accounts
    from basebot.remote_build import BuildPool

    up = BuildService(out_root=tmp_path / "a", name="up", probe=lambda: ("online", ""))
    off = BuildService(out_root=tmp_path / "b", name="off", probe=lambda: ("offline", "MuMu instance 1 isn't running"))
    closed = BuildService(out_root=tmp_path / "c", name="closed", probe=lambda: ("no_game", "the game isn't open"))

    def boom():
        raise RuntimeError("adb blew up")

    broken = BuildService(out_root=tmp_path / "d", name="broken", probe=boom)
    busy = BuildService(out_root=tmp_path / "e", name="busy", probe=boom)  # in use: never checked
    assert busy.reserve()
    bot = BaseBot(None, None, BuildPool([up, off, closed, broken, busy]), frozenset({42}))
    checks = asyncio.run(check_accounts(bot))
    assert busy not in checks
    states = {name: state for name, state, _ in account_rows(bot, checks)}
    assert states == {"up": "free", "off": "offline", "closed": "no_game", "broken": "offline", "busy": "busy"}
    text = accounts_text(bot, checks)
    assert "**off**: offline (MuMu instance 1 isn't running)" in text and "**closed**: game closed" in text


def test_probe_tells_offline_closed_and_online(monkeypatch):
    from basebot import device

    monkeypatch.setattr(device, "find_adb", lambda adb=None: "adb")
    monkeypatch.setattr(device, "mumu_instances", lambda: {0: "127.0.0.1:16384"})
    answers = {}

    def run(cmd, capture_output=True, timeout=None):
        return SimpleNamespace(stdout=answers.get(cmd[-1], b""), returncode=0)

    monkeypatch.setattr(device.subprocess, "run", run)
    assert device.probe("mumu:1")[0] == device.OFFLINE  # that instance isn't running
    assert device.probe("mumu:0")[0] == device.OFFLINE  # running, but ADB says nothing
    answers["get-state"] = b"device\n"
    assert device.probe("mumu:0") == (device.NO_GAME, "the game isn't open")
    answers[device.GAME_PACKAGE] = b"1234\n"
    assert device.probe("mumu:0") == (device.ONLINE, "")


def test_new_builds_go_to_an_account_that_is_ready(tmp_path):
    from basebot.bot import BaseBot, start_build
    from basebot.remote_build import BuildPool

    started, sent = [], []

    class Service(BuildService):
        def preflight(self):
            started.append(self.name)
            raise BuildNotReady("stopped for the test")

    class Response:
        async def send_message(self, text, ephemeral=False):
            sent.append(text)

        async def defer(self, **kw):
            pass

    class Followup:
        async def send(self, text, ephemeral=False):
            sent.append(text)

    def who():
        return SimpleNamespace(user=SimpleNamespace(id=42), response=Response(), followup=Followup())

    state = {"one": ("offline", "MuMu instance 0 isn't running"), "two": ("online", ""),
             "three": ("no_game", "the game isn't open")}
    accounts = [Service(out_root=tmp_path / n, name=n, probe=lambda n=n: state[n]) for n in ("one", "two", "three")]
    bot = BaseBot(None, None, BuildPool(accounts), frozenset({42}))
    assert asyncio.run(start_build(bot, who(), ONE, "x")) is False
    assert started == ["two"]  # skipped "one": its emulator is off
    assert not any(s.busy for s in accounts)

    state["two"] = ("offline", "MuMu instance 1 isn't running")
    assert asyncio.run(start_build(bot, who(), ONE, "y")) is False
    assert started == ["two"]  # nothing ready: no setup tried
    assert sent[-1] == "The bot can't start a build right now. Try again in a few minutes."  # a member
    from basebot.bot import not_ready_message
    detail = not_ready_message(accounts, {s: state[s.name] for s in accounts})  # what bot admins get
    assert detail.startswith("No account is ready")
    assert "**one** is offline (MuMu instance 0 isn't running)" in detail
    assert "**three** has the game closed" in detail


def test_summary_mentions_cards_it_couldnt_name():
    from basebot.autobuild import BuildReport
    from basebot.remote_build import summarise

    text, _ = summarise(Layout([Building("town_hall", 20, 20)]), BuildReport(), None, 5.0, unrecognised=2)
    assert "2 kind(s) of card left in the tray weren't recognised" in text
    assert "weren't recognised" not in summarise(Layout(), BuildReport(), None, 5.0)[0]


def test_summary_leaves_traps_and_hidden_teslas_off_the_place_by_hand_list():
    from basebot.autobuild import BuildReport, StepResult
    from basebot.remote_build import summarise

    report = BuildReport([StepResult("bomb", 3, 4, "failed"), StepResult("hidden_tesla", 9, 9, "not_found"),
                          StepResult("seeking_air_mine", 5, 5, "failed"), StepResult("cannon", 7, 7, "failed")])
    filled = [StepResult("bomb", 20, 20, "placed")]
    text, left = summarise(Layout([Building("town_hall", 1, 1)]), report, None, 3.0, filled)
    assert left == ["Cannon at (7, 7)"]
    assert "Place by hand (1)" in text and "Tesla" not in text.split("Place by hand")[1].split("\n")[1]


def test_saving_an_unfinished_layout_puts_the_leftovers_down_and_tries_again(tmp_path, monkeypatch):
    from basebot import share
    from basebot.share import NotFinished

    tries = []

    def save_layout(device, log=print):
        tries.append("save")
        if len(tries) < 3:
            raise NotFinished("something is still in the tray")

    monkeypatch.setattr(share, "save_layout", save_layout)
    monkeypatch.setattr(share, "share_link", lambda device, slot=3, log=print: "https://link.clashofclans.com/x")
    svc = BuildService(out_root=tmp_path, device_factory=lambda: object())
    rounds = iter([["Unrecognised card", "Unrecognised card"], ["Bomb"]])
    monkeypatch.setattr(svc, "place_leftovers", lambda device: next(rounds))
    assert svc.share(save=True) == "https://link.clashofclans.com/x"
    assert len(tries) == 3 and svc.last_leftovers == ["Unrecognised card", "Unrecognised card", "Bomb"]

    # Nothing would go down: it stops, saying so, rather than trying again and again.
    tries.clear()
    monkeypatch.setattr(svc, "place_leftovers", lambda device: [])
    with pytest.raises(BuildNotReady, match="couldn't put"):
        svc.share(save=True)
    assert len(tries) == 1

    # A layout that never finishes stops after LEFTOVER_ROUNDS goes.
    monkeypatch.setattr(share, "save_layout", lambda device, log=print: (_ for _ in ()).throw(NotFinished("no")))
    monkeypatch.setattr(svc, "place_leftovers", lambda device: ["Bomb"])
    with pytest.raises(BuildNotReady):
        svc.share(save=True)
    assert len(svc.last_leftovers) == svc.LEFTOVER_ROUNDS


def test_modals_fit_discord_limits():
    """Discord refuses a whole modal (400, error 50035) if any title or label is over 45
    characters, or a description or placeholder over 100."""
    from basebot.bot import AnnounceModal, BaseBot, RescanModal

    limits = {"title": 45, "label": 45, "description": 100, "placeholder": 100}

    def check(node, where="modal"):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in limits and isinstance(value, str):
                    assert 1 <= len(value) <= limits[key], f"{where}.{key} is {len(value)} long: {value!r}"
                check(value, f"{where}.{key}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                check(item, f"{where}[{i}]")

    bot = BaseBot(None, None)
    check(RescanModal(bot, SimpleNamespace(filename="a.png", size=10), "x" * 80).to_dict(), "RescanModal")
    check(AnnounceModal(bot).to_dict(), "AnnounceModal")
