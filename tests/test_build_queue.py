"""The build queue, its wait estimates, and /status."""

import asyncio
import time
from types import SimpleNamespace

from basebot.build_queue import BuildQueue, job_seconds, plan
from basebot.layout import Building, Layout
from basebot.remote_build import BuildNotReady, BuildPool, BuildService, Progress


def test_plan_gives_each_request_the_account_that_frees_first():
    a, b = object(), object()
    q = BuildQueue()
    first = q.add(1, "one", 100, [a, b])
    second = q.add(2, "two", 100, [a, b])
    only_b = q.add(3, "three", 10, [b])
    starts, after = plan({a: 500, b: 60}, list(q))
    assert starts[first] == (b, 60)
    assert starts[second] == (a, 500)  # b is taken by the first until 60 + its build
    assert starts[only_b] == (b, 60 + job_seconds(100))
    assert after[a] == 500 + job_seconds(100)
    assert after[b] == 60 + job_seconds(100) + job_seconds(10)


def test_plan_skips_accounts_that_cant_build():
    a, off = object(), object()
    q = BuildQueue()
    stuck = q.add(1, "x", 5, [off])
    ok = q.add(2, "y", 5, [off, a])
    starts, after = plan({a: 0, off: None}, list(q))
    assert starts[stuck] == (None, None) and starts[ok] == (a, 0)
    assert after[off] is None


def test_queue_bookkeeping():
    a, b = object(), object()
    q = BuildQueue()
    one, two = q.add(1, "one", 1, [a]), q.add(2, "two", 1, [a, b])
    assert q.find(2) is two and q.find(3) is None
    assert q.position(two) == 2 and q.wanted(b) and q.first_for(b) is two and q.first_for(a) is one
    assert q.leave(one) and not q.leave(one)
    assert q.position(two) == 1 and not q.wanted(object())


class Response:
    def __init__(self, sent):
        self.sent = sent

    async def send_message(self, text, ephemeral=False, view=None):
        self.sent.append((text, view))

    async def defer(self, **kw):
        pass


class Followup:
    def __init__(self, sent):
        self.sent = sent

    async def send(self, text=None, ephemeral=False, view=None, embed=None):
        self.sent.append((text, view))


class Channel:
    def __init__(self):
        self.posts = []

    async def send(self, content=None, **kw):
        self.posts.append((content, kw))
        return SimpleNamespace(edit=_noop, channel=self)


async def _noop(**kw):
    pass


def ask(user_id, sent, channel):
    user = SimpleNamespace(id=user_id, mention=f"<@{user_id}>", name=f"u{user_id}", display_name=f"u{user_id}",
                           display_avatar=None)
    return SimpleNamespace(user=user, response=Response(sent), followup=Followup(sent), channel=channel)


def base(n=3):
    return Layout(buildings=[Building("gold_mine", 3 + 3 * i, 3) for i in range(n)])


def test_a_build_waits_in_the_queue_and_starts_when_the_account_frees(tmp_path):
    from basebot.bot import BaseBot, start_build

    started = []

    class Service(BuildService):
        def preflight(self):
            started.append(self.name)
            raise BuildNotReady("stopped for the test")

    svc = Service(out_root=tmp_path, name="main")
    bot = BaseBot(None, None, BuildPool([svc]), frozenset({1, 2}))
    sent, channel = [], Channel()

    async def scenario():
        assert svc.reserve()  # busy with someone else's build
        waiting = asyncio.create_task(start_build(bot, ask(2, sent, channel), base(), "mine"))
        await asyncio.sleep(0.05)
        assert len(bot.queue) == 1 and not started
        text, view = sent[-1]
        assert "**#1** in the queue" in text and view is not None
        # A second request from the same person doesn't get a second place.
        assert await start_build(bot, ask(2, sent, channel), base(), "again") is False
        assert "already have a build waiting" in sent[-1][0]
        from basebot.bot import free_account
        free_account(bot, svc)  # the other build finished
        assert await asyncio.wait_for(waiting, 5) is False  # handed the account; setup then failed
        return started

    assert asyncio.run(scenario()) == ["main"]
    assert not svc.busy and not len(bot.queue)
    # Out of the queue, failures are said in the channel with a ping (the interaction may be gone).
    assert channel.posts[-1][0] == "<@2> Can't start yet: stopped for the test"


def test_new_requests_dont_jump_the_queue(tmp_path):
    import threading

    from basebot.bot import BaseBot, start_build

    gate = threading.Event()

    class Service(BuildService):
        def preflight(self):  # holds the account until the test is done looking (never touches adb)
            gate.wait(5)
            raise BuildNotReady("stopped for the test")

    svc = Service(out_root=tmp_path, name="main")
    bot = BaseBot(None, None, BuildPool([svc]), frozenset({1, 2, 3}))
    sent, channel = [], Channel()

    async def scenario():
        assert svc.reserve()
        first = asyncio.create_task(start_build(bot, ask(2, sent, channel), base(), "a"))
        await asyncio.sleep(0.05)
        svc.release()  # freed, but nobody has nudged the queue yet
        second = asyncio.create_task(start_build(bot, ask(3, sent, channel), base(), "b"))
        await asyncio.sleep(0.05)
        assert bot.queue.find(3) is not None  # behind the first, even though the account looked free
        gate.set()
        for t in (first, second):
            t.cancel()
        await asyncio.gather(first, second, return_exceptions=True)

    asyncio.run(scenario())
    assert not len(bot.queue)


def test_leaving_the_queue_gives_the_token_back(tmp_path):
    from basebot.bot import BaseBot, start_build
    from basebot.tokens import Tokens

    svc = BuildService(out_root=tmp_path, name="main")
    tokens = Tokens(tmp_path / "tokens.json")
    tokens.give(5, 2, "test")
    bot = BaseBot(None, None, BuildPool([svc]), tokens=tokens)
    sent, channel = [], Channel()

    async def scenario():
        assert svc.reserve()
        waiting = asyncio.create_task(start_build(bot, ask(5, sent, channel), base(), "mine"))
        await asyncio.sleep(0.05)
        assert tokens.balance(5) == 1  # paid on joining
        view = sent[-1][1]
        edited = []

        async def edit_message(**kw):
            edited.append(kw)
        stranger = ask(6, [], channel)
        stranger.response.send_message = Response(sent).send_message
        await view.leave.callback(stranger)
        assert len(bot.queue) == 1 and "someone else's" in sent[-1][0]
        me = ask(5, [], channel)
        me.response.edit_message = edit_message
        await view.leave.callback(me)
        assert await asyncio.wait_for(waiting, 5) is False
        return edited

    edited = asyncio.run(scenario())
    assert edited[0]["content"].startswith("You left the queue")
    assert tokens.balance(5) == 2 and not len(bot.queue)


def test_status_shows_progress_waits_and_the_queue(tmp_path):
    from basebot.bot import BaseBot, status_embed

    main = BuildService(out_root=tmp_path / "a", name="main")
    alt = BuildService(out_root=tmp_path / "b", name="alt")
    off = BuildService(out_root=tmp_path / "c", name="off")
    bot = BaseBot(None, None, BuildPool([main, alt, off]), frozenset({1}), admin_ids=frozenset({1}))
    now = time.time()
    assert main.reserve() and alt.reserve()
    main.current = Progress(done=100, total=200, started=now - 600)  # 6 s a piece: ~10 min + 4 of fill left
    bot.jobs[alt] = (50, now)  # alt is still getting the game ready
    bot.queue.add(1, "Mine", 120, [main, alt, off])
    bot.queue.add(2, "Theirs", 80, [main])
    e = status_embed(bot, SimpleNamespace(id=1), {off: ("offline", "MuMu instance 2 isn't running")}, now=now)
    fields = {f.name: f.value for f in e.fields}
    assert "2** builds waiting" in e.description
    assert "26% · 100 of 200 pieces" in fields["main"] and "Done in ~14 min" in fields["main"]
    assert "getting the game ready" in fields["alt"]
    assert "Offline" in fields["off"] and "Wait for a new build" not in fields["off"]
    queue = fields["\N{TICKET} Queue"]
    assert "`#1` **Mine** · 120 pieces · starts in ~" in queue and "on alt" in queue and "**you**" in queue
    assert "`#2` **Theirs** · 80 pieces · starts in ~14 min on main" in queue
    assert queue.count("**you**") == 1
    # A member sees the wait and the queue, but nothing about accounts or emulators.
    bot.admin_ids = frozenset()
    e = status_embed(bot, SimpleNamespace(id=1), {off: ("offline", "MuMu instance 2 isn't running")}, now=now)
    names = [f.name for f in e.fields]
    assert names == ["\N{TICKET} Queue"] and "a new build would start in" in e.description
    text = (e.description + e.fields[0].value + e.footer.text).lower()
    assert " on main" not in text and " on alt" not in text and "emulator" not in text


def test_status_works_in_any_channel_for_anyone(tmp_path):
    import discord

    from basebot.bot import BaseBot

    bot = BaseBot(None, None, BuildPool([BuildService(out_root=tmp_path)]), frozenset({1}),
                  allowed_channel_ids=frozenset({100}))
    bot.get_channel = lambda c: SimpleNamespace(guild=SimpleNamespace(id=10)) if c == 100 else None
    assert "status" in {c.name for c in bot.tree.get_commands()}

    def used(name):
        return SimpleNamespace(user=SimpleNamespace(id=7), guild_id=10, channel_id=101,
                               channel=SimpleNamespace(parent_id=None), command=SimpleNamespace(qualified_name=name),
                               type=discord.InteractionType.application_command)
    assert bot.channel_allowed(used("status"))
    assert not bot.channel_allowed(used("scan"))


def test_replays_wait_ahead_of_builds_but_behind_each_other():
    from basebot.build_queue import REPLAY_SECONDS, BuildQueue, plan

    q = BuildQueue()
    a = q.add(1, "build a", 100, ["acc"])
    b = q.add(2, "build b", 100, ["acc"])
    r1 = q.add(3, "Replay scan", 0, ["acc"], kind="replay")
    r2 = q.add(4, "Replay scan", 0, ["acc"], kind="replay")
    assert list(q) == [r1, r2, a, b]
    assert q.find(3) is None and q.find(3, "replay") is r1  # one build and one replay each
    assert q.wanted("acc", "replay") and not q.wanted("other", "replay")
    starts, _ = plan({"acc": 0.0}, list(q))
    assert starts[r2] == ("acc", REPLAY_SECONDS) and starts[a] == ("acc", 2 * REPLAY_SECONDS)


def test_replies_go_to_the_channel_once_the_interaction_has_expired():
    import discord
    from basebot.bot import ChannelReplies

    said, posted = [], []

    class Gone(discord.HTTPException):
        def __init__(self):
            self.status, self.code, self.text = 401, 50027, "Invalid Webhook Token"

    class Followup:
        async def send(self, content=None, **kw):
            if said:
                raise Gone()
            said.append(content)

    class Channel:
        async def send(self, content=None, **kw):
            posted.append(content)

    inter = SimpleNamespace(followup=Followup(), channel=Channel(), user=SimpleNamespace(mention="<@1>", id=1))
    r = ChannelReplies(inter)
    asyncio.run(r.followup.send("first", ephemeral=True))
    asyncio.run(r.followup.send("second"))
    asyncio.run(r.followup.send("third"))
    assert said == ["first"] and posted == ["<@1> second", "<@1> third"]
    assert r.user.id == 1  # everything else is the interaction's


def test_a_full_base_is_quoted_what_builds_really_take():
    """It said 23 min for bases that took 10 to 15 (six builds, 2026-12-21 to 24), and queue waits with it."""
    assert 14 * 60 <= job_seconds(447) <= 17 * 60
