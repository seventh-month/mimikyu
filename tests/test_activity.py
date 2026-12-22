"""The editor as a Discord Activity: the bot's web server, Edit opening it, and Build it from it."""

import asyncio
from types import SimpleNamespace

import discord
from aiohttp.test_utils import TestClient, TestServer

from basebot.activity import ActivityServer, EditSession
from basebot.layout import Building, Layout

from test_tokens import ALICE, interaction, make_bot, user

TOKENS = {"tok-alice": ALICE}


def server(tmp_path, on_session=None, on_build=None):
    page = tmp_path / "editor.html"
    page.write_text("<html>editor</html>", encoding="utf-8")

    async def whoami(token):
        return TOKENS.get(token)

    async def session(uid):
        return {"layout": None, "user": uid}

    async def build(uid, layout, title):
        return True, [f"{uid} {len(layout.buildings)} {title}"]

    return ActivityServer(lambda: 1234, "secret", on_session or session, on_build or build, page=page,
                          whoami=whoami)


def run(srv, scenario):
    async def go():
        async with TestClient(TestServer(srv.app)) as client:
            return await scenario(client)
    return asyncio.run(go())


def test_server_serves_the_page_and_checks_who_is_asking(tmp_path):
    srv = server(tmp_path)

    async def scenario(c):
        assert "editor" in await (await c.get("/")).text()
        assert (await (await c.get("/api/config")).json()) == {"client_id": "1234"}
        assert (await c.get("/api/session")).status == 401  # not signed in
        assert (await c.get("/api/session", headers={"Authorization": "Bearer nope"})).status == 401
        me = {"Authorization": "Bearer tok-alice"}
        assert (await (await c.get("/api/session", headers=me)).json())["user"] == ALICE
        body = {"title": "Mine", "buildings": [{"type": "cannon", "x": 3, "y": 4, "level": None}]}
        r = await (await c.post("/api/build", json=body, headers=me)).json()
        assert r == {"ok": True, "messages": [f"{ALICE} 1 Mine"]}
        bad = await c.post("/api/build", json={"buildings": [{"type": "cannon"}]}, headers=me)
        assert bad.status == 400
        empty = await (await c.post("/api/build", json={"buildings": []}, headers=me)).json()
        assert not empty["ok"]
        assert (await c.post("/api/build", json=body)).status == 401  # nobody builds as someone else

    run(srv, scenario)


class Channel:
    def __init__(self, cid=500):
        self.id, self.sent = cid, []
        self.guild = None

    async def send(self, text=None, **kw):
        self.sent.append(text)
        return SimpleNamespace(edit=None)


def editor_bot(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    channel = Channel()
    monkeypatch.setattr(bot, "get_channel", lambda cid: channel if cid == channel.id else None)

    async def fetch_user(uid):
        return user(uid)

    monkeypatch.setattr(bot, "fetch_user", fetch_user)
    return bot, main, channel, botmod


def test_build_it_in_the_editor_starts_a_build_as_that_member(tmp_path, monkeypatch):
    bot, main, channel, botmod = editor_bot(tmp_path, monkeypatch)
    layout = Layout(buildings=[Building("cannon", 5, 5)])
    ok, msgs = asyncio.run(botmod.build_from_editor(bot, ALICE, layout, ""))
    assert not ok and "Edit" in msgs[0]  # never pressed Edit

    bot.edit_sessions[ALICE] = EditSession(ALICE, layout, "Scan", channel.id)
    started = []

    async def fake_start(bot_, it, layout_, title, ticket=None, **kw):
        started.append((it.user.id, title, len(layout_.buildings)))
        await it.followup.send("Started: you'll be pinged here when it's done.", ephemeral=True)
        return True

    monkeypatch.setattr(botmod, "start_build", fake_start)
    too_many = Layout(buildings=[Building("air_defense", 3 * i, 30) for i in range(6)])
    ok, msgs = asyncio.run(botmod.build_from_editor(bot, ALICE, too_many, ""))
    assert not ok and "6 × Air Defense: a base can have 5" in msgs[0] and not started  # never more than a base has
    edited = Layout(buildings=[Building("mortar", 6, 6), Building("wall", 0, 0)])
    ok, msgs = asyncio.run(botmod.build_from_editor(bot, ALICE, edited, ""))
    assert ok and started == [(ALICE, "Scan", 2)]
    assert msgs[0].startswith("Started") and "<#500>" in msgs[-1]
    assert bot.edit_sessions[ALICE].layout is edited  # Edit again reopens what was built


def test_a_slow_start_tells_the_channel_afterwards(tmp_path, monkeypatch):
    bot, main, channel, botmod = editor_bot(tmp_path, monkeypatch)
    bot.edit_sessions[ALICE] = EditSession(ALICE, Layout(buildings=[Building("mortar", 5, 5)]), "Scan", channel.id)
    monkeypatch.setattr(botmod, "EDITOR_ANSWER_SECONDS", 0.05)

    async def scenario():
        gate = asyncio.Event()

        async def slow_start(bot_, it, layout_, title, ticket=None, **kw):
            await gate.wait()
            await it.followup.send("Can't start yet: the game isn't open", ephemeral=True)
            return False

        monkeypatch.setattr(botmod, "start_build", slow_start)
        ok, msgs = await botmod.build_from_editor(bot, ALICE, bot.edit_sessions[ALICE].layout, "")
        assert ok and "getting the game ready" in msgs[-1]
        gate.set()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert channel.sent and channel.sent[-1].startswith(f"<@{ALICE}> Can't start yet")


def test_edit_opens_the_activity_or_falls_back_to_the_link(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    layout = Layout(buildings=[Building("cannon", 5, 5)])
    launched = []

    class Response:
        def __init__(self, fail=False):
            self.fail, self.sent, self.done = fail, [], False

        async def launch_activity(self):
            if self.fail:
                raise discord.HTTPException(SimpleNamespace(status=400, reason="no"), "Activities not enabled")
            launched.append(True)
            self.done = True

        def is_done(self):
            return self.done

        async def send_message(self, content=None, ephemeral=False, **kw):
            self.sent.append(content)
            self.done = True

    def press(fail=False):
        return SimpleNamespace(user=user(ALICE), channel_id=500, guild_id=None, response=Response(fail))

    assert not botmod.editor_on(bot)
    bot.editor_server = object()  # the server is running
    assert botmod.editor_on(bot)
    i = press()
    asyncio.run(botmod.open_editor(bot, i, layout, "Scan"))
    assert launched and bot.edit_sessions[ALICE].layout is layout and bot.edit_sessions[ALICE].channel_id == 500

    bot.editor_url = "https://e.example/editor.html"
    i = press(fail=True)  # Activities not enabled yet: the hosted page instead
    asyncio.run(botmod.open_editor(bot, i, layout, "Scan"))
    assert "https://e.example/editor.html#BB1." in i.response.sent[-1]


def test_editor_session(tmp_path):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    assert asyncio.run(botmod.editor_session(bot, ALICE))["layout"] is None
    bot.edit_sessions[ALICE] = EditSession(ALICE, Layout(title="T", buildings=[Building("cannon", 5, 5)]), "T", 500)
    s = asyncio.run(botmod.editor_session(bot, ALICE))
    assert s["can_build"] and s["layout"]["buildings"][0]["type"] == "cannon"
    bot.edit_sessions[ALICE].created -= 7 * 3600
    assert asyncio.run(botmod.editor_session(bot, ALICE))["layout"] is None  # expired with the scan's buttons


def test_global_sync_keeps_the_activity_launch_command():
    """With Activities on, Discord owns a "Launch" Entry Point command and refuses a bulk
    update without it (error 50240), so it goes back in the payload with the bot's own."""
    from basebot.bot import sync_global_commands

    sent = {}

    async def get_global_commands(app_id):
        return [{"id": "1", "application_id": "9", "version": "5", "name": "launch", "description": "",
                 "type": 4, "handler": 2, "integration_types": [0, 1], "contexts": [0, 1, 2]},
                {"id": "2", "name": "old", "description": "gone", "type": 1}]

    async def bulk_upsert_global_commands(app_id, payload):
        sent["app"], sent["payload"] = app_id, payload

    tree = discord.app_commands.CommandTree(discord.Client(intents=discord.Intents.none()))

    @tree.command(name="ping", description="pong")
    async def ping(inter):  # pragma: no cover - never run
        pass

    bot = SimpleNamespace(tree=tree, application_id=9,
                          http=SimpleNamespace(get_global_commands=get_global_commands,
                                               bulk_upsert_global_commands=bulk_upsert_global_commands))
    asyncio.run(sync_global_commands(bot))
    names = [c["name"] for c in sent["payload"]]
    assert sent["app"] == 9 and names == ["ping", "launch"]
    launch = sent["payload"][1]
    assert launch["type"] == 4 and launch["handler"] == 2 and launch["id"] == "1"
    assert "application_id" not in launch and "version" not in launch


def test_privacy_and_terms_pages_are_served(tmp_path):
    from pathlib import Path
    srv = server(tmp_path)
    for name in ("privacy", "terms"):
        (tmp_path / f"{name}.html").write_text(f"<html>{name} page</html>", encoding="utf-8")

    async def scenario(c):
        assert "privacy page" in await (await c.get("/privacy")).text()
        assert "terms page" in await (await c.get("/terms")).text()

    run(srv, scenario)
    (tmp_path / "bare").mkdir()
    run(server(tmp_path / "bare"), _missing)  # no pages next to the editor: 404, not a crash
    real = Path("web")
    for name in ("privacy", "terms"):  # the real pages exist, are linked to each other and say who isn't involved
        text = (real / f"{name}.html").read_text(encoding="utf-8")
        assert "Supercell" in text and ('href="terms"' in text or 'href="privacy"' in text)


async def _missing(c):
    assert (await c.get("/privacy")).status == 404
