"""/dashboard: what's noted as members use the bot, and the page made from it."""

import asyncio
import io
import json
import time
import zipfile
from datetime import datetime
from types import SimpleNamespace

import discord
import pytest
from PIL import Image

from basebot import bot as botmod
from basebot import dashboard, dashpic
from basebot.bot import BaseBot, ResultView, show_dashboard
from basebot.library import LayoutLibrary
from basebot.members import Members
from basebot.remote_build import BuildPool, BuildService
from basebot.usage import UsageLog

ADMIN, MEMBER = 1, 1369326130623942706  # a real-sized ID: too big for a JavaScript number
NOW = datetime(2026, 12, 24, 12).timestamp()


def run_folder(root, stamp, statuses=None):
    d = root / stamp
    d.mkdir(parents=True)
    (d / "layout.json").write_text("{}")
    if statuses is not None:
        (d / "report.json").write_text(json.dumps({"steps": [{"type": "wall", "status": s} for s in statuses]}))


def data_in(page):
    """What the page's script gets."""
    return json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])


def make(tmp_path):
    bot = BaseBot(None, None, BuildPool([BuildService(out_root=tmp_path / "builds" / "main", name="main")]),
                  admin_ids=frozenset({ADMIN}), members=Members(tmp_path / "members.json"))
    bot.usage = UsageLog(tmp_path / "usage.jsonl")
    return bot


def asks(uid, name="Ann"):
    sent = []

    async def say(text=None, ephemeral=False, **kw):
        assert ephemeral  # nobody else sees any of this
        sent.append((text, kw))

    async def defer(ephemeral=False, **kw):
        assert ephemeral
    return SimpleNamespace(user=SimpleNamespace(id=uid, display_name=name), sent=sent,
                           response=SimpleNamespace(send_message=say, defer=defer), followup=SimpleNamespace(send=say))


def test_the_log_keeps_what_happened_and_skips_broken_lines(tmp_path):
    log = UsageLog(tmp_path / "new" / "usage.jsonl")
    who = SimpleNamespace(id=MEMBER, display_name="Ann \N{GHOST}")
    log.add("scan", who, now=20, ok=True, how="replay")
    log.add("command", who, now=10, name_of="tokens give")
    with log.path.open("a") as f:
        f.write('[]\n{"kind": "scan"}\n{"at": 1')
    first, second = log.read()
    assert (first["kind"], first["name_of"]) == ("command", "tokens give")
    assert second == {"at": 20, "kind": "scan", "user": MEMBER, "name": "Ann \N{GHOST}", "ok": True, "how": "replay"}


def test_a_log_that_cant_be_written_never_stops_the_bot(tmp_path):
    (tmp_path / "file").write_text("")
    log = UsageLog(tmp_path / "file" / "usage.jsonl")
    log.add("scan")
    assert log.read() == [] and UsageLog(None).read() == []


def test_the_numbers_come_from_the_files_the_bot_keeps(tmp_path):
    builds = tmp_path / "builds"
    run_folder(builds / "main", "20261224-100000", ["placed", "corrected", "failed"])
    run_folder(builds / "alt", "20261020-100000", ["placed"])
    run_folder(builds / "main", "20261224-110000")  # stopped early
    run_folder(builds / "main", "20261224-100000-leftovers", ["placed"])
    members = Members(None)
    members.record_build(MEMBER, "Ring", "https://link/1", 18.0, 2, 3, now=NOW)
    members.record_build(MEMBER, "Old", "https://link/2", now=NOW - 60 * 86400)
    log = UsageLog(tmp_path / "usage.jsonl")
    log.add("scan", SimpleNamespace(id=7, display_name="Bo"), now=NOW - 5, ok=False, how="screenshot")
    log.add("card", SimpleNamespace(id=7, display_name="Bobby"), now=NOW)

    d = dashboard.gather([builds], members, log, bases=4, now=NOW)
    assert [(b["account"], b["on_target"], b["pieces"]) for b in d["builds"]] == [("alt", 1, 1), ("main", 2, 3)]
    assert len(d["stopped"]) == 1 and d["since"] == NOW - 5
    assert [s["title"] for s in d["shares"]] == ["Old", "Ring"]
    assert d["names"] == {"7": "Bobby"} and dashboard.nameless(d) == [MEMBER]
    assert dict(dashboard.headline(d)) == {"Scans": "1", "Builds": "1", "Bases shared": "1", "Active members": "2"}


def test_a_title_cant_break_out_of_the_page(tmp_path):
    members = Members(None)
    members.record_build(MEMBER, "</script><script>alert(1)</script>", "javascript:alert(1)", now=NOW)
    d = dashboard.gather([], members, UsageLog(None), now=NOW)
    page = dashboard.page(d)
    assert page.count("</script>") == 1 and "\\u003c/script>" in page
    assert data_in(page) == d


def test_admins_get_the_page_privately_and_members_dont(tmp_path):
    bot = make(tmp_path)
    bot.members.record_build(MEMBER, "Ring", "https://link/1")
    bot.members.record_build(8, "Gone", "https://link/2")
    bot.get_user = lambda uid: None

    async def fetch(uid):
        if uid == 8:
            raise discord.NotFound(SimpleNamespace(status=404, reason=""), "deleted")
        return SimpleNamespace(display_name="Ann")
    bot.fetch_user = fetch
    i = asks(ADMIN)
    asyncio.run(show_dashboard(bot, i))
    ((_, kw),) = i.sent
    assert {f.name: f.value for f in kw["embed"].fields}["Bases shared"] == "2"
    picture, page = kw["files"]  # no bare .html: Discord would show its code
    assert (picture.filename, page.filename) == ("dashboard.png", "dashboard.zip")
    assert kw["embed"].image.url == "attachment://dashboard.png"
    assert Image.open(picture.fp).format == "PNG"
    got = data_in(zipfile.ZipFile(page.fp).read("dashboard.html").decode())
    assert got["names"] == {str(MEMBER): "Ann"} and {s["user"] for s in got["shares"]} == {str(MEMBER), "8"}

    member = asks(MEMBER)
    asyncio.run(show_dashboard(bot, member))
    assert member.sent == [("Only bot admins can see the dashboard.", {})]


def test_the_picture_copes_with_nothing_and_with_a_lot():
    empty = dashboard.gather([], Members(None), UsageLog(None), now=NOW)
    small = Image.open(io.BytesIO(dashpic.png(empty)))
    many = [{"at": NOW - i * 3600, "user": str(i % 12), "name_of": f"command {i % 12}", "ok": True} for i in range(900)]
    full = {**empty, "since": NOW - 900 * 3600, "scans": many, "commands": many, "shares": many, "cards": many,
            "builds": [{"at": NOW, "on_target": 9, "pieces": 10}], "names": {"1": "\u67d2 \N{GHOST} " + "long" * 40}}
    big = Image.open(io.BytesIO(dashpic.png(full)))
    assert small.width == big.width and big.height > small.height


@pytest.mark.parametrize("result", [True, "saved", False])
def test_scans_are_noted_with_how_they_went(tmp_path, monkeypatch, result):
    bot = make(tmp_path)

    async def scan(*a):
        return result
    monkeypatch.setattr(botmod, "_send_scan", scan)
    images = [botmod.CapturedImage(b"", "x.png")] if result == "saved" else [object()]
    assert asyncio.run(botmod.send_scan(bot, asks(MEMBER), images, "t")) == result
    (e,) = bot.usage.read()
    assert (e["kind"], e["user"], e["ok"]) == ("scan", MEMBER, result)
    assert e["how"] == ("replay" if result == "saved" else "screenshot")


def test_commands_and_share_cards_are_noted(tmp_path, monkeypatch):
    bot = make(tmp_path)
    i = asks(MEMBER)
    i.type, i.command = discord.InteractionType.application_command, SimpleNamespace(qualified_name="tokens balance")
    monkeypatch.setattr(BaseBot, "channel_allowed", lambda self, i: True)
    assert asyncio.run(bot.tree.interaction_check(i))
    i.type = discord.InteractionType.autocomplete  # typing isn't using
    assert asyncio.run(bot.tree.interaction_check(i))

    async def card():
        view = ResultView(bot, "https://link/1", "Ring", b"png")
        await view.card.callback(asks(MEMBER))
    monkeypatch.setattr(botmod.brag, "card_png", lambda *a: b"png")
    asyncio.run(card())
    assert [(e["kind"], e.get("name_of")) for e in bot.usage.read()] == [("command", "tokens balance"), ("card", None)]


def test_the_page_without_the_bot_changes_no_file(tmp_path):
    data = tmp_path / "data"
    LayoutLibrary(data / "saved_layouts.db").db.execute(
        "INSERT INTO saved (layout_json, pieces, link, saved_at) VALUES (?, 1, 'l', ?), (?, 1, 'old', 1)",
        ("{}", time.time(), "{}")).connection.commit()
    before = {f: f.read_bytes() for f in data.iterdir()}
    out = dashboard.write(tmp_path / "out" / "d.html", tmp_path / "none", data)
    assert data_in(out.read_text(encoding="utf-8"))["bases"] == 1
    assert {f: f.read_bytes() for f in data.iterdir()} == before
