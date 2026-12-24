"""The buttons under a scan keep working after a restart (basebot/scans.py, bot.restore_scans)."""

import asyncio
import time
from types import SimpleNamespace

import discord
import pytest

import basebot.bot as botmod
from basebot.build_queue import BuildLedger
from basebot.remote_build import BuildPool, BuildService
from basebot.scans import BUTTON_SECONDS, KeptScan, ScanStore, Shot
from basebot.tokens import Tokens
from test_scan_errors import Replies, interaction, not_found
from test_tokens import ADMIN, ALICE, BOB, Scanner, base, user

ROOM = 77


class Upload:
    """An uploaded screenshot, as Discord gives it."""
    filename, size, url = "base.png", 10, "https://cdn.discordapp.com/ephemeral-attachments/1/2/base.png?ex=1"

    async def read(self):
        return b"png"


@pytest.fixture(autouse=True)
def _quick_picture(monkeypatch):
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")


def start(tmp_path, scanner=None):
    """The bot as it starts: all it knows is what's on disk."""
    tokens = Tokens(tmp_path / "tokens.json")
    if not tokens.known(ALICE):
        tokens.give(ALICE, 1)
    bot = botmod.BaseBot(scanner or Scanner(), None, BuildPool([BuildService(out_root=tmp_path / "builds")]),
                         admin_ids=frozenset({ADMIN}), tokens=tokens)
    bot.build_state = BuildLedger(tmp_path / "build_state.json")
    bot.scans = ScanStore(tmp_path / "scans.db")
    bot.edits = []

    def channel(cid):
        def message(mid):
            async def edit(view):
                bot.edits.append((cid, mid, [(c.label, c.disabled) for c in view.children]))
            return SimpleNamespace(id=mid, channel=SimpleNamespace(id=cid), edit=edit)
        return SimpleNamespace(get_partial_message=message)
    bot.get_partial_messageable = channel
    return bot


def restore(bot):
    botmod.restore_scans(bot, botmod.restore_tickets(bot))


async def scan(bot, images=None, who=ALICE):
    """A paid /scan; the view under the reply."""
    i = interaction(user(who))
    paid = await botmod.pay_for_scan(bot, i)
    await botmod.send_scan(bot, i, images or Upload(), "Mine", None, *paid)
    return next(v for v in i.response.views if v is not None)


async def press(bot, message_id, button, who=ALICE):
    """Press a button as Discord reports it: only the message and the button's id."""
    i = interaction(user(who), Replies())
    i.message = SimpleNamespace(id=message_id, edit=lambda **kw: asyncio.sleep(0))
    i.data, i.modals, i.files = {}, [], []

    async def send_modal(modal):
        i.modals.append(modal)
    i.response.send_modal = send_modal
    said = i.response.send_message

    async def send_message(text=None, file=None, **kw):
        i.files.append(file)
        await said(text, **kw)
    i.response.send_message = send_message
    store = bot._connection._view_store
    store.dispatch_view(discord.ComponentType.button.value, button, i)
    for _ in range(5):
        await asyncio.sleep(0)
    return i


def test_scan_buttons_work_after_a_restart(tmp_path, monkeypatch):
    started = []

    async def start_build(bot, i, layout, title, ticket=None):
        started.append((layout, title, ticket))
        return True
    monkeypatch.setattr(botmod, "start_build", start_build)

    async def go():
        old = await scan(start(tmp_path))
        ids = {c.label: c.custom_id for c in old.children}
        assert set(ids) == {"Build it", "Rescan", "layout.json"}
        mid = old.message.id

        bot = start(tmp_path)
        assert not (await press(bot, mid, ids["layout.json"])).files  # without restoring: nothing answers
        restore(bot)
        i = await press(bot, mid, ids["layout.json"])
        assert i.files[0].fp.read().decode() == base().to_json()
        i = await press(bot, mid, ids["layout.json"], who=BOB)  # still only for whoever scanned it
        assert i.files == [None] and "Only whoever ran this scan" in i.response.sent[-1]
        i = await press(bot, mid, ids["Rescan"])
        assert i.modals[0].name.default == "Mine" and i.modals[0].ticket is bot.open_tickets[ALICE]

        await press(bot, mid, ids["Build it"])
        [(layout, title, ticket)] = started
        assert layout == base() and title == "Mine"
        assert ticket is bot.open_tickets[ALICE] and ticket.user == ALICE  # the scan's own token pays for it

        again = start(tmp_path)  # and after another restart it still shows it was built
        restore(again)
        [view] = [v for v in again.persistent_views if isinstance(v, botmod.ScanView)]
        assert view.build_it.disabled and view.build_it.label == "Building"
    asyncio.run(go())


def test_a_scan_whose_token_moved_on_isnt_paid_for_after_a_restart(tmp_path):
    async def go():
        bot = start(tmp_path)
        first = await scan(bot)
        second = await scan(bot)  # her unused token moved here
        first.message.id, second.message.id = 1, 2
        with bot.scans.db as db:
            db.execute("UPDATE scans SET message=2 WHERE id=?", (second.scan_id,))

        bot = start(tmp_path)
        restore(bot)
        views = {v.message.id: v for v in bot.persistent_views if isinstance(v, botmod.ScanView)}
        assert not views[1].ticket.paid and views[2].ticket.user == ALICE
        i = interaction(user(ALICE))
        assert not await botmod.start_build(bot, i, base(), "t", ticket=views[1].ticket)
        assert bot.tokens.balance(ALICE) == 0 and views[2].ticket.paid  # out of tokens; the other scan keeps its own
    asyncio.run(go())


def test_a_rescan_after_a_restart_fetches_the_upload_again(tmp_path):
    async def go():
        old = await scan(start(tmp_path))
        bot = start(tmp_path)
        restore(bot)
        image = next(v for v in bot.persistent_views if v.scan_id == old.scan_id).image
        asked = []

        async def cdn(url):
            asked.append(url)
            if len(asked) > 1:
                raise not_found()  # the link ran out
            return b"png"
        bot.http.get_from_cdn = cdn
        assert (await botmod.scan_attachment(bot.scanner, image, "t")).layout == base()
        assert asked == [Upload.url]
        with pytest.raises(ValueError, match="upload the screenshot again"):
            await botmod.scan_attachment(bot.scanner, image, "t")
    asyncio.run(go())


def test_a_replays_own_screenshot_is_kept(tmp_path):
    async def go():
        await scan(start(tmp_path), botmod.CapturedImage(b"the picture", "replay_link.png"))
        bot = start(tmp_path)
        restore(bot)
        [view] = [v for v in bot.persistent_views if isinstance(v, botmod.ScanView)]
        assert await view.image.read() == b"the picture" and view.image.size == 11
    asyncio.run(go())


def test_buttons_still_stop_after_six_hours(tmp_path, monkeypatch):
    async def go():
        bot = start(tmp_path)
        old, recent = await scan(bot), await scan(bot)
        bot.scans.used(old.scan_id, time.time() - BUTTON_SECONDS - 1)  # ran out while the bot was off
        bot.scans.used(recent.scan_id, time.time() - BUTTON_SECONDS + 0.5)

        bot = start(tmp_path)
        restore(bot)
        assert [v.scan_id for v in bot.persistent_views] == [recent.scan_id]
        await asyncio.sleep(0.05)
        greyed = (ROOM, old.message.id, [("Build it", True), ("Rescan", True), ("layout.json", True)])
        assert bot.edits == [greyed]  # greyed out at once
        [view] = bot.persistent_views
        bot.scans.used(recent.scan_id, time.time() - BUTTON_SECONDS + 1.5)  # pressed: a while longer
        await asyncio.sleep(0.8)
        assert not view.is_finished()
        await asyncio.sleep(1.2)
        assert view.is_finished() and len(bot.edits) == 2 and not bot.scans.all()
    asyncio.run(go())


def test_the_bot_restores_them_as_it_starts(tmp_path, monkeypatch):
    async def nothing(*a, **kw):
        pass
    monkeypatch.setattr(botmod, "sync_global_commands", nothing)

    async def go():
        old = await scan(start(tmp_path))
        bot = start(tmp_path)
        bot._connection.application_id = 1
        await bot.setup_hook()
        assert old.scan_id in [getattr(v, "scan_id", None) for v in bot.persistent_views]
        assert bot.open_tickets[ALICE].id == old.ticket.id
        for t in (bot._pump_task, bot._watch_task, *bot._scan_timers):
            t.cancel()
    asyncio.run(go())


def test_the_store_never_stops_the_bot(tmp_path):
    path = tmp_path / "scans.db"
    path.write_bytes(b"not a database, " * 100)
    assert ScanStore(path).all() == []  # kept in memory instead
    store = ScanStore(tmp_path / "ok.db")
    store.keep(KeptScan("a", 1, 2, ALICE, "t", "x", [Shot("a.png", 3, "https://u")], base(), "https://link"))
    store.keep(KeptScan("b", 1, 3, ALICE, "t", "x", [Shot("a.png", 3, data=b"p")]))
    store.db.execute("UPDATE scans SET layout_json='[' WHERE id='a'")
    [b] = store.all()  # the one that can't be read is left out
    assert b.id == "b" and b.layout is None and b.shots == [Shot("a.png", 3, "", b"p")]
    store.forget("b")
    assert store.all() == [] and not store.db.execute("SELECT * FROM pictures").fetchall()
