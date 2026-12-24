"""Scans that go wrong in ways nobody planned for (ISSUES.md B and E-extra): there's always a
reply, a paid scan's token and a free scan are given back, and old scan buttons grey out."""

import asyncio
import io
import subprocess
import threading
import time
from types import SimpleNamespace

import discord
import numpy as np
import pytest
from discord import app_commands

import basebot.bot as botmod
from basebot.bot import FRIENDLY
from test_tokens import ADMIN, ALICE, BOB, WL, Attachment, base, make_bot, user

FROZEN = subprocess.TimeoutExpired(["adb", "shell", "screencap"], 30)


def run(coro):
    return asyncio.run(coro)


def not_found():
    return discord.NotFound(SimpleNamespace(status=404, reason="Not Found"), "Unknown interaction")


class Replies:
    """An interaction's response and followup, keeping every reply as text (an embed as
    "title: description")."""

    def __init__(self, fail_on=""):
        self.sent, self.views, self.done, self.fail_on = [], [], False, fail_on

    def is_done(self):
        return self.done

    async def send_message(self, text=None, ephemeral=False, embed=None, view=None, **kw):
        self.done = True
        self.sent.append(text if text is not None else f"{embed.title}: {embed.description}")

    async def defer(self, **kw):
        self.done = True

    async def send(self, text=None, ephemeral=False, embed=None, view=None, **kw):
        said = text if text is not None else f"{embed.title}: {embed.description}"
        if self.fail_on and said.startswith(self.fail_on):
            raise not_found()
        self.sent.append(said)
        self.views.append(view)
        return SimpleNamespace(id=len(self.sent), channel=SimpleNamespace(id=77))


def interaction(u, replies=None):
    r = replies or Replies()
    return SimpleNamespace(user=u, guild_id=None, response=r, followup=r, command=SimpleNamespace(name="scan"))


class BrokenScanner:
    corner_model = None

    def __init__(self, error):
        self.error = error

    def scan(self, path, title):
        raise self.error


# ---- issue 4: anything going wrong in a scan ----------------------------------------------------

def test_an_unexpected_scan_error_gives_the_token_back_and_says_so(tmp_path):
    bot, _ = make_bot(tmp_path, BrokenScanner(MemoryError()))
    bot.tokens.give(ALICE, 1)
    i = interaction(user(ALICE))
    paid = run(botmod.pay_for_scan(bot, i))
    assert paid[1] and bot.tokens.balance(ALICE) == 0
    assert run(botmod.send_scan(bot, i, Attachment(), "t", None, *paid)) is False
    assert bot.tokens.balance(ALICE) == 1
    assert any("Couldn't scan that" in s and FRIENDLY in s for s in i.response.sent)
    assert i.response.sent[-1] == "Your token was given back."
    assert [c.label for c in i.response.views[0].children] == ["Rescan"]  # they can try again
    assert "MemoryError" not in " ".join(i.response.sent)  # members don't see the error itself


def test_whitelisted_members_and_admins_get_a_reply_too(tmp_path):
    import cv2

    bot, _ = make_bot(tmp_path, BrokenScanner(cv2.error("bad image")))
    member = interaction(user(WL))
    run(botmod.scan_command(bot, member, Attachment()))
    assert len(member.response.sent) == 1 and FRIENDLY in member.response.sent[0]  # not "thinking…" forever
    admin = interaction(user(ADMIN))
    run(botmod.scan_command(bot, admin, Attachment()))
    assert "`error`: bad image" in admin.response.sent[0] and FRIENDLY not in admin.response.sent[0]


def test_a_free_scan_that_breaks_is_given_back(tmp_path):
    bot, _ = make_bot(tmp_path, BrokenScanner(RuntimeError("cuda out of memory")))
    bot.free_scans = 2
    i = interaction(user(BOB))
    assert botmod.on_trial(bot, user(BOB))
    run(botmod.scan_command(bot, i, Attachment()))
    assert bot.members.free_used(BOB) == 0 and FRIENDLY in i.response.sent[0]


def test_a_failure_after_reading_the_base_is_handled_too(tmp_path, monkeypatch):
    from test_tokens import Scanner

    bot, _ = make_bot(tmp_path, Scanner())

    def broken(layout):
        raise ValueError("render broke")  # a ValueError past the scan: not "Can't read that"

    monkeypatch.setattr(botmod, "render_png_bytes", broken)
    bot.tokens.give(ALICE, 1)
    i = interaction(user(ALICE))
    paid = run(botmod.pay_for_scan(bot, i))
    assert not run(botmod.send_scan(bot, i, Attachment(), "t", None, *paid))
    assert bot.tokens.balance(ALICE) == 1 and FRIENDLY in i.response.sent[0]


def test_a_rescan_of_an_upload_discord_no_longer_has_asks_for_it_again(tmp_path):
    from test_tokens import Scanner

    class Expired(Attachment):
        async def read(self):
            raise not_found()

    bot, _ = make_bot(tmp_path, Scanner())
    i = interaction(user(WL))
    assert not run(botmod.send_scan(bot, i, Expired(), "t"))
    assert "Can't read that" in i.response.sent[0] and "upload the screenshot again" in i.response.sent[0]


# ---- the global error handler -------------------------------------------------------------------

def test_any_command_error_gets_a_private_reply(tmp_path):
    bot, _ = make_bot(tmp_path)
    error = app_commands.CommandInvokeError(SimpleNamespace(name="scan"), KeyError("x"))

    i = interaction(user(ALICE))  # nothing said yet: the response itself
    run(bot.tree.on_error(i, error))
    assert i.response.sent == [FRIENDLY]

    i = interaction(user(ADMIN))  # already deferred ("thinking…"): a followup
    i.response.done = True
    run(bot.tree.on_error(i, error))
    assert i.response.sent == ["Something went wrong: `KeyError`: 'x'"]

    i = interaction(user(ALICE), Replies(fail_on=FRIENDLY))  # the interaction ran out: no crash
    i.response.done = True
    run(bot.tree.on_error(i, error))


# ---- issue 28: old scan buttons -----------------------------------------------------------------

def test_scan_buttons_grey_out_when_they_stop_working(tmp_path, monkeypatch):
    from test_tokens import Scanner

    bot, _ = make_bot(tmp_path, Scanner())
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    edits = []

    class Partial:
        def __init__(self, channel_id, message_id=None):
            self.where = (channel_id, message_id)

        def get_partial_message(self, message_id):
            return Partial(self.where[0], message_id)

        async def edit(self, view=None, **kw):
            edits.append((self.where, [c.disabled for c in view.children]))

    monkeypatch.setattr(bot, "get_partial_messageable", lambda channel_id: Partial(channel_id))

    async def go():
        i = interaction(user(WL))
        await botmod.send_scan(bot, i, Attachment(), "t")
        view = i.response.views[-1]
        assert view.message is not None and not any(c.disabled for c in view.children)
        await view.on_timeout()
        assert edits == [((77, view.message.id), [True] * len(view.children))]

        saved = SimpleNamespace(link="https://link.clashofclans.com/en?action=OpenLayout&id=x")
        linked = botmod.ScanView(bot, Attachment(), "t", base(), owner=WL, saved=saved)
        await linked.on_timeout()  # never sent: nothing to edit, and the link button still works
        assert [c.disabled for c in linked.children if c.url] == [False]
        assert all(c.disabled for c in linked.children if not c.url) and len(edits) == 1

    run(go())


# ---- issue 3: a frozen emulator during a replay scan ----------------------------------------------

def test_a_replay_scan_on_a_frozen_emulator_gives_the_token_back(tmp_path):
    from test_replay import LINK, FakeGame, _bot, _interaction

    bot, svc, scanned = _bot(tmp_path, FakeGame())

    def frozen(link):
        raise FROZEN

    svc.capture_replay = frozen
    bot.tokens.give(9, 1)
    who = _interaction(9)
    assert not run(botmod.replay_scan(bot, who, LINK))
    assert bot.tokens.balance(9) == 1 and not svc.busy and not scanned
    assert "Couldn't open the replay" in who.sent[-1] and FRIENDLY in who.sent[-1]
    assert "Your token was given back." in who.sent[-1] and "TimeoutExpired" not in who.sent[-1]

    admin = _interaction(42)
    assert not run(botmod.replay_scan(bot, admin, LINK))
    assert "`TimeoutExpired`" in admin.sent[-1] and not svc.busy


# ---- /addbase -----------------------------------------------------------------------------------

def test_addbase_stops_on_a_frozen_emulator_and_frees_the_account(tmp_path):
    from test_layout_link import LINK, make_bot as addbase_bot, run as addbase

    bot, acc = addbase_bot(tmp_path)
    other, third = LINK.replace("AAAARg", "BBBBRg"), LINK.replace("AAAARg", "CCCCRg")
    real = acc.capture_layout

    def capture(link):
        if link == other:
            raise FROZEN
        return real(link)

    acc.capture_layout = capture
    r = addbase(bot, 1, f"{LINK} {other} {third}")
    assert "Added **1** of 3" in r.sent[-1] and "2. \N{CROSS MARK} couldn't open it: `TimeoutExpired`" in r.sent[-1]
    assert "3. not tried" in r.sent[-1] and acc.reserve()


def test_addbase_results_go_by_dm_when_the_interaction_ran_out(tmp_path):
    from test_layout_link import LINK, Replies as LinkReplies, make_bot as addbase_bot

    class Late(LinkReplies):
        async def send(self, text=None, wait=False, **kw):
            if text and text.startswith("Added"):
                raise not_found()
            return await super().send(text, wait, **kw)

    bot, acc = addbase_bot(tmp_path)
    dms, r = [], Late()
    who = SimpleNamespace(id=1, roles=[], send=lambda text: _record(dms, text))
    run(botmod.add_base(bot, SimpleNamespace(user=who, guild_id=None, response=r, followup=r), LINK))
    assert len(dms) == 1 and dms[0].startswith("Added **1** of 1 base")


async def _record(into, text):
    into.append(text)


def test_addbase_refuses_a_decompression_bomb(monkeypatch):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (100, 100)).save(out, format="PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # 10 000 pixels is over twice that
    with pytest.raises(ValueError, match="far too big"):
        botmod._as_png(out.getvalue())


# ---- one YOLO model, several scans at once --------------------------------------------------------

def test_the_building_model_runs_one_scan_at_a_time():
    from basebot.detect import YoloDetector

    running, most = [0], [0]

    class Model:
        def predict(self, image, **kw):
            running[0] += 1
            most[0] = max(most[0], running[0])
            time.sleep(0.02)
            running[0] -= 1
            empty = SimpleNamespace(tolist=lambda: [])
            return [SimpleNamespace(names={}, boxes=SimpleNamespace(xyxy=empty, cls=empty, conf=empty))]

    det = YoloDetector.__new__(YoloDetector)
    det.model, det._lock, det.conf, det.fill_conf, det.imgsz = Model(), threading.Lock(), 0.35, 0.05, 1280
    threads = [threading.Thread(target=det.boxes, args=(np.zeros((4, 4, 3), np.uint8),)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most[0] == 1
