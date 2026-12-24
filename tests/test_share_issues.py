"""A failed share takes the emulator out of use until a bot admin clears it (/fixed), DMs the
owner the channel and emulator, and keeps a log of what went wrong."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from basebot.layout import Building, Layout
from basebot.remote_build import BuildNotReady, BuildPool, BuildService

OWNER = 1369326130623942706


class Screen:
    def screenshot(self):
        return np.zeros((12, 16, 3), np.uint8)


def broken_share(monkeypatch, error=None):
    from basebot import share
    from basebot.share import ShareError

    def fail(device, slot=3, log=print):
        raise error or ShareError("The Share panel didn't open. Is the layout finished and saved?")
    monkeypatch.setattr(share, "share_link", fail)
    monkeypatch.setattr(share, "save_layout", lambda device, log=print: None)


def test_a_failed_share_flags_the_emulator_and_logs_it(tmp_path, monkeypatch):
    broken_share(monkeypatch)
    issues = tmp_path / "issues"
    svc = BuildService(out_root=tmp_path / "b", name="account_one", serial="127.0.0.1:16384",
                       device_factory=Screen, issues_dir=issues)
    with pytest.raises(BuildNotReady, match="Share panel"):
        svc.share(context={"how": "/share", "channel_id": 555, "channel": "#builds"})
    assert svc.issue is not None and not svc.reserve()  # never used again...
    assert not svc.busy  # ...but not stuck as "busy" either
    record = json.loads((issues / "account_one.json").read_text())
    assert record["emulator"] == "127.0.0.1:16384" and record["channel_id"] == 555
    assert "Share panel" in record["error"] and "Traceback" in record["traceback"]
    assert record["screenshot"].endswith("account_one.png") and Path(record["screenshot"]).exists()
    log = [json.loads(line) for line in (issues / "log.jsonl").read_text().splitlines()]
    assert [e["event"] for e in log] == ["flagged"]

    # A restart keeps it out of use.
    again = BuildService(out_root=tmp_path / "b", name="account_one", device_factory=Screen, issues_dir=issues)
    assert again.issue is not None and not again.reserve()

    # Until an admin clears it.
    assert again.clear_issue(by="otto") is not None and again.reserve()
    assert not (issues / "account_one.json").exists()
    log = [json.loads(line) for line in (issues / "log.jsonl").read_text().splitlines()]
    assert [e["event"] for e in log] == ["flagged", "cleared"] and log[1]["by"] == "otto"


def test_an_unreachable_emulator_or_any_other_error_flags_it_too(tmp_path, monkeypatch):
    from basebot.device import DeviceError

    def gone():
        raise DeviceError("device offline")
    svc = BuildService(out_root=tmp_path, device_factory=gone, issues_dir=tmp_path / "i")
    with pytest.raises(BuildNotReady, match="Can't reach"):
        svc.share()
    assert svc.issue["error"].startswith("Can't reach") and "screenshot" not in svc.issue

    broken_share(monkeypatch, ValueError("odd frame"))
    other = BuildService(out_root=tmp_path, name="b", device_factory=Screen, issues_dir=tmp_path / "i")
    with pytest.raises(ValueError):
        other.share()
    assert other.issue["error_type"] == "ValueError"


def test_a_share_turned_away_because_a_build_is_running_isnt_an_issue(tmp_path):
    svc = BuildService(out_root=tmp_path, device_factory=Screen)
    svc._lock.acquire()
    with pytest.raises(RuntimeError, match="a build is running"):
        svc.share()
    assert svc.issue is None


class Channel:
    id, name = 555, "otto-builds"
    guild = SimpleNamespace(id=10, name="Base Builders")

    def __init__(self):
        self.sent = []

    async def send(self, *a, **kw):
        self.sent.append((a, kw))


def interaction(uid, sent):
    async def say(text=None, ephemeral=False, **kw):
        sent.append(text)

    return SimpleNamespace(user=SimpleNamespace(id=uid, __str__=lambda self: "otto"), channel=Channel(),
                           message=None,
                           response=SimpleNamespace(send_message=say, defer=lambda **kw: asyncio.sleep(0)),
                           followup=SimpleNamespace(send=say))


def test_save_and_share_failing_dms_the_owner_and_takes_the_account_out(tmp_path, monkeypatch):
    from basebot.bot import BaseBot, fixed_text, share_layout, start_build

    broken_share(monkeypatch)
    svc = BuildService(out_root=tmp_path / "b", name="account_one", serial="127.0.0.1:16384",
                       device_factory=Screen, issues_dir=tmp_path / "issues")
    other = BuildService(out_root=tmp_path / "c", name="account_two", device_factory=Screen)
    bot = BaseBot(None, None, BuildPool([svc, other]), frozenset({42}), admin_ids=frozenset({1}))
    dms = {}

    class User:
        def __init__(self, uid):
            self.uid = uid

        async def send(self, text, files=()):
            dms[self.uid] = (text, list(files))
    bot.get_user = User
    assert "fixed" in {c.name for c in bot.tree.get_commands()}

    sent = []
    assert asyncio.run(share_layout(bot, interaction(42, sent), save=True, service=svc, title="My base")) is False
    assert "Share panel" in sent[-1] and "owner has been told" in sent[-1]
    text, files = dms[OWNER]
    assert "account_one" in text and "127.0.0.1:16384" in text  # the emulator
    assert "<#555>" in text and "#otto-builds" in text and "Base Builders" in text  # the channel
    assert "https://discord.com/channels/10/555" in text and "<@42>" in text and "My base" in text
    assert "Save & share button" in text and "log.jsonl" in text and len(files) == 1 and len(text) <= 2000
    assert svc.issue["channel_id"] == 555 and svc.issue["member_id"] == 42

    # Out of use: pressing Save & share again, or a new build, never touches it.
    monkeypatch.setattr(svc, "share", lambda *a, **kw: pytest.fail("used a flagged emulator"))
    assert asyncio.run(share_layout(bot, interaction(42, sent), save=True, service=svc)) is False
    assert "out of use" in sent[-1]
    one = Layout(buildings=[Building("gold_mine", 3, 3)])
    assert asyncio.run(start_build(bot, interaction(42, sent), one, "x", service=svc)) is False
    assert "being fixed" in sent[-1]

    # Only a bot admin clears it.
    assert "Only bot admins" in fixed_text(bot, SimpleNamespace(id=42))
    assert "back in use" in fixed_text(bot, SimpleNamespace(id=1, __str__=lambda self: "admin"))
    assert svc.issue is None and svc.reserve()
    assert "No account is out of use" in fixed_text(bot, SimpleNamespace(id=1))


def test_accounts_and_status_show_the_flagged_account(tmp_path):
    from basebot import looks
    from basebot.bot import BaseBot, account_rows, free_in, not_ready_message

    svc = BuildService(out_root=tmp_path / "a", name="main")
    bot = BaseBot(None, None, BuildPool([svc]), frozenset({1}), admin_ids=frozenset({1}))
    svc.flag_issue(BuildNotReady("The share helper didn't receive a link."))
    (row,) = account_rows(bot)
    assert row[:2] == ("main", "issue") and "didn't receive a link" in row[2]
    assert "Out of use" in looks.accounts_embed([row]).fields[0].value
    assert free_in(bot)[svc] is None  # the queue doesn't wait on it
    assert "out of use after a failed share" in not_ready_message([svc], {})
