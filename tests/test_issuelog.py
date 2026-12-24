"""The error log on disk, /report (members tell the owner about a problem) and /issues (admins)."""

import asyncio
import json
import logging
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from basebot import issuelog
from basebot.bot import GLOBAL_COMMANDS, BaseBot, report_problem, share_layout, show_issues
from basebot.issuelog import Reports, group, read_errors
from basebot.remote_build import BuildPool, BuildService, LayoutNotFinished

ADMIN, MEMBER, OWNER = 1, 42, 1369326130623942706


@pytest.fixture
def logs(tmp_path):
    """The log files on, and everything put back afterwards."""
    root = logging.getLogger()
    before, hooks, level = list(root.handlers), (sys.excepthook, threading.excepthook), root.level
    root.setLevel(logging.INFO)
    assert issuelog.start(tmp_path / "logs", secrets=("s3cret", None, ""))
    yield tmp_path / "logs"
    for h in [h for h in root.handlers if h not in before]:
        root.removeHandler(h)
        h.close()
    root.setLevel(level)
    sys.excepthook, threading.excepthook = hooks


def boom(text):
    try:
        raise ValueError(text)
    except ValueError as e:
        return e


def test_errors_are_kept_with_their_traceback_and_where_and_never_a_key(logs):
    log = logging.getLogger("basebot")
    log.info("all fine")
    log.error("build failed", exc_info=boom("bad key s3cret"), extra={"ctx": {"member_id": 42, "layout": "My base"}})
    (e,) = read_errors(logs)
    assert e["error_type"] == "ValueError" and "Traceback" in e["traceback"]
    assert e["where"] == {"member_id": 42, "layout": "My base"}
    everything = (logs / "bot.log").read_text() + (logs / "errors.jsonl").read_text()
    assert "all fine" in everything and "s3cret" not in everything and "[hidden]" in everything


def test_crashes_outside_any_command_are_kept_too(logs):
    e = boom("main died")
    sys.excepthook(type(e), e, e.__traceback__)
    t = threading.Thread(target=lambda: 1 / 0)
    t.start()
    t.join()
    assert [x["error_type"] for x in read_errors(logs)] == ["ValueError", "ZeroDivisionError"]


def test_the_same_error_is_shown_once_with_a_count(tmp_path):
    now = time.time()

    def line(age, **kw):
        return json.dumps({"time": now - age, "level": "ERROR", "logger": "x", **kw})
    (tmp_path / "errors.jsonl.1").write_text(line(9 * 86400, what="old") + "\n" + line(50, what="checkout 12 failed"))
    (tmp_path / "errors.jsonl").write_text("\n".join([
        line(20, what="checkout 13 failed"), line(5, what="a warning", level="WARNING"), '{"time": 1', "[]"]))
    found = group(read_errors(tmp_path, days=7, now=now))
    assert [(p.last["what"], p.count) for p in found] == [("checkout 13 failed", 2), ("a warning", 1)]
    assert "x2" in issuelog.error_file(found)


def test_no_place_for_the_log_doesnt_stop_the_bot(tmp_path):
    (tmp_path / "file").write_text("")
    before = list(logging.getLogger().handlers)
    assert issuelog.start(tmp_path / "file") is False
    assert logging.getLogger().handlers == before


class Picture:
    def __init__(self, name="../../oops.png", size=3):
        self.filename, self.size = name, size

    async def read(self):
        return b"png"


def make(tmp_path, builder=None):
    bot = BaseBot(None, None, builder or BuildPool([BuildService(out_root=tmp_path / "b", name="main")]),
                  frozenset({MEMBER}), admin_ids=frozenset({ADMIN}))
    bot.reports, bot.logs_dir, bot.dms = Reports(tmp_path / "reports"), tmp_path / "logs", []

    class User:
        def __init__(self, uid):
            self.uid = uid

        async def send(self, text, files=()):
            bot.dms.append((self.uid, text, list(files)))
    bot.get_user = User
    return bot


def asks(uid, private=True):
    sent = []

    async def say(text=None, ephemeral=False, **kw):
        assert ephemeral or not private  # nobody else sees any of this
        sent.append((text, kw))

    async def defer(**kw):
        assert kw.get("ephemeral") or not private
    channel = SimpleNamespace(id=555, name="builds", guild=SimpleNamespace(id=10, name="Bases"))
    return SimpleNamespace(user=SimpleNamespace(id=uid), channel=channel, sent=sent,
                           response=SimpleNamespace(send_message=say, defer=defer), followup=SimpleNamespace(send=say))


def test_a_report_is_kept_and_reaches_the_owner(tmp_path):
    svc = BuildService(out_root=tmp_path / "b", name="main")
    run = tmp_path / "b" / "20261224-120000"
    run.mkdir(parents=True)
    (run / "layout.json").write_text("{}")
    bot = make(tmp_path, BuildPool([svc]))
    bot.started_by[svc] = MEMBER
    i = asks(MEMBER)
    assert asyncio.run(report_problem(bot, i, " Walls are missing ", Picture()))
    assert "#1" in i.sent[-1][0]
    ((uid, text, files),) = bot.dms
    assert uid == OWNER and "Walls are missing" in text and "<@42>" in text and "<#555>" in text
    assert "20261224-120000" in text and "/issues done:1" in text and len(files) == 1
    kept = Reports(tmp_path / "reports").open()  # after a restart
    assert kept[0]["text"] == "Walls are missing" and kept[0]["member_id"] == MEMBER
    assert [f.name for f in (tmp_path / "reports").glob("*.png")] == ["report-1.png"]  # not the member's file name


def test_long_reports_fit_a_dm(tmp_path):
    bot = make(tmp_path)
    asyncio.run(report_problem(bot, asks(MEMBER), "_*" * 750))
    assert len(bot.dms[0][1]) <= 2000 and "/issues done:1" in bot.dms[0][1]


def test_reports_that_arent_taken(tmp_path):
    bot = make(tmp_path)
    for bad in (Picture("virus.exe"), Picture(size=9 * 1024 ** 2)):
        i = asks(MEMBER)
        assert not asyncio.run(report_problem(bot, i, "look", bad))
        assert "wasn't sent" in i.sent[-1][0]
    assert not asyncio.run(report_problem(bot, asks(MEMBER), "   "))
    assert not bot.reports.items and not bot.dms
    for _ in range(issuelog.REPORTS_PER_HOUR):
        assert asyncio.run(report_problem(bot, asks(MEMBER), "again"))
    i = asks(MEMBER)
    assert not asyncio.run(report_problem(bot, i, "again")) and "in an hour" in i.sent[-1][0]
    assert asyncio.run(report_problem(bot, asks(43), "someone else still can"))


def test_an_unreadable_reports_file_is_set_aside(tmp_path):
    (tmp_path / "reports.json").write_text("{broken")
    r = Reports(tmp_path)
    r.add("new", {})
    assert len(Reports(tmp_path).items) == 1
    assert [f.read_text() for f in tmp_path.glob("reports-unreadable-*")] == ["{broken"]


def test_admins_see_reports_and_errors_and_close_them(tmp_path, logs):
    bot = make(tmp_path)
    asyncio.run(report_problem(bot, asks(MEMBER), "Walls are missing"))
    for n in range(60):
        logging.getLogger("basebot").error("%s failed", "abcdefghij"[n % 10] * (n + 1), exc_info=boom("x" * 300))
    i = asks(ADMIN)
    asyncio.run(show_issues(bot, i))
    embed = i.sent[-1][1]["embed"]
    assert "Walls are missing" in embed.fields[0].value and embed.fields[1].name == "Errors: 60"
    assert all(len(f.value) <= 1024 for f in embed.fields) and "more" in embed.fields[1].value
    details = i.sent[-1][1]["file"].fp.read().decode()
    assert "REPORT #1" in details and "Traceback" in details

    asyncio.run(show_issues(bot, i, done=1))
    assert "closed" in i.sent[-1][0] and not bot.reports.open()
    asyncio.run(show_issues(bot, i, done=1))
    assert "no open report #1" in i.sent[-1][0]

    member = asks(MEMBER)
    asyncio.run(show_issues(bot, member))
    assert member.sent == [("Only bot admins can see the issues.", {})]


def test_a_layout_the_game_wont_save_is_logged(tmp_path, logs, monkeypatch):
    """It doesn't take the account out of use, so it isn't in emulator_issues: only here."""
    svc = BuildService(out_root=tmp_path / "b", name="main")
    bot = make(tmp_path, BuildPool([svc]))
    bot.started_by[svc] = MEMBER

    def full(*a, **kw):
        raise LayoutNotFinished("no room for what's left")
    monkeypatch.setattr(svc, "share", full)
    assert asyncio.run(share_layout(bot, asks(MEMBER, private=False), save=True, service=svc, title="My base")) is False
    (e,) = [x for x in read_errors(logs) if x["level"] == "ERROR"]
    assert e["error"] == "no room for what's left"
    assert e["where"]["layout"] == "My base" and e["where"]["account"] == "main" and e["where"]["member_id"] == MEMBER


def test_a_failed_build_is_logged_with_whose_it_was_and_its_folder(tmp_path, logs, monkeypatch):
    from basebot.bot import run_build
    from basebot.layout import Building, Layout

    svc = BuildService(out_root=tmp_path / "b", name="main")
    run = tmp_path / "b" / "20261224-120000"
    run.mkdir(parents=True)
    (run / "layout.json").write_text("{}")
    bot = make(tmp_path, BuildPool([svc]))

    def fail(*a, **kw):
        raise ValueError("lost the grid")
    monkeypatch.setattr(svc, "build", fail)

    async def edit(**kw):
        pass
    status = SimpleNamespace(channel=asks(MEMBER).channel, edit=edit, id=9, jump_url="https://discord.com/x")
    assert svc.reserve()
    asyncio.run(run_build(bot, status, Layout(buildings=[Building("gold_mine", 3, 3)]), "My base", None,
                          SimpleNamespace(id=MEMBER), svc=svc))
    (e,) = [x for x in read_errors(logs) if x["level"] == "ERROR"]
    assert e["what"] == "build failed" and e["error"] == "lost the grid" and "Traceback" in e["traceback"]
    assert e["where"]["newest_run_folder"] == str(run) and e["where"]["member_id"] == MEMBER
    assert e["where"]["layout"] == "My base" and e["where"]["account"] == "main"


def test_the_commands_are_there(tmp_path):
    bot = make(tmp_path)
    assert {"report", "issues"} <= {c.name for c in bot.tree.get_commands()}
    assert "report" in GLOBAL_COMMANDS  # also for someone whose channel is gone
    assert bot.tree.get_command("issues").default_permissions.administrator
    assert bot.tree.get_command("report").default_permissions is None
