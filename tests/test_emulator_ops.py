"""Keeping the emulators going: popups that block the game, pauses per build, disk space, and
builds or checks that hang."""

import asyncio
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import basebot.bot as botmod
from basebot import navigate, share
from basebot.bot import BaseBot
from basebot.remote_build import BuildNotReady, BuildPool, BuildService

BUTTON = '<node text="RELOAD GAME" bounds="[500,660][700,700]" />'


class Game:
    """An emulator showing ``xml`` (its Android dialogs) over ``frame``."""

    def __init__(self, xml="", frame=None):
        self.xml, self.taps = xml, []
        self.frame = np.full((1200, 1600, 3), 50, np.uint8) if frame is None else frame

    def shell(self, *args):
        return self.xml

    def screenshot(self):
        return self.frame

    def tap(self, x, y):
        self.taps.append((round(x), round(y)))
        self.xml = ""

    def close(self):
        pass


@pytest.fixture
def told(monkeypatch):
    out = []

    async def tell(bot, text):
        out.append(text)

    monkeypatch.setattr(botmod, "tell_admins", tell)
    return out


def service(tmp_path, name="one", device=None, **kw):
    return BuildService(out_root=tmp_path / name, name=name, device_factory=lambda: device, **kw)


def bot_with(*services):
    return BaseBot(None, None, BuildPool(list(services)), frozenset({42}))


# ---- popups that block the game (ISSUES.md 18) -----------------------------------

@pytest.mark.parametrize("text,what", [
    ("Maintenance break! We'll be back soon", "maintenance"),
    ("A new version is out: update required", "update"),
    ("Another device is connecting to this village.", "another device"),
])
def test_a_blocking_popup_is_never_pressed(text, what):
    g = Game(f'<node text="{text}" bounds="[0,0][9,9]" />' + BUTTON)
    with pytest.raises(navigate.GameBlocked, match=what):
        navigate.reload_if_disconnected(g, log=lambda m: None)
    assert g.taps == []


def test_only_the_reload_button_itself_is_pressed(monkeypatch):
    monkeypatch.setattr(navigate.time, "sleep", lambda s: None)
    monkeypatch.setattr(navigate, "screen_state", lambda frame: "village")
    message = '<node text="Connection lost. Please reload the game." bounds="[0,0][100,100]" />'
    g = Game(message + BUTTON)
    assert navigate.reload_if_disconnected(g, log=lambda m: None)
    assert g.taps == [(600, 680)]  # the button, not the message
    g = Game(message)
    assert not navigate.reload_if_disconnected(g, log=lambda m: None) and g.taps == []


def test_a_captured_picture_is_enough(tmp_path, monkeypatch):
    ui = tmp_path / "ui"
    shutil.copytree(share.UI_DIR, ui)
    for old in ui.glob("blocked_*.png"):
        old.unlink()
    monkeypatch.setattr(share, "UI_DIR", ui)
    monkeypatch.setattr(navigate, "UI_DIR", ui)
    title = np.random.default_rng(1).integers(0, 255, (40, 300, 3), np.uint8)
    frame = np.full((1200, 1600, 3), 50, np.uint8)
    frame[300:340, 600:900] = title
    assert not navigate.blocking_pictures() and navigate.blocking_popup(frame) == ""  # not captured yet: skipped
    cv2.imwrite(str(ui / "blocked_update.png"), title)
    assert "update" in navigate.blocking_popup(frame)
    assert navigate.blocking_popup(np.full((1200, 1600, 3), 50, np.uint8)) == ""

    monkeypatch.setattr("basebot.remote_build.probe_device", lambda serial, adb: ("online", ""))
    svc = service(tmp_path, device=Game(frame=frame))
    assert svc.probe() == ("blocked", "the game needs an update")


def test_a_popup_takes_the_account_out_until_its_gone(tmp_path, monkeypatch, told):
    monkeypatch.setattr("basebot.remote_build.probe_device", lambda serial, adb: ("online", ""))
    game = Game('<node text="Maintenance break" bounds="[0,0][9,9]" />')
    svc = service(tmp_path, device=game)
    bot, last = bot_with(svc), {}

    async def go():
        await botmod.watch_once(bot, last)
        assert last[svc] == "blocked" and len(told) == 1 and "maintenance" in told[0]
        await botmod.watch_once(bot, last)
        assert len(told) == 1  # once per change

        entry = bot.queue.add(42, "x", 10, [svc])  # the only account: it isn't probed for the queue
        assert await botmod.pump_queue(bot) == 0 and bot.queue.position(entry) == 1  # keeps its place
        game.xml = ""
        await botmod.watch_once(bot, last)
        assert last[svc] == "online" and "back online" in told[-1]
        await asyncio.sleep(0.05)
        assert entry.future.done() and entry.future.result() is svc  # handed over as soon as it's fixed

    asyncio.run(go())


def test_a_popup_met_while_getting_ready_is_remembered(tmp_path):
    from basebot.tray import IconLibrary

    game = Game('<node text="Another device is connecting" bounds="[0,0][9,9]" />')
    svc = service(tmp_path, device=game, navigate=True)
    assert IconLibrary(svc.icons_dir).entries
    with pytest.raises(BuildNotReady, match="another device"):
        svc.preflight()
    assert "another device" in svc.blocked and game.taps == []


def test_a_blocked_account_shows_on_the_cards(tmp_path):
    from basebot import looks

    svc = service(tmp_path)
    bot, checks = bot_with(svc), {svc: ("blocked", "the game needs an update")}
    assert "stuck on a popup (the game needs an update)" in botmod.accounts_text(bot, checks)
    assert "stuck on a popup" in botmod.not_ready_message([svc], checks)
    assert "Stuck on a popup" in looks.accounts_embed(botmod.account_rows(bot, checks)).fields[0].value


# ---- pauses per build (ISSUES.md 20) ---------------------------------------------

def test_one_accounts_fill_doesnt_slow_another():
    import threading

    from basebot.pace import PACE, SAFE, load, slow

    quick, seen, errors = load(), [], []
    filling, looked = threading.Event(), threading.Event()

    def fill():
        try:
            with slow():
                filling.set()
                assert looked.wait(5)
                assert all(PACE[k] == v for k, v in SAFE.items())
            assert all(PACE[k] == v for k, v in quick.items())
        except BaseException as e:  # noqa: BLE001 - shown below: it's in a thread
            errors.append(e)

    t = threading.Thread(target=fill)
    t.start()
    assert filling.wait(5)
    seen = {k: PACE[k] for k in quick}  # another account's main build, at the same moment
    looked.set()
    t.join(5)
    assert seen == quick and not errors
    with slow():  # one inside another: still slow until the outer one ends
        with slow():
            pass
        assert PACE["drop_step"] == SAFE["drop_step"]
    assert PACE["drop_step"] == quick["drop_step"]


# ---- disk space (ISSUES.md 21) ---------------------------------------------------

def make_run(folder, name):
    run = folder / name
    (run / "debug").mkdir(parents=True)
    (run / "debug" / "a_before.png").write_bytes(b"x" * 1000)
    for f in ("layout.json", "build.log", "start.png", "grid.json", "report.json", "final.png"):
        (run / f).write_text("{}")
    return run


def test_old_debug_pictures_go_and_the_rest_stays(tmp_path):
    from datetime import datetime

    from basebot import disk

    now = datetime(2026, 12, 24, 12).timestamp()
    root = tmp_path / "builds"
    old, fresh = make_run(root, "20261201-100000"), make_run(root, "20261220-100000")
    held, alt_old = make_run(root / "alt", "20261115-100000"), make_run(root / "alt", "20261116-100000")
    newest = make_run(root / "alt", "20261117-100000")  # old, but its account's newest: may be resumed
    (root / "alt" / "slot3.json").write_text('{"run": "20261115-100000"}')
    other = root / "alt" / "notes" / "debug"  # not a run
    other.mkdir(parents=True)

    assert disk.tidy(root, 0, now) == (0, 0) and (old / "debug").exists()  # 0: keep them all
    assert disk.tidy(root, 14, now) == (2, 2000)
    assert not (old / "debug").exists() and not (alt_old / "debug").exists()
    assert all((r / "debug").exists() for r in (fresh, held, newest)) and other.exists()
    assert sorted(p.name for p in old.iterdir()) == ["build.log", "final.png", "grid.json", "layout.json",
                                                     "report.json", "start.png"]
    assert disk.tidy(root, 14, now) == (0, 0)


def test_no_build_starts_on_a_full_disk(tmp_path, monkeypatch, told):
    free = [1.0]
    monkeypatch.setattr("basebot.remote_build.free_gb", lambda p: free[0])
    monkeypatch.setattr("basebot.disk.free_gb", lambda p: free[0])

    def touched():
        raise AssertionError("the emulator was used")

    svc = BuildService(out_root=tmp_path / "one", name="one", device_factory=touched, min_free_gb=2)
    with pytest.raises(BuildNotReady, match="disk space") as e:
        svc.preflight()
    assert "disk space" in botmod.friendly_error(e.value, admin=False)  # members may see it as it is
    bot, seen = bot_with(svc), {}

    async def go():
        await botmod.watch_disk(bot, seen)
        await botmod.watch_disk(bot, seen)
        assert len(told) == 1 and "1.0 GB left" in told[0]  # said once
        free[0] = 50.0
        await botmod.watch_disk(bot, seen)
        assert len(told) == 2 and "room again" in told[1]

    asyncio.run(go())
    svc.check_space()


def test_the_watchdog_tidies_once_a_day(tmp_path, monkeypatch, told):
    calls = []
    monkeypatch.setattr("basebot.disk.tidy", lambda root, days, now: calls.append((root, days)) or (0, 0))
    bot, seen = bot_with(service(tmp_path)), {}
    bot.keep_debug_days = 14

    async def go():
        for hours in (0, 1, 23, 25):
            await botmod.watch_disk(bot, seen, now=1e9 + hours * 3600)

    asyncio.run(go())
    assert calls == [(tmp_path / "one", 14)] * 2


def test_disk_settings(monkeypatch):
    from basebot import config

    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for name in ("KEEP_DEBUG_DAYS", "MIN_FREE_GB"):
        monkeypatch.delenv(name, raising=False)
    cfg = config.load_config()
    assert (cfg.keep_debug_days, cfg.min_free_gb) == (14, 2)
    monkeypatch.setenv("KEEP_DEBUG_DAYS", "3")
    monkeypatch.setenv("MIN_FREE_GB", "0")
    cfg = config.load_config()
    assert (cfg.keep_debug_days, cfg.min_free_gb) == (3, 0)


# ---- hangs (ISSUES.md D-extra) ---------------------------------------------------

def test_one_bad_account_doesnt_stop_the_watchdog(tmp_path, monkeypatch, told):
    import subprocess
    import threading

    monkeypatch.setattr(botmod, "HEAL_LIMIT", 0.2)
    let_go = threading.Event()
    up = lambda: ("online", "")  # noqa: E731
    broken, hung, last_one = (service(tmp_path, n, probe=up) for n in ("broken", "hung", "last"))

    def boom(state):
        raise subprocess.TimeoutExpired("adb", 30)

    seen = []
    broken.heal = boom
    hung.heal = lambda state: not let_go.wait(10)
    last_one.heal = lambda state: bool(seen.append(state))
    bot, last = bot_with(broken, hung, last_one), {}

    async def go():
        try:
            await botmod.watch_once(bot, last)
            assert seen == ["online"] and last[last_one] == "online"
            assert last[broken] == last[hung] == "offline"
            assert len(told) == 2 and "it stopped answering" in told[1]
            assert not broken.busy and hung.busy  # not handed out while something hangs on it
        finally:
            let_go.set()
        for _ in range(200):
            if not hung.busy:
                break
            await asyncio.sleep(0.01)
        assert not hung.busy  # and back once it lets go

    asyncio.run(go())


def test_an_account_that_hangs_when_looked_at_counts_as_offline(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(botmod, "PROBE_LIMIT", 0.2)
    let_go = threading.Event()
    hung = service(tmp_path, "hung", probe=lambda: let_go.wait(10) and ("online", ""))
    fine = service(tmp_path, "fine", probe=lambda: ("online", ""))

    async def go():
        try:
            return await botmod.check_accounts(bot_with(hung, fine))
        finally:
            let_go.set()

    assert asyncio.run(go()) == {hung: ("offline", "it stopped answering"), fine: ("online", "")}


class Card:
    channel = None

    def __init__(self):
        self.embeds = []

    async def edit(self, embed=None, **kw):
        self.embeds.append(embed)


@pytest.fixture
def quick_stall(monkeypatch):
    monkeypatch.setattr(botmod, "STALL_AFTER", 0.3)
    monkeypatch.setattr(botmod, "STALL_LOOK", 0.05)
    monkeypatch.setattr(botmod, "STALL_GRACE", 0.3)


def test_a_hung_build_is_ended_and_its_account_kept_back(tmp_path, quick_stall, told):
    import threading

    let_go = threading.Event()
    svc = service(tmp_path)
    svc.build = lambda *a: let_go.wait(10)
    bot, card = bot_with(svc), Card()
    assert svc.reserve()

    async def go():
        try:
            await botmod.run_build(bot, card, None, "Mine", None, SimpleNamespace(id=42, mention="<@42>"), None, svc)
            assert "stopped responding" in card.embeds[-1].description and "/resume" in card.embeds[-1].description
            assert len(told) == 1 and "still not answering" in told[0]
            assert svc.busy and svc.cancelling  # its thread still has the emulator
        finally:
            let_go.set()
        for _ in range(200):
            if not svc.busy:
                break
            await asyncio.sleep(0.01)
        assert not svc.busy

    asyncio.run(go())


def test_a_build_that_keeps_logging_isnt_stalled(tmp_path, quick_stall):
    import time

    svc = service(tmp_path)

    def slow_but_fine(*a):
        for _ in range(8):
            time.sleep(0.1)
            svc._sign = time.monotonic()  # as each logged line does
        return "built"

    svc.build = slow_but_fine
    assert asyncio.run(botmod.build_or_stall(svc)) == "built" and not svc.cancelling


def test_a_stalled_build_that_can_stop_frees_its_account(tmp_path, quick_stall, told):
    from basebot.autobuild import BuildCancelled

    svc = service(tmp_path)

    def circles(*a):
        assert svc._cancel.wait(10)
        raise BuildCancelled()

    svc.build = circles
    bot, card = bot_with(svc), Card()
    assert svc.reserve()

    async def go():
        await botmod.run_build(bot, card, None, "Mine", None, SimpleNamespace(id=42, mention="<@42>"), None, svc)
        await asyncio.sleep(0.05)

    asyncio.run(go())
    assert "stopped responding" in card.embeds[-1].description and not svc.busy and len(told) == 1


def test_mumus_library_not_answering_is_an_error_not_a_hang(monkeypatch):
    import threading

    from basebot import mumu_ipc

    let_go = threading.Event()

    class Lib:
        hang = False
        gone = []

        def nemu_connect(self, root, index):
            return 7

        def nemu_get_display_id(self, handle, package, app):
            return 0

        def nemu_disconnect(self, handle):
            self.gone.append(handle)

        def nemu_input_event_touch_down(self, handle, display, x, y):
            if self.hang:
                let_go.wait(10)
            return 0

        def nemu_input_event_touch_up(self, handle, display):
            return 0

    lib = Lib()
    monkeypatch.setattr(mumu_ipc.MuMuIPC, "_load", classmethod(lambda cls, dll: lib))
    monkeypatch.setattr(mumu_ipc, "CALL_WAIT", 0.2)
    try:
        ipc = mumu_ipc.MuMuIPC(0, "root", "dll", touch_map="same")
        ipc.width, ipc.height = 1600, 1200
        ipc.down(5, 5)
        assert ipc.pressed
        ipc.up()
        ipc.close()
        assert lib.gone == [7] and not ipc.handle

        ipc = mumu_ipc.MuMuIPC(0, "root", "dll", touch_map="same")
        ipc.width, ipc.height = 1600, 1200
        lib.hang = True
        with pytest.raises(mumu_ipc.IPCError, match="didn't answer"):
            ipc.down(5, 5)
        with pytest.raises(mumu_ipc.IPCError, match="stopped answering"):
            ipc.up()  # at once: it isn't waited for again
        ipc.close()
        assert not ipc.handle and lib.gone == [7]
    finally:
        let_go.set()


# ---- a replay scan's token (ISSUES.md D-extra 2) ---------------------------------

@pytest.mark.parametrize("where", ["defer", "choosing", "queueing", "cancelled"])
def test_a_replay_that_fails_before_its_opened_gives_the_token_back(tmp_path, monkeypatch, where):
    from basebot.tokens import Tokens

    said = []

    async def send(text=None, **kw):
        said.append(text)

    async def defer(**kw):
        if where == "defer":
            raise RuntimeError("Discord went away")

    async def fails(*a, **kw):
        raise asyncio.CancelledError if where == "cancelled" else RuntimeError("boom")

    svc = service(tmp_path)
    bot = bot_with(svc)
    bot.tokens = Tokens(tmp_path / "tokens.json")
    bot.tokens.give(7, 1)
    if where in ("choosing", "cancelled"):
        monkeypatch.setattr(botmod, "replay_account", fails)
    elif where == "queueing":
        assert svc.reserve()  # busy: it joins the queue
        monkeypatch.setattr(botmod, "wait_in_queue", fails)
    user = SimpleNamespace(id=7, mention="<@7>", roles=[])
    who = SimpleNamespace(user=user, channel=SimpleNamespace(send=send),
                          response=SimpleNamespace(send_message=send, defer=defer),
                          followup=SimpleNamespace(send=send))
    link = "https://link.clashofclans.com/en?action=OpenReplay&id=1-2"

    async def go():
        if where == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await botmod.replay_scan(bot, who, link)
        else:
            assert await botmod.replay_scan(bot, who, link) is False
            assert "Your token was given back" in said[-1] and "boom" not in said[-1]
        assert bot.tokens.balance(7) == 1

    asyncio.run(go())
