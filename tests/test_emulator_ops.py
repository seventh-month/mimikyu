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
        assert await botmod.pump_queue(bot) == 1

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
