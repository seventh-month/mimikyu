"""Opening a replay from the battle log (basebot/replay.py) and /replay, on a fake game made of
the saved UI crops."""

import asyncio
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from basebot import replay
from basebot.share import UI_DIR

ROWS = (368, 571, 774)  # Replay buttons' centres in the log, as in the game (x 966)


def _screen(*parts):
    img = np.full((1200, 1600, 3), 50, np.uint8)
    for name, x, y in parts:
        t = cv2.imread(str(UI_DIR / name))
        img[y:y + t.shape[0], x:x + t.shape[1]] = t
    return img


def _at(name, cx, cy):
    t = cv2.imread(str(UI_DIR / name))
    return name, int(cx - t.shape[1] / 2), int(cy - t.shape[0] / 2)


class FakeGame:
    """village -> (Battle) Multiplayer -> (paper and pen) battle log -> (Replay) replay ->
    (pause) paused -> (Return Home) village. ``replays``: how many Replay buttons each log shows."""

    TAPS = {  # screen -> [(template, centre, next screen)]
        "village": [("battle_button.png", (117, 1092), "multiplayer"),
                    ("home_build_button.png", (1480, 1090), "village")],
        "multiplayer": [("battle_log_button.png", (155, 323), "log")],
        "replay": [("return_home_button.png", (117, 1089), "village"),
                   ("replay_pause_button.png", (1405, 1115), "paused")],
        "paused": [("return_home_button.png", (117, 1089), "village"),
                   ("replay_play_button.png", (1405, 1115), "paused")],
    }

    def __init__(self, replays=None, starts=True):
        self.replays = replays or {"attack": 3, "defense": 2}
        self.state, self.which, self.taps = "village", "defense", []
        self.starts = starts  # False: tapping Replay never opens the replay

    def _log_parts(self):
        parts = [_at("battle_log_close.png", 1496, 189), _at("battle_log_battle_tab.png", 577, 195),
                 _at("ranked_battle_tab.png", 1020, 195), _at("attack_log_label.png", 977, 280),
                 _at("defense_log_label.png", 652, 280)]
        return parts + [_at(replay.REPLAY_BUTTON, 966, y) for y in ROWS[:self.replays[self.which]]]

    def _parts(self):
        if self.state == "popup":  # the game's message for a link it can't open: nothing we know
            return []
        if self.state == "log":
            return self._log_parts()
        return [_at(name, *c) for name, c, _ in self.TAPS[self.state]]

    def screenshot(self):
        return _screen(*self._parts())

    links = {"2-13805682661"}  # replays the game can still open

    def shell(self, *args):
        cmd = " ".join(args)
        if cmd.startswith("am start"):
            self.intents = getattr(self, "intents", []) + [cmd]
            rid = cmd.split("&id=")[1].split("&")[0].split("'")[0]
            self.state = "replay" if rid in self.links else "popup"
        return ""

    def key(self, name):
        if name == "BACK" and self.state in ("multiplayer", "popup"):
            self.state = "village"

    def tap(self, x, y):
        self.taps.append((self.state, round(x), round(y)))
        if self.state == "log":
            if abs(y - 189) < 30 and x > 1400:
                self.state = "multiplayer"
            elif abs(y - 280) < 30:
                self.which = "attack" if x > 800 else "defense"
            elif abs(x - 966) < 80:
                row = next(i for i, r in enumerate(ROWS) if abs(y - r) < 25)
                assert row < self.replays[self.which]
                self.opened = (self.which, row + 1)
                if self.starts:
                    self.state = "replay"
            return
        for name, (cx, cy), nxt in self.TAPS[self.state]:
            if abs(x - cx) < 60 and abs(y - cy) < 60:
                self.state = nxt
                return
        raise AssertionError(f"tapped nothing on {self.state} at {x:.0f},{y:.0f}")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


def test_finds_every_replay_button_top_to_bottom():
    game = FakeGame()
    game.state, game.which = "log", "attack"
    assert [round(y) for _, y in replay.replay_buttons(game.screenshot())] == list(ROWS)
    game.which = "defense"
    assert len(replay.replay_buttons(game.screenshot())) == 2
    assert replay.replay_buttons(_screen()) == []


def test_captures_a_replay_paused_and_goes_home():
    game = FakeGame()
    frame = replay.capture_replay(game, 2, "attack", log=lambda m: None)
    assert game.opened == ("attack", 2)
    assert replay._find(frame, "replay_play_button.png") is not None  # taken paused
    assert game.state == "village"
    # never touched anything but the buttons it means to (Revenge etc. are not in the fake)
    assert [s for s, _, _ in game.taps] == ["village", "multiplayer", "log", "log", "log", "replay", "paused"]


def test_too_few_replays_says_so_and_goes_home():
    game = FakeGame({"attack": 0, "defense": 2})
    with pytest.raises(replay.ReplayError, match="No replays"):
        replay.capture_replay(game, 1, "attack", log=lambda m: None)
    assert game.state == "village"
    game = FakeGame()
    with pytest.raises(replay.ReplayError, match="only 2 replays"):
        replay.capture_replay(game, 3, "defense", log=lambda m: None)
    assert game.state == "village"


def test_a_replay_that_never_starts(monkeypatch):
    clock = iter(range(0, 10_000, 5))
    monkeypatch.setattr(time, "time", lambda: next(clock))
    game = FakeGame(starts=False)
    with pytest.raises(replay.ReplayError, match="didn't start"):
        replay.capture_replay(game, 1, "defense", log=lambda m: None)
    assert game.state == "village"  # closed the log and the Battle menu behind it


def test_wont_leave_a_screen_it_doesnt_know():
    game = FakeGame()
    game.state = "paused"
    game.TAPS = dict(FakeGame.TAPS, paused=[])  # nothing recognisable on screen
    with pytest.raises(replay.ReplayError, match="Couldn't get the game back to the village"):
        replay.open_battle_log(game, log=lambda m: None)


# ---- /replay --------------------------------------------------------------

def _interaction(uid):
    sent = []

    class Response:
        async def send_message(self, text=None, **kw):
            sent.append(text)

        async def defer(self, **kw):
            pass

    class Followup:
        async def send(self, text=None, embed=None, file=None, view=None, **kw):
            sent.append(text if text is not None else embed.title + ": " + (embed.description or ""))

    return SimpleNamespace(user=SimpleNamespace(id=uid), response=Response(), followup=Followup(), sent=sent)


def _bot(tmp_path, game):
    from basebot.bot import BaseBot
    from basebot.layout import Building, Layout
    from basebot.pipeline import ScanResult
    from basebot.remote_build import BuildService
    from basebot.tokens import Tokens

    scanned = []

    class Scanner:
        corner_model = None

        def scan(self, path, title):
            scanned.append((path.name, title, cv2.imread(str(path)).shape))
            layout = Layout(buildings=[Building("town_hall", 20, 20)], title=title)
            return ScanResult(layout=layout, grid=None, frame=None, notes=[])

    svc = BuildService(out_root=tmp_path, device_factory=lambda: game)
    bot = BaseBot(Scanner(), None, svc, build_user_ids=frozenset({43}), admin_ids=frozenset({42}))
    bot.tokens = Tokens(tmp_path / "tokens.json")
    return bot, svc, scanned


def test_replay_command_scans_the_captured_base(tmp_path, monkeypatch):
    from basebot import bot as botmod
    from basebot.bot import replay_scan

    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    game = FakeGame()
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert asyncio.run(replay_scan(bot, who, 2, "attack"))
    assert game.opened == ("attack", 2) and game.state == "village"
    assert scanned == [("upload0.png", "Replay 2 (attack log)", (1200, 1600, 3))]
    assert "Replay 2 from the attack log" in who.sent[0]
    assert not svc.busy  # the account is free again


def test_replay_command_failures(tmp_path):
    from basebot.bot import replay_scan

    game = FakeGame({"attack": 0, "defense": 0})
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert not asyncio.run(replay_scan(bot, who, 1, "attack"))
    assert "Couldn't open the replay" in who.sent[-1] and not scanned and not svc.busy

    stranger = _interaction(7)  # no whitelist, no tokens
    assert not asyncio.run(replay_scan(bot, stranger, link=LINK))
    assert stranger.sent == ["You aren't on the whitelist for /replay, and have no tokens."]
    member = _interaction(43)  # may build, not an admin: links only, not the bot's own battle log
    assert not asyncio.run(replay_scan(bot, member, 1, "attack"))
    assert member.sent[-1].startswith("Paste a replay `link`")
    assert not hasattr(game, "intents")



def test_a_replay_waits_for_a_busy_account_ahead_of_the_builds(tmp_path, monkeypatch):
    """Every account busy: the replay joins the queue ahead of the builds waiting, is opened as
    soon as the account frees up, and its Build it joins the back of the queue like any build."""
    from basebot import bot as botmod
    from basebot.bot import free_account, replay_scan

    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    game = FakeGame()
    game.state = "paused"  # left on an old replay: it goes home first
    bot, svc, scanned = _bot(tmp_path, game)
    assert svc.reserve()  # a build is running
    who = _interaction(42)

    async def go():
        builder = bot.queue.add(43, "Someone's base", 300, [svc])  # and one is waiting
        task = asyncio.create_task(replay_scan(bot, who, link=LINK))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if len(bot.queue) == 2:
                break
        assert list(bot.queue)[0].kind == "replay"  # ahead of the build that was already waiting
        assert "your replay is **#1** in the queue" in who.sent[-1]
        free_account(bot, svc)  # the build finishes
        assert await task
        assert scanned and game.state == "village" and len(game.intents) == 1
        assert await asyncio.wait_for(builder.future, 1) is svc  # then the waiting build gets the account
        # Build it on the replay's scan while someone waits: the back of the queue, like any build
        bot.queue.add(44, "Another", 100, [svc])
        assert bot.queue.add(42, "From the replay", 300, [svc]) is list(bot.queue)[-1]

    asyncio.run(go())


def test_members_with_tokens_use_it_with_a_link(tmp_path):
    from basebot.bot import help_embed, replay_scan

    game = FakeGame()
    bot, svc, _ = _bot(tmp_path, game)
    bot.tokens.give(9, 1)  # a member who pays
    who = _interaction(9)
    assert not asyncio.run(replay_scan(bot, who))  # the bot's own battle log: admins only
    assert who.sent[-1].startswith("Paste a replay `link`")
    assert bot.tokens.balance(9) == 1 and game.state == "village" and not svc.busy  # nothing spent
    text_for = lambda uid: " ".join(f.name + f.value for f in help_embed(bot, SimpleNamespace(id=uid)).fields)  # noqa: E731
    assert all("/replay link" in text_for(uid) for uid in (9, 42, 43))  # everyone's /help has it
    assert "Bot admins" in text_for(42) and "/tokens give" in text_for(42)
    assert not any("Bot admins" in text_for(uid) or "/tokens give" in text_for(uid) for uid in (9, 43))


# ---- replay links -----------------------------------------------------------

LINK = "https://link.clashofclans.com/en?action=OpenReplay&id=2-13805682661&version=19.32.22"


def test_only_replay_links_get_through():
    assert replay.replay_link(LINK) == LINK
    assert replay.replay_link(f"have a look <{LINK}>") == LINK  # in a sentence, Discord's <...>
    assert replay.replay_link("https://link.clashofclans.com/de?action=OpenReplay&id=2-5") == \
        "https://link.clashofclans.com/de?action=OpenReplay&id=2-5"
    for bad in ("https://link.clashofclans.com/en?action=OpenLayout&id=TH17%3AHV%3AAAA",  # a layout link
                "https://evil.example/en?action=OpenReplay&id=2-5",
                "https://link.clashofclans.com/en?action=OpenReplay&id=2-5';reboot;'",
                "https://link.clashofclans.com/en?action=OpenReplay&id=$(reboot)",
                "https://link.clashofclans.com/en?action=OpenReplay", "no link here", ""):
        assert replay.replay_link(bad) is None, bad


def test_opens_a_replay_link_in_the_game():
    game = FakeGame()
    frame = replay.capture_replay_link(game, f"look: {LINK}", log=lambda m: None)
    assert game.intents == [f"am start -a android.intent.action.VIEW -d '{LINK}' com.supercell.clashofclans"]
    assert replay._find(frame, "replay_play_button.png") is not None  # taken paused
    assert game.state == "village"


def test_an_expired_link_says_so_and_goes_home(monkeypatch):
    clock = iter(range(0, 10_000, 5))
    monkeypatch.setattr(time, "time", lambda: next(clock))
    game = FakeGame()
    with pytest.raises(replay.ReplayError, match="didn't open that replay"):
        replay.capture_replay_link(game, LINK.replace("13805682661", "1"), log=lambda m: None)
    assert game.state == "village"  # backed out of the game's popup


def test_goes_back_to_the_village_first():
    """Left on another screen (the Battle menu, a replay from before): home first, then the replay."""
    for left_on in ("multiplayer", "paused"):
        game = FakeGame()
        game.state = left_on
        frame = replay.capture_replay_link(game, LINK, log=lambda m: None)
        assert len(game.intents) == 1 and game.state == "village", left_on
        assert replay._find(frame, "replay_play_button.png") is not None
    game = FakeGame()
    game.state = "paused"  # and from the battle log route too
    replay.capture_replay(game, 1, "attack", log=lambda m: None)
    assert game.opened == ("attack", 1) and game.state == "village"


def test_replay_command_with_a_link(tmp_path, monkeypatch):
    from basebot import bot as botmod
    from basebot.bot import replay_scan

    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    game = FakeGame()
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert asyncio.run(replay_scan(bot, who, link=LINK))
    assert len(game.intents) == 1 and game.state == "village"
    assert scanned == [("upload0.png", "Linked replay", (1200, 1600, 3))]
    assert who.sent[0].startswith("The linked replay")


def test_replay_command_turns_away_other_links_before_anything_else(tmp_path):
    from basebot.bot import replay_scan

    game = FakeGame()
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert not asyncio.run(replay_scan(bot, who, link="https://example.com/x"))
    assert "isn't a replay link" in who.sent[-1]
    assert not hasattr(game, "intents") and not svc.busy


def test_scan_takes_a_screenshot_or_a_replay_link(monkeypatch):
    from basebot import bot as botmod

    calls = []

    async def fake_replay(bot, interaction, **kw):
        calls.append(kw)
        return True

    monkeypatch.setattr(botmod, "replay_scan", fake_replay)
    link = "https://link.clashofclans.com/en?action=OpenReplay&id=abc"

    i = _interaction(1)
    asyncio.run(botmod.scan_command(SimpleNamespace(), i, None, link, "T"))
    assert calls == [{"title": "T", "link": link}]

    i = _interaction(1)  # nothing given: told both ways
    asyncio.run(botmod.scan_command(SimpleNamespace(), i, None, "", ""))
    said = str(i.sent)
    assert "screenshot" in said and "replay link" in said

    i = _interaction(1)  # both given: pick one
    asyncio.run(botmod.scan_command(SimpleNamespace(), i, SimpleNamespace(filename="a.png"), link, ""))
    assert "one or the other" in str(i.sent)
    assert len(calls) == 1
