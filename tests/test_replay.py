"""Opening a replay link in the game (basebot/replay.py) and replay scans, on a fake game made of
the saved UI crops."""

import asyncio
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from basebot import replay
from basebot.device import DeviceError
from basebot.share import UI_DIR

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
    """village -> (a replay link) replay -> (pause) paused -> (Return Home) village."""

    TAPS = {  # screen -> [(template, centre, next screen)]
        "village": [("home_build_button.png", (1480, 1090), "village")],
        "replay": [("return_home_button.png", (117, 1089), "village"),
                   ("replay_pause_button.png", (1405, 1115), "paused")],
        "paused": [("return_home_button.png", (117, 1089), "village"),
                   ("replay_play_button.png", (1405, 1115), "paused")],
    }

    def __init__(self):
        self.state, self.taps = "village", []

    def _parts(self):
        if self.state == "popup":  # the game's message for a link it can't open: nothing we know
            return []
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
        if name == "BACK" and self.state == "popup":
            self.state = "village"

    def tap(self, x, y):
        self.taps.append((self.state, round(x), round(y)))
        for name, (cx, cy), nxt in self.TAPS[self.state]:
            if abs(x - cx) < 60 and abs(y - cy) < 60:
                self.state = nxt
                return
        raise AssertionError(f"tapped nothing on {self.state} at {x:.0f},{y:.0f}")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


class Clock:
    """Time that passes only while something waits."""

    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr(time, "time", lambda: self.now)
        monkeypatch.setattr(time, "sleep", self.sleep)

    def sleep(self, s):
        assert s >= 0
        self.now += s


def test_wont_leave_a_screen_it_doesnt_know():
    game = FakeGame()
    game.state = "paused"
    game.TAPS = dict(FakeGame.TAPS, paused=[])  # nothing recognisable on screen
    with pytest.raises(replay.ReplayError, match="Couldn't get the game back to the village"):
        replay.capture_replay_link(game, LINK, log=lambda m: None)
    assert not hasattr(game, "intents")


# ---- replay scans (/scan replay_link) --------------------------------------------------------------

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


def test_replay_scan_failures(tmp_path):
    from basebot.bot import replay_scan

    game = FakeGame()
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert not asyncio.run(replay_scan(bot, who, LINK.replace("13805682661", "1")))  # expired
    assert "Couldn't open the replay" in who.sent[-1] and not scanned and not svc.busy

    stranger = _interaction(7)  # no whitelist, no tokens
    assert not asyncio.run(replay_scan(bot, stranger, LINK))
    assert stranger.sent == ["You can't scan bases yet: ask an admin for tokens."]
    assert len(game.intents) == 1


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
        task = asyncio.create_task(replay_scan(bot, who, LINK))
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


def test_members_with_tokens_use_it_with_a_link(tmp_path, monkeypatch):
    from basebot import bot as botmod
    from basebot.bot import help_embed, replay_scan

    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")

    game = FakeGame()
    bot, svc, _ = _bot(tmp_path, game)
    bot.tokens.give(9, 1)  # a member who pays
    who = _interaction(9)
    assert asyncio.run(replay_scan(bot, who, LINK))
    assert bot.tokens.balance(9) == 0 and game.state == "village" and not svc.busy  # a scan's token
    text_for = lambda uid: " ".join(f.name + f.value for f in help_embed(bot, SimpleNamespace(id=uid)).fields)  # noqa: E731
    assert all("/replay" not in text_for(uid) for uid in (9, 42, 43))  # /scan takes the link now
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


def test_plays_6s_for_decorations_to_clear_then_pauses(monkeypatch):
    """Decorations confuse the scan and clear only while the replay plays: it plays 6s, then is
    paused for the screenshot."""
    clock, game, events = Clock(monkeypatch), FakeGame(), []
    shell, tap = game.shell, game.tap

    def opened(*args):
        if args[0].startswith("am start"):
            events.append(("open", clock.now))
        return shell(*args)

    def tapped(x, y):
        events.append((game.state, clock.now))
        tap(x, y)

    game.shell, game.tap = opened, tapped
    frame = replay.capture_replay_link(game, LINK, log=lambda m: None)
    assert replay.DECORATION_WAIT == 6
    assert [what for what, _ in events] == ["open", "replay", "paused"]  # playing, then the pause, then Return Home
    assert events[1][1] - events[0][1] == pytest.approx(6)
    assert replay._find(frame, "replay_play_button.png") is not None  # taken paused


def test_screenshots_on_the_way_never_make_the_wait_longer(monkeypatch):
    clock, game = Clock(monkeypatch), FakeGame()
    game.state, shot, start = "replay", game.screenshot, clock.now
    assert len(replay._watch(game, 6)) == 24 and clock.now == start + 6

    def slow():
        clock.now += 0.9
        return shot()

    game.screenshot, start = slow, clock.now
    assert len(replay._watch(game, 6)) == 6 and clock.now == pytest.approx(start + 6)

    def broken():
        raise DeviceError("no screenshot")

    game.screenshot, start = broken, clock.now
    assert replay._watch(game, 6) == [] and clock.now == start + 6


# ---- the replay's own text over the base --------------------------------------

class TextOverBase(FakeGame):
    """A replay whose text and troop cards stay put on the screen while the base under them moves
    with a drag, as far as ``reach`` lets it: pixels to the left, to the right and up. By default as
    far as the game let it go live on 2026-12-25 (to the right: taken to be the same as left)."""

    def __init__(self, reach=(145, 145, 63)):
        super().__init__()
        rng = np.random.default_rng(5)
        self.world = cv2.resize(rng.integers(0, 255, (100, 140, 3), np.uint8), (2800, 2000), interpolation=cv2.INTER_CUBIC)
        self.world[..., 0] //= 3  # little blue, so nothing on it is purple like a hero's level bar
        self.moved, self.reach, self.drags = (0, 0), reach, []

    def base(self):
        """The base as it is on screen, with nothing over it."""
        x, y = 600 - self.moved[0], 300 - self.moved[1]
        return self.world[y:y + 1200, x:x + 1600].copy()

    def scene(self):
        """The base with whatever stands on it."""
        return self.base()

    def screenshot(self):
        if self.state not in ("replay", "paused"):
            return super().screenshot()
        img = self.scene()
        cv2.putText(img, "Legend I", (735, 915), 0, 1, (0, 160, 255), 6)
        cv2.putText(img, "Replay ends in:", (720, 946), 0, 0.7, (200, 190, 255), 4)
        cv2.putText(img, "2m 19s", (712, 995), 0, 1.5, (255, 255, 255), 10)
        img[1025:1200, 220:1330] = 90  # troop cards
        for name, x, y in self._parts():
            t = cv2.imread(str(UI_DIR / name))
            img[y:y + t.shape[0], x:x + t.shape[1]] = t
        return img

    def drag_path(self, points, step=0.15):
        self.drags.append((self.state, points))
        dx, dy = points[-1] - points[0]
        left, right, up = self.reach
        self.moved = (int(np.clip(self.moved[0] + dx, -left, right)), int(np.clip(self.moved[1] + dy, -up, 0)))


def _captured(game, about="uncovered"):
    """(the first screenshot of the paused replay, the base on it with nothing over it, what the
    capture gave, what it logged ``about`` the text or the heroes)"""
    clean, paused, shot, said = game.base(), [], game.screenshot, []

    def screenshot():
        frame = shot()
        if game.state == "paused" and not game.drags:
            paused.append(frame)
        return frame

    game.screenshot = screenshot
    frame = replay.capture_replay_link(game, LINK, log=said.append)
    assert game.state == "village"  # home again, whatever happened
    return paused[-1], clean, frame, next((s for s in said if about in s), "")


def test_the_base_under_the_replays_text_is_filled_in():
    """The game stops the view before one drag has cleared the text: a drag each way does it."""
    game = TextOverBase()
    first, clean, frame, said = _captured(game)
    text = replay._text(frame)
    assert (first[text] != clean[text]).any()  # it was covered
    assert (frame[text] == clean[text]).all()
    assert (frame[~text] == first[~text]).all()  # and nothing else was touched
    assert said == ("uncovered 100% of the base under the replay's text (the view moved: (-145, -63), then (145, -63))")


def test_one_drag_is_enough_if_the_view_goes_far_enough():
    game = TextOverBase(reach=(500, 500, 0))  # sideways only
    _, clean, frame, _ = _captured(game)
    text = replay._text(frame)
    text[round(replay.TROOPS_TOP * 1200):] = False  # what's level with "Troops Available" stays covered
    assert (frame[text] == clean[text]).all()

    game = TextOverBase(reach=(500, 500, 300))
    _, clean, frame, _ = _captured(game)
    text = replay._text(frame)
    assert (frame[text] == clean[text]).all() and len(game.drags) == 1


def test_what_no_screenshot_shows_stays_as_it_was():
    game = TextOverBase(reach=(145, 0, 63))  # as if the view couldn't go the other way
    first, clean, frame, said = _captured(game)
    text = replay._text(frame)
    shown = (frame == clean).all(axis=2)
    assert (shown | (frame == first).all(axis=2))[text].all()  # the base, or the text: nothing made up
    assert 0.6 < shown[text].mean() < 1 and "uncovered 100%" not in said


def test_the_drags_start_on_the_scenery_and_nothing_new_is_pressed():
    game = TextOverBase()
    _captured(game)
    assert [(state, x > 1300) for state, x, _ in game.taps] == [("replay", True), ("paused", False)]  # pause, Return Home
    assert [state for state, _ in game.drags] == ["paused", "paused"]
    (right, _), (left, _) = (points[0::4] for _, points in game.drags)
    assert 1300 < right[0] < 1550 and 400 < right[1] < 940  # above the Replay label and the buttons
    assert 230 < left[0] < 450 and 700 < left[1] < 960  # clear of the chat button, Return Home and the troops
    assert all(np.hypot(*(points[-1] - points[0])) > 200 for _, points in game.drags)  # a drag, not a press


def test_a_drag_the_game_ignores_leaves_the_one_screenshot():
    first, _, frame, said = _captured(TextOverBase(reach=(0, 0, 0)))
    assert (frame == first).all() and said.startswith("uncovered 0%")


class Breaks(TextOverBase):
    """Something goes wrong at drag number ``at``."""

    def __init__(self, how, at):
        super().__init__()
        self.how, self.at = how, at

    def drag_path(self, points, step=0.15):
        super().drag_path(points, step)
        if len(self.drags) != self.at:
            return
        if self.how == "error":
            raise DeviceError("a drag stopped half way")
        if self.how == "popup":  # something the bot doesn't know comes up instead
            self.state = "popup"
        if self.how == "elsewhere":  # the view jumped or zoomed: nothing to line up
            self.world = self.world[::-1, ::-1].copy()


@pytest.mark.parametrize("how, why", [("error", "a drag stopped half way"), ("popup", "the paused replay went away"),
                                      ("elsewhere", "can't be lined up")])
def test_a_drag_going_wrong_leaves_what_there_was(how, why):
    first, _, frame, said = _captured(Breaks(how, at=1))
    assert (frame == first).all() or how == "elsewhere"  # there the second drag may still do some good
    assert why in said
    first, clean, frame, said = _captured(Breaks(how, at=2))  # what the first drag showed is kept
    text = replay._text(frame)
    assert (frame[~text] == first[~text]).all() and why in said
    assert 0.6 < (frame == clean).all(axis=2)[text].mean() < 1


def test_a_screenshot_of_another_size_is_not_used():
    frame = TextOverBase().base()
    assert replay._view_moved(frame, frame) == (0, 0) and replay._view_moved(frame, frame[:1100]) is None


# ---- the base's own heroes in front of its buildings ---------------------------

class HeroOverBase(TextOverBase):
    """A hero stands at 700, 480 until ``leaves`` (seconds into the replay), then walks as far as
    ``walk`` in a second. There are decorations until ``cleared``, one beside where it mostly ends up;
    with ``things`` 1 there's only one, far from the hero."""

    BAR = (152, 48, 128)  # a level bar's colour in the game
    DECORATIONS = ((830, 540), (400, 575), (1200, 575))

    def __init__(self, monkeypatch, leaves=3.0, cleared=0.0, walk=(80, 0), things=3):
        super().__init__()
        self.clock, self.leaves, self.cleared, self.walk = Clock(monkeypatch), leaves, cleared, walk
        self.decorations = self.DECORATIONS[-things:]
        self.things = np.random.default_rng(6).integers(0, 255, (62, 50, 3), np.uint8)

    def shell(self, *args):
        if args[0].startswith("am start"):
            self.opened = self.clock.now
        return super().shell(*args)

    def scene(self):
        if self.state == "replay":  # once it's paused, nothing moves
            self.at = self.clock.now - self.opened
        img, (dx, dy) = self.base(), self.moved
        for x, y in self.decorations if self.at < self.cleared else ():
            img[y - 25:y + 25, x - 25:x + 25] = self.things[:50]
        gone = np.clip(self.at - self.leaves, 0, 1)
        x, y = 700 + dx + int(self.walk[0] * gone), 480 + dy + int(self.walk[1] * gone)
        img[y + 8:y + 70, x - 20:x + 20] = self.things[:, :40]
        img[y - 2:y + 3, x - 18:x + 19] = self.BAR
        return img


@pytest.mark.parametrize("leaves, cleared, things, used", [(1.5, 0, 3, 24), (4.5, 4, 3, 8), (1.5, 5, 1, 24)])
def test_the_base_behind_a_hero_is_filled_in(monkeypatch, leaves, cleared, things, used):
    """From the screenshots in which it was farthest off, though it's in the way on most of them (the
    first case); those with decorations on them, most of them again in the second, don't count. One
    thing going on its own (the third) is a decoration that moves, not decorations clearing."""
    game = HeroOverBase(monkeypatch, leaves, cleared, things=things)
    first, clean, frame, said = _captured(game, "heroes")
    assert any(abs(x0 - 762) <= 1 and (y0, y1) == (478, 483) for x0, y0, _, y1 in replay._level_bars(first))
    near, text = replay._near(replay._level_bars(first)), replay._text(first)
    assert (first[near] != clean[near]).any()
    assert (frame[near] == clean[near]).all()
    assert (frame[~near & ~text] == first[~near & ~text]).all()  # and nothing else was touched
    assert said.startswith("filled in the base behind its own heroes") and f"from {used} of 24" in said
    assert [state for state, _, _ in game.taps] == ["replay", "paused"]  # pause, Return Home: nothing new


def test_where_a_heros_level_bar_was_shows_the_base_again(monkeypatch):
    """The hero ends up closer to that spot than it was while its bar lay over it."""
    first, clean, frame, _ = _captured(HeroOverBase(monkeypatch, walk=(46, -48)), "heroes")
    bar = np.s_[478:483, 682:719]
    assert (frame[bar] == clean[bar]).all()


@pytest.mark.parametrize("leaves, cleared, why", [(99, 0, "from 24 of 24"), (3, 5, "only 4 of 24")])
def test_a_hero_stays_on_if_it_never_moves_or_too_few_screenshots_are_left(monkeypatch, leaves, cleared, why):
    first, _, frame, said = _captured(HeroOverBase(monkeypatch, leaves, cleared), "heroes")
    text = replay._text(frame)
    assert (frame[~text] == first[~text]).all() and why in said


def test_whatever_goes_wrong_with_the_heroes_leaves_the_screenshot(monkeypatch):
    game = HeroOverBase(monkeypatch)
    game.state, game.at = "paused", 6.0
    frame, said = game.screenshot(), []
    assert replay._behind_heroes(frame, [frame[:1100]] * 24, said.append) is frame  # not the same size
    assert said[0].startswith("left the base's own heroes on: ")
    assert replay._behind_heroes(frame[:1100], [frame[:1100]] * 24, said.append).shape == (1100, 1600, 3)


def test_an_expired_link_says_so_and_goes_home(monkeypatch):
    clock = iter(range(0, 10_000, 5))
    monkeypatch.setattr(time, "time", lambda: next(clock))
    game = FakeGame()
    with pytest.raises(replay.ReplayError, match="didn't open that replay"):
        replay.capture_replay_link(game, LINK.replace("13805682661", "1"), log=lambda m: None)
    assert game.state == "village"  # backed out of the game's popup


def test_goes_back_to_the_village_first():
    """Left on a replay from before: home first, then the replay."""
    game = FakeGame()
    game.state = "paused"
    frame = replay.capture_replay_link(game, LINK, log=lambda m: None)
    assert len(game.intents) == 1 and game.state == "village"
    assert replay._find(frame, "replay_play_button.png") is not None


def test_replay_command_with_a_link(tmp_path, monkeypatch):
    from basebot import bot as botmod
    from basebot.bot import replay_scan

    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    game = FakeGame()
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert asyncio.run(replay_scan(bot, who, LINK))
    assert len(game.intents) == 1 and game.state == "village"
    assert scanned == [("upload0.png", "Linked replay", (1200, 1600, 3))]
    assert who.sent[0].startswith("The linked replay")


def test_replay_command_turns_away_other_links_before_anything_else(tmp_path):
    from basebot.bot import replay_scan

    game = FakeGame()
    bot, svc, scanned = _bot(tmp_path, game)
    who = _interaction(42)
    assert not asyncio.run(replay_scan(bot, who, "https://example.com/x"))
    assert "isn't a replay link" in who.sent[-1]
    assert not hasattr(game, "intents") and not svc.busy


def test_scan_takes_a_screenshot_or_a_replay_link(monkeypatch):
    from basebot import bot as botmod

    calls = []

    async def fake_replay(bot, interaction, link, title=""):
        calls.append({"title": title, "link": link})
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
