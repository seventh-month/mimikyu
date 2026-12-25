"""The layout check, share codes and editor, auto-labelling, edge checks, per-size drops,
training copies, friendly errors, /stats, the watchdog and the "already built" refund."""

import asyncio
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from basebot import checks, layoutcode, looks
from basebot.layout import Building, Layout

from test_tokens import ALICE, BOB, Attachment, Scanner, interaction, make_bot, user


# ---- layout check ---------------------------------------------------------

def test_problems_find_overlaps_edges_and_unknown_types():
    good = Layout(buildings=[Building("cannon", 0, 0), Building("wall", 3, 0), Building("town_hall", 20, 20)])
    assert checks.problems(good) == []
    bad = Layout(buildings=[Building("cannon", 0, 0), Building("wall", 1, 1), Building("town_hall", 42, 5),
                            Building("nope", 5, 5)])
    found = checks.problems(bad)
    assert any("overlap" in p.lower() for p in found)
    assert any("sticks out" in p for p in found)
    assert any("nope" in p for p in found)


def test_warnings_for_counts():
    walls = Layout(buildings=[Building("wall", i % 44, i // 44) for i in range(400)])
    found = checks.warnings(walls)
    assert any("Town Hall" in w for w in found) and any("wall" in w.lower() for w in found)


def test_a_build_with_problems_is_stopped_before_a_token_is_taken(tmp_path):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    i = interaction(user(ALICE))
    bad = Layout(buildings=[Building("cannon", 0, 0), Building("cannon", 1, 1)])
    assert not asyncio.run(botmod.start_build(bot, i, bad, "t"))
    assert "can't be built" in i.response.sent[-1] and bot.tokens.balance(ALICE) == 1


# ---- share codes and the editor -------------------------------------------

def test_layout_codes_round_trip():
    lay = Layout(title="My base\nline", buildings=[Building("wall", 0, 43), Building("cannon", 10, 12),
                                                    Building("wall", 1, 43)])
    code = layoutcode.encode(lay)
    assert code.startswith("BB1.")
    back = layoutcode.decode("https://x.example/editor.html#" + code)
    assert back.title == "My base line"
    assert sorted((b.type, b.x, b.y) for b in back.buildings) == sorted((b.type, b.x, b.y) for b in lay.buildings)
    with pytest.raises(layoutcode.BadCode):
        layoutcode.decode("hello")
    with pytest.raises(layoutcode.BadCode):
        layoutcode.decode(code[:-6])


def test_code_matches_the_editor_format():
    # made by the editor page (CompressionStream deflate-raw) for "T\nwall:AAAB\ncannon:KK"
    lay = layoutcode.decode("BB1.C-EqT8zJsXJ0dHTiSk7My8vPs_L2BgA")
    assert lay.title == "T" and [(b.type, b.x, b.y) for b in lay.buildings] == [
        ("wall", 0, 0), ("wall", 0, 1), ("cannon", 10, 10)]


def test_editor_page_is_built_from_the_template(tmp_path):
    from basebot.editor import build_editor

    tpl = tmp_path / "t.html"
    tpl.write_text("<script>const CATALOGUE = __CATALOGUE_JSON__;</script>", encoding="utf-8")
    out = build_editor(tpl, tmp_path / "e.html")
    text = out.read_text(encoding="utf-8")
    assert "__CATALOGUE_JSON__" not in text and '"cannon"' in text


def test_editor_embeds_building_pictures(tmp_path):
    from basebot.editor import build_editor, pictures

    sprites = tmp_path / "sprites"
    (sprites / "walls").mkdir(parents=True)
    small = np.zeros((20, 30, 4), np.uint8)
    small[2:18, 3:27] = (0, 0, 255, 255)
    big = np.zeros((200, 150, 4), np.uint8)
    big[10:190, 10:140] = (0, 255, 0, 255)
    cv2.imwrite(str(sprites / "001.png"), small)
    cv2.imwrite(str(sprites / "002.png"), big)
    cv2.imwrite(str(sprites / "walls" / "a_001.png"), np.full((30, 34, 4), 255, np.uint8))
    (sprites / "sprites.json").write_text(json.dumps({"sprites": {"1": {"file": "001.png"}, "2": {"file": "002.png"}}}))
    (sprites / "names.txt").write_text("1 cannon\n2 cannon (big)\n3 skip\n")
    pics = pictures(sprites, px=96)
    assert set(pics) == {"cannon", "wall"} and pics["cannon"].startswith("data:image/webp;base64,")
    import base64

    img = cv2.imdecode(np.frombuffer(base64.b64decode(pics["cannon"].split(",")[1]), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape[:2] == (96, 69)  # the bigger cut-out, trimmed to what's opaque, then scaled
    tpl = tmp_path / "t.html"
    tpl.write_text("<script>const CATALOGUE = __CATALOGUE_JSON__;</script>", encoding="utf-8")
    data = json.loads(build_editor(tpl, tmp_path / "e.html", sprites).read_text(encoding="utf-8")
                      .split("const CATALOGUE = ")[1].split(";</script>")[0])
    by_key = {d["key"]: d for d in data}
    assert "img" in by_key["cannon"] and "img" not in by_key["mortar"]
    assert pictures(tmp_path / "nowhere") == {}


def test_edit_reply_links_or_sends_a_file():
    from basebot.bot import editor_reply

    small = Layout(buildings=[Building("cannon", 1, 1)])
    r = editor_reply("https://e.example/editor.html", small)
    assert "https://e.example/editor.html#BB1." in r["content"] and "file" not in r
    rng = np.random.default_rng(1)
    big = Layout(buildings=[Building("wall", int(x), int(y)) for x, y in rng.integers(0, 44, (900, 2))])
    r = editor_reply("https://e.example/editor.html", big)
    assert "file" in r and len(r["content"]) < 2000


def test_build_command_takes_a_code(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    got = []

    async def fake_start(bot_, i, layout, title, **kw):
        got.append((len(layout.buildings), title))
        return True

    monkeypatch.setattr(botmod, "start_build", fake_start)
    build = bot.tree.get_command("build")
    code = layoutcode.encode(Layout(title="Edited", buildings=[Building("cannon", 5, 5)]))
    asyncio.run(build.callback(interaction(user(ALICE)), code=code))
    assert got == [(1, "Edited")]
    i = interaction(user(ALICE))
    asyncio.run(build.callback(i, code="nonsense"))
    assert "BB1." in i.response.sent[-1]
    i = interaction(user(ALICE))
    asyncio.run(build.callback(i))
    assert "code" in i.response.sent[-1]


# ---- scan card -------------------------------------------------------------

def test_scan_card_flags_problems_unsure_pieces_and_traps():
    lay = Layout(buildings=[Building("town_hall", 20, 20), Building("cannon", 0, 0, confidence=0.3),
                            Building("cannon", 1, 1)])
    e = looks.scan_embed(lay, "t", editor=True)
    names = " ".join(f.name for f in e.fields)
    assert "Fix before building" in names and "Unsure (1)" in names
    assert "Traps and Hidden Teslas" in e.footer.text and "Edit" in e.footer.text
    clean = looks.scan_embed(Layout(buildings=[Building("town_hall", 20, 20)]), "t")
    assert "Fix before" not in " ".join(f.name for f in clean.fields)


def test_unsure_pieces_get_a_dashed_outline():
    from basebot.render import render_png_bytes

    sure = Layout(buildings=[Building("cannon", 20, 20, confidence=0.9)])
    unsure = Layout(buildings=[Building("cannon", 20, 20, confidence=0.2)])
    assert render_png_bytes(sure) != render_png_bytes(unsure)


def keep_replies(i):
    """What went out with each reply (its card and buttons), as well as its text."""
    sent, send = [], i.followup.send

    async def keep(*a, **kw):
        sent.append(kw)
        return await send(*a, **kw)
    i.followup = SimpleNamespace(send=keep)
    return sent


def link_shown(sent):
    cards = [e for kw in sent for e in (kw.get("embed"), *kw.get("embeds", [])) if e is not None]
    buttons = [getattr(c, "url", None) for kw in sent if hasattr(kw.get("view"), "children") for c in kw["view"].children]
    assert cards and buttons
    return any("link.example" in str(e.to_dict()) for e in cards), "https://link.example/x" in buttons


def test_a_scan_of_a_base_built_before_takes_a_token_too(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path, Scanner())
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    saved = SimpleNamespace(link="https://link.example/x", saved_at=0, score=0.97)
    monkeypatch.setattr(bot.library, "find", lambda layout: saved)
    bot.tokens.give(ALICE, 1)
    i = interaction(user(ALICE))
    sent = keep_replies(i)
    paid = asyncio.run(botmod.pay_for_scan(bot, i))
    asyncio.run(botmod.send_scan(bot, i, Attachment(), "t", None, *paid))
    assert bot.tokens.balance(ALICE) == 0 and paid[0].user == ALICE and not paid[0].built  # Build again is covered
    assert "Used 1 token: **0** left. It paid for the saved link" in i.response.sent[-1]
    assert link_shown(sent) == (True, True)


def test_a_free_scan_doesnt_give_away_a_saved_link(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path, Scanner())
    bot.free_scans = 2
    monkeypatch.setattr(botmod, "render_png_bytes", lambda layout: b"png")
    monkeypatch.setattr(bot.library, "find",
                        lambda layout: SimpleNamespace(link="https://link.example/x", saved_at=0, score=0.97))
    i = interaction(user(BOB))  # no tokens
    sent = keep_replies(i)
    asyncio.run(botmod.scan_command(bot, i, Attachment()))
    assert link_shown(sent) == (False, False)
    assert "its link is ready" in i.response.sent[-1] and bot.members.free_used(BOB) == 1


# ---- builder ---------------------------------------------------------------

def test_edge_pieces():
    from basebot.autobuild import on_edge

    assert on_edge(Building("wall", 0, 43)) and on_edge(Building("wall", 43, 10))
    assert on_edge(Building("cannon", 41, 5)) and not on_edge(Building("cannon", 40, 5))
    assert not on_edge(Building("wall", 5, 5))


def test_drop_offsets_are_learnt_per_size():
    from basebot.autobuild import AutoBuilder

    b = AutoBuilder.__new__(AutoBuilder)
    b.prior = {0: np.array([0.0, 0.0]), 1: np.array([1.0, 1.0])}
    b.seen, b.seen_size = {0: [], 1: []}, {}
    for _ in range(3):
        b.learn_drop(4, np.array([0.0, 0.0]))
    assert np.allclose(b.drop(2), [0.0, 0.0])  # the parity's average, until size 2 has its own
    for _ in range(3):
        b.learn_drop(2, np.array([0.6, -0.6]))
    assert np.allclose(b.drop(2), [0.6, -0.6]) and np.allclose(b.drop(4), [0.0, 0.0])


def test_walls_dont_teach_the_3x3s_their_offset():
    from basebot.autobuild import DROP_OFFSET, AutoBuilder

    b = AutoBuilder.__new__(AutoBuilder)
    b.prior = {k: np.array(v) for k, v in DROP_OFFSET.items()}
    b.seen, b.seen_size = {0: [], 1: []}, {}
    for _ in range(20):  # walls go first, all on target
        b.learn_drop(1, b.drop(1))
    assert np.allclose(b.drop(3), DROP_OFFSET[3]) and np.allclose(b.drop(1), DROP_OFFSET[1])
    for _ in range(20):  # a device that lifts pieces half a tile further: that still carries over
        b.learn_drop(1, np.array(DROP_OFFSET[1]) - 0.5)
    assert np.allclose(b.drop(3), np.array(DROP_OFFSET[3]) - 0.5)
    assert np.allclose(b.drop(2), DROP_OFFSET[0]) and np.allclose(b.drop(4), DROP_OFFSET[0])


def test_auto_label_only_when_its_clear(tmp_path):
    from basebot.autobuild import auto_label
    from basebot.tray import IconLibrary

    lib = IconLibrary(tmp_path)
    pic = np.full((40, 40, 3), 120, np.uint8)
    assert auto_label(lib, [pic, pic], {"cannon"}, log=lambda m: None) is None
    assert auto_label(lib, [pic], {"cannon", "mortar"}, log=lambda m: None) is None
    assert auto_label(lib, [pic], {"giant_bomb"}, log=lambda m: None) is None  # traps can't be told apart
    assert auto_label(lib, [pic], {"cannon"}, log=lambda m: None) == "cannon"
    assert (tmp_path / "cannon" / "auto_001.png").exists()
    assert auto_label(lib, [pic], {"cannon"}, log=lambda m: None) == "cannon"
    assert (tmp_path / "cannon" / "auto_002.png").exists()


def test_builds_are_kept_for_training(tmp_path):
    from basebot.remote_build import keep_for_training

    run = tmp_path / "runs" / "20261221-120000"
    run.mkdir(parents=True)
    assert keep_for_training(run, tmp_path / "train") is None  # no final.png: nothing to pair
    cv2.imwrite(str(run / "final.png"), np.zeros((4, 4, 3), np.uint8))
    (run / "layout.json").write_text("{}")
    dest = keep_for_training(run, tmp_path / "train", "main")
    assert dest.name == "main-20261221-120000"
    assert sorted(p.name for p in dest.iterdir()) == ["final.png", "layout.json"]


def test_progress_picture():
    from basebot.remote_build import Progress

    p = Progress()
    assert p.picture() is None
    p.snapshot = lambda: np.zeros((1200, 1600, 3), np.uint8)
    jpg = p.picture()
    assert jpg[:2] == b"\xff\xd8"
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 800


# ---- Discord ---------------------------------------------------------------

def test_members_get_friendly_errors():
    from basebot.bot import FRIENDLY, friendly_error

    raw = "Can't reach the emulator: adb device mumu:1 offline"
    assert friendly_error(raw, admin=True) == raw
    assert friendly_error(raw, admin=False) == FRIENDLY
    assert friendly_error("That layout has no buildings.", admin=False) == "That layout has no buildings."


def test_admin_commands_are_hidden_from_members(tmp_path):
    bot, _ = make_bot(tmp_path)
    for name in ("accounts", "servers", "stats", "bases", "addbase", "removebase", "announce",
                 "whitelist"):
        cmd = bot.tree.get_command(name)
        assert cmd is not None and cmd.default_permissions is not None and cmd.default_permissions.administrator, name
    for name in ("scan", "build", "help", "share", "status", "generate"):
        assert bot.tree.get_command(name).default_permissions is None, name


def test_stats_from_run_folders(tmp_path):
    from basebot import stats

    def run(name, steps, minutes):
        d = tmp_path / "builds" / "main" / name
        d.mkdir(parents=True)
        (d / "layout.json").write_text("{}")
        if steps is not None:
            (d / "report.json").write_text(json.dumps({"steps": steps}))
            good = sum(s["status"] == "placed" for s in steps)
            (d / "summary.txt").write_text(f"Built in {minutes} min: {good} of {len(steps)} on target.\n")

    ok = {"type": "wall", "status": "placed"}
    run("20261220-100000", [ok, ok, {"type": "cannon", "status": "not_found"}], 20)
    run("20261221-100000", [ok, ok], 10)
    run("20261221-110000", None, 0)  # cancelled
    (tmp_path / "builds" / "main" / "20261221-120000-leftovers").mkdir()
    st = stats.collect([tmp_path / "builds"])
    assert st.builds == 2 and st.perfect == 1 and st.cancelled == 1 and st.leftover_runs == 1
    assert st.average_minutes == 15 and st.on_target == 4 and st.pieces == 5
    assert st.failed == {"cannon": 1}
    text = dict(stats.lines(st))
    assert "Cannon: 1" in text["Most missed"] and "80.0%" in text["On target"]


def test_watchdog_heals_and_tells_admins_once(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    states = iter([("no_game", "the game isn't open"), ("offline", "off"), ("offline", "off"), ("online", "")])
    main.probe = lambda: next(states)
    healed = []
    main.heal = lambda state: healed.append(state) or state == "no_game"  # nothing to reload
    told = []

    async def tell(bot_, text):
        told.append(text)

    monkeypatch.setattr(botmod, "tell_admins", tell)
    last = {}
    asyncio.run(botmod.watch_once(bot, last))  # game closed: opened, but then it's offline
    assert healed[0] == "no_game" and len(told) == 1 and "offline" in told[0]
    asyncio.run(botmod.watch_once(bot, last))  # still offline: no second DM
    assert len(told) == 1
    asyncio.run(botmod.watch_once(bot, last))  # back
    assert "back online" in told[-1]



def test_limits_per_piece():
    """The most of each piece a maxed TH19 base has: the editor never lets anyone go past it."""
    from basebot.catalogue import WALL_MAX
    from basebot.checks import limit, over_limits
    from basebot.editor import build_editor

    assert limit("wall") == WALL_MAX and limit("air_defense") == 5 and limit("town_hall") == 1
    assert limit("cannon") == 0 and limit("bomb") is None  # gone at TH19; traps: no limit known
    base = Layout(buildings=[Building("town_hall", 20, 20), Building("town_hall", 1, 1), Building("cannon", 30, 30)]
                  + [Building("wall", i, 40) for i in range(3)])
    assert over_limits(base) == ["Cannon: not on a Town Hall 19 base", "2 × Town Hall: a base can have 1"]
    assert over_limits(Layout(buildings=[Building("town_hall", 20, 20)])) == []


def test_editor_page_has_limits_and_a_phone_layout(tmp_path):
    from basebot.editor import build_editor

    out = build_editor(out=tmp_path / "editor.html", sprite_dir=tmp_path / "none")
    page = out.read_text(encoding="utf-8")
    cat = json.loads(page.split("const CATALOGUE = ", 1)[1].split(";\n", 1)[0])
    caps = {c["key"]: c["max"] for c in cat}
    assert caps["air_defense"] == 5 and caps["wall"] == 350 and caps["cannon"] == 0 and caps["bomb"] is None
    for bit in ('id="mobileBar"', 'id="selBar"', "function addNearCentre", "function roomFor", "hitTestNear",
                "tapSelect", "too many (max "):
        assert bit in page, bit



def test_status_dms_go_to_one_user_only(monkeypatch):
    """Status DMs (an emulator offline / back) go to STATUS_DM_IDS only, never to the other admins."""
    import basebot.bot as botmod
    from basebot.config import STATUS_DM_DEFAULT, load_config

    assert STATUS_DM_DEFAULT == frozenset({1369326130623942706})
    monkeypatch.delenv("STATUS_DM_IDS", raising=False)
    monkeypatch.setenv("DISCORD_TOKEN", "x")
    assert load_config().status_dm_ids == STATUS_DM_DEFAULT
    dms = []

    class Person:
        def __init__(self, uid):
            self.uid = uid

        async def send(self, text):
            dms.append((self.uid, text))

    bot = SimpleNamespace(admin_ids=frozenset({42, 43}), status_dm_ids=STATUS_DM_DEFAULT,
                          get_user=lambda uid: Person(uid))
    asyncio.run(botmod.tell_admins(bot, "main is offline"))
    assert dms == [(1369326130623942706, "main is offline")]


def test_build_pace_can_go_back_to_the_old_pauses(monkeypatch):
    import importlib

    from basebot import pace

    for k in pace.SAFE:  # whatever this machine's own .env says
        monkeypatch.delenv(pace.MAIN_VAR + k.upper(), raising=False)
    monkeypatch.setenv("BUILD_PACE", "safe")
    monkeypatch.setenv("BUILD_PACE_PRESS", "0.3")
    p = pace.load()
    assert p["settle"] == 0.35 and p["drop_step"] == 0.12 and p["press"] == 0.3
    monkeypatch.delenv("BUILD_PACE")
    monkeypatch.delenv("BUILD_PACE_PRESS")
    fast = pace.load()
    assert set(fast) == set(pace.SAFE)
    assert all(fast[k] <= pace.SAFE[k] for k in fast)
    importlib.reload(pace)


def test_one_pause_trial_lines_changes_its_own_phase_only_and_is_logged(monkeypatch):
    from types import SimpleNamespace

    from basebot import pace
    from basebot.pace import FAST, PACE, SAFE, trial_lines, slow

    dev = SimpleNamespace(settle=FAST["settle"], press=FAST["press"], hold=FAST["hold"], gap=FAST["gap"])
    for k in FAST:  # whatever this machine's own .env says
        monkeypatch.delenv(pace.MAIN_VAR + k.upper(), raising=False)
        monkeypatch.delenv(pace.FILL_VAR + k.upper(), raising=False)
        monkeypatch.setitem(PACE, k, pace.usual()[k])
        monkeypatch.setitem(pace.FILL, k, SAFE[k])
    assert trial_lines() == []
    with slow(dev):
        assert trial_lines() == []

    monkeypatch.setenv("BUILD_PACE_PRESS", "0.1")
    monkeypatch.setitem(PACE, "press", pace.load()["press"])
    assert trial_lines() == ["--- pauses on trial (build): press 0.1 s (usually 0.15)"]
    with slow(dev):  # the main build's setting leaves the fill alone
        assert trial_lines() == [] and dev.press == SAFE["press"] and PACE["press"] == SAFE["press"]

    monkeypatch.setenv("BUILD_FILL_PACE_DROP_STEP", "0.08")
    monkeypatch.setitem(pace.FILL, "drop_step", pace.load_fill()["drop_step"])
    with slow(dev):
        assert trial_lines() == ["--- pauses on trial (fill): drop_step 0.08 s (usually 0.12)"]
        assert PACE["drop_step"] == 0.08 and dev.hold == SAFE["hold"]
    assert pace.load()["drop_step"] == FAST["drop_step"]  # and the other way round

    monkeypatch.setenv("BUILD_PACE_PRES", "0.1")  # a slip in the name or the number shows too
    monkeypatch.setenv("BUILD_PACE_HOLD", "0,08")
    assert [s.split(":")[0].strip() for s in trial_lines()[1:]] == ["BUILD_PACE_HOLD does nothing", "BUILD_PACE_PRES does nothing"]


def test_the_fill_uses_the_old_pauses_and_the_build_the_quick_ones():
    from types import SimpleNamespace

    from basebot.pace import FAST, PACE, SAFE, slow

    dev = SimpleNamespace(settle=FAST["settle"], press=FAST["press"], hold=FAST["hold"], gap=FAST["gap"])
    builder = SimpleNamespace(select_pause=FAST["select"])
    before = dict(PACE)
    with slow(dev, builder):
        assert PACE["drop_step"] == SAFE["drop_step"] and PACE["still"] == SAFE["still"]
        assert (dev.settle, dev.press, dev.hold, dev.gap) == (0.35, 0.2, 0.2, 0.1)
        assert builder.select_pause == SAFE["select"]
    assert PACE == before
    assert dev.press == FAST["press"] and builder.select_pause == FAST["select"]
