"""The base generator: valid layouts every time, learning from saved bases, admins only."""

import asyncio
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from basebot.catalogue import DEFENCES, GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from basebot.generate import (close_gaps, depth_rank, generate, generate_from_library, learn_profile, remix_plan,
                              ring_walls, tweak, tweakable, wall_depth)
from basebot.layout import Building, Layout
from basebot.library import SAME_SWAPPED, LayoutLibrary, swapped

ADMIN, ALICE = 1, 2


def test_ring_walls_use_every_wall_on_the_map():
    for seed in range(20):
        walls = ring_walls(random.Random(seed))
        assert len(walls) == WALL_MAX
        assert all(0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE for x, y in walls)


def test_wall_depth_counts_rings_and_ignores_diagonal_leaks():
    walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    for x, y in ring_walls(random.Random(0)):
        walls[y, x] = True
    depth = wall_depth(walls)
    assert depth[0, 0] == 0
    assert depth[GRID_SIZE // 2, GRID_SIZE // 2] == 3  # core, middle and outer ring

    # a diagonal line of walls doesn't stop troops: they step between them
    diag = np.zeros((10, 10), bool)
    for i in range(10):
        diag[i, i] = True
    assert wall_depth(diag).max() == 1  # only the wall tiles themselves


def test_close_gaps_fills_a_missing_wall_but_not_buildings():
    walls = np.zeros((10, 10), bool)
    walls[5, :] = True
    walls[5, 4] = False  # a scan missed one
    assert close_gaps(walls)[5, 4]
    blocked = np.zeros_like(walls)
    blocked[5, 4] = True  # a building stands in the gap
    assert not close_gaps(walls, blocked)[5, 4]


def test_depth_rank():
    assert list(depth_rank(np.array([0, 1, 2]))) == [0.0, 0.5, 1.0]
    assert list(depth_rank(np.array([0, 0]))) == [0.5, 0.5]


def test_generated_base_is_valid():
    made = generate(seed=3, iterations=300)
    layout = made.layout
    counts = Counter(b.type for b in layout.buildings)
    assert counts.pop("wall") == WALL_MAX
    assert not made.left_out
    assert counts == Counter({t: n for t, n in TH19_MAX.items()})
    assert not layout.overlaps()
    assert all(0 <= b.x and b.x + b.size <= GRID_SIZE and 0 <= b.y and b.y + b.size <= GRID_SIZE
               for b in layout.buildings)
    assert made.score.exposed == 0  # no defence left outside the walls
    # the same seed makes the same base
    again = generate(seed=3, iterations=300)
    assert again.layout.to_dict() == layout.to_dict()


def test_every_seed_fits_everything_behind_the_walls():
    for seed in range(12):
        made = generate(seed=seed, iterations=100)
        assert not made.left_out, seed
        assert made.score.exposed == 0, seed
        assert not made.layout.overlaps(), seed


def _toy_base(th_deep: bool) -> Layout:
    """Two rings; the Town Hall in the core (or outside), collectors outside."""
    walls = [(x, y) for x, y in ring_walls(random.Random(1))]
    pieces = [Building("wall", x, y) for x, y in walls]
    c = GRID_SIZE // 2
    pieces.append(Building("town_hall", c - 2, c - 2) if th_deep else Building("town_hall", 0, 0))
    pieces += [Building("gold_mine", 40, 4 * i) for i in range(3)]
    pieces += [Building("air_defense", c - 2 + 9 * (i - 1), c - 10) for i in range(3)]
    return Layout(pieces)


def test_learn_profile_follows_saved_bases():
    deep = learn_profile([_toy_base(True)] * 3)
    shallow = learn_profile([_toy_base(False)] * 3)
    assert deep["town_hall"] > deep["gold_mine"]
    assert shallow["town_hall"] < deep["town_hall"]
    # too few examples: the default
    assert learn_profile([_toy_base(True)])["town_hall"] == 1.0
    # partial scans (few walls) are ignored
    assert learn_profile([Layout([Building("town_hall", 0, 0)])] * 5)["town_hall"] == 1.0


def test_generate_from_library_counts_what_it_learned_from(tmp_path):
    lib = LayoutLibrary(None)
    for i in range(2):
        lib.save(_toy_base(True), f"https://link/{i}")
    made = generate_from_library(lib, seed=1, iterations=50)
    assert made.learned_from == len(lib.all())
    assert made.walls_from.startswith("#")  # a saved base's walls by default
    assert generate_from_library(lib, seed=1, iterations=50, style="rings").walls_from == ""
    assert generate_from_library(LayoutLibrary(None), seed=1, iterations=50).walls_from == ""  # nothing saved


def _saved_like_base() -> Layout:
    """A full base in the ring template, as if scanned and saved: walls plus every building."""
    return generate(seed=9, iterations=0).layout


def test_remix_keeps_the_saved_plan_turned_and_puts_buildings_on_its_spots():
    saved = _saved_like_base()
    spots = sorted((b.size, b.x, b.y) for b in saved.buildings if b.type != "wall")
    for seed in range(8):
        walls, slots = remix_plan(saved, random.Random(seed))
        assert len(walls) == WALL_MAX and len(slots) == len(spots)
        assert walls != {(b.x, b.y) for b in saved.buildings if b.type == "wall"}  # never as saved
        taken = {(x + i, y + j) for x, y, sz in slots for i in range(sz) for j in range(sz)}
        assert not walls & taken

    made = generate(seed=4, iterations=200, walls_of=saved, walls_from="#1")
    assert not made.left_out and not made.layout.overlaps()
    counts = Counter(b.type for b in made.layout.buildings)
    assert counts.pop("wall") == WALL_MAX and counts == Counter(TH19_MAX)
    # every building stands on one of the saved base's spots (turned the same way)
    walls, slots = remix_plan(saved, random.Random(4))
    assert {(b.x, b.y, b.size) for b in made.layout.buildings if b.type != "wall"} <= set(slots)


def test_remix_pads_a_scan_that_missed_walls():
    saved = _saved_like_base()
    walls = [b for b in saved.buildings if b.type == "wall"]
    short = Layout([b for b in saved.buildings if b.type != "wall"] + walls[:-30])
    got, _ = remix_plan(short, random.Random(0))
    assert len(got) == WALL_MAX


# ---- tweaking a saved base ---------------------------------------------------------------

def _where(layout, only=lambda b: True):
    return sorted((b.type, b.x, b.y) for b in layout.buildings if only(b))


def test_a_tweak_keeps_the_base_and_only_trades_places():
    saved = generate(seed=9, iterations=300).layout
    before = _where(saved)
    for seed in range(5):
        made = tweak(saved, seed)
        assert _where(saved) == before  # the saved base itself isn't touched
        fixed = lambda b: b.type in ("wall", "town_hall")  # noqa: E731
        assert _where(made.layout, fixed) == _where(saved, fixed)
        assert sorted((b.size, b.x, b.y) for b in made.layout.buildings) == sorted(
            (b.size, b.x, b.y) for b in saved.buildings)
        assert Counter(b.type for b in made.layout.buildings) == Counter(b.type for b in saved.buildings)
        moved = [id(b) for pair in made.swaps for b in pair]
        assert len(moved) == len(set(moved)) and swapped(made.layout, saved) > SAME_SWAPPED
        assert all(a.type in DEFENCES or b.type in DEFENCES for a, b in made.swaps)
        assert made.after.total >= made.before.total and made.after.exposed <= made.before.exposed
        assert made.after.ground >= made.before.ground and made.after.air >= made.before.air
    assert _where(tweak(saved, 3).layout) == _where(tweak(saved, 3).layout) != _where(tweak(saved, 4).layout)


def test_only_whole_buildable_bases_are_tweaked():
    saved = _saved_like_base()
    assert tweakable(saved)
    assert not tweakable(Layout())
    assert not tweakable(Layout([b for b in saved.buildings if b.type != "town_hall"]))
    assert not tweakable(Layout([b for b in saved.buildings if b.type != "wall"]))
    th = next(b for b in saved.buildings if b.type == "town_hall")
    assert not tweakable(Layout(saved.buildings + [Building("wall", th.x, th.y)]))  # overlaps
    few = [b for b in saved.buildings if b.type in ("wall", "town_hall", "army_camp")]
    with pytest.raises(ValueError):
        tweak(Layout(few), 1)


def test_the_library_keeps_a_tweak_beside_the_original():
    lib = LayoutLibrary(None)
    saved = _saved_like_base()
    first = lib.save(saved, "https://link/original", "Mine", ALICE)
    made = tweak(saved, 1).layout
    assert lib.find(made) is None  # a scan of the tweak isn't told it's the original
    second = lib.save(made, "https://link/tweak", "Tweak", ALICE)
    assert second.id != first.id and lib.get(first.id).link == "https://link/original"
    assert lib.find(saved).id == first.id and lib.find(made).id == second.id
    # the same base again, a few types misread: still the same one
    again = Layout([Building(b.type, b.x, b.y) for b in saved.buildings])
    for b in [b for b in again.buildings if b.type == "wizard_tower"][:3]:
        b.type = "bomb_tower"
    assert lib.find(again).id == first.id
    assert sorted(lib.ids()) == [first.id, second.id]


# ---- the Discord command ---------------------------------------------------------------

class Replies:
    def __init__(self):
        self.sent = []

    async def send_message(self, text=None, ephemeral=False, **kw):
        self.sent.append(text)

    async def defer(self, **kw):
        self.sent.append("deferred")

    async def send(self, text=None, ephemeral=False, embed=None, **kw):
        self.sent.append(text if text is not None else embed.title)


def interaction(uid):
    r = Replies()
    return SimpleNamespace(user=SimpleNamespace(id=uid, roles=[], guild=None, mention=f"<@{uid}>"),
                           guild_id=None, response=r, followup=r)


def make_bot(library=None, tokens=0):
    from basebot.bot import BaseBot
    from basebot.tokens import Tokens

    t = Tokens(None)
    t.give(ALICE, tokens or 1)
    if not tokens:
        t.spend(ALICE, "test")  # known, but out of tokens
    return BaseBot(None, None, None, admin_ids=frozenset({ADMIN}), library=library, tokens=t)


def test_a_completely_new_base_is_for_admins_only(monkeypatch):
    from basebot import bot as botmod
    from basebot.bot import GenerateView

    bot = make_bot()
    cmd = bot.tree.get_command("generate")
    assert cmd.default_permissions is None  # members see the command

    made = generate(seed=2, iterations=20)
    monkeypatch.setattr(botmod, "generate_from_library", lambda lib, seed, title="", style="saved": made)

    async def go():
        stranger = interaction(ALICE)
        await cmd.callback(stranger, style="rings")
        assert len(stranger.response.sent) == 1 and "Only bot admins" in stranger.response.sent[0]

        admin = interaction(ADMIN)
        await cmd.callback(admin, seed=5, style="saved")
        assert admin.response.sent[0] == "deferred" and "Generated base" in admin.response.sent[1]

        view = GenerateView(bot, made)
        assert view.build_it not in view.children  # building isn't switched on
        refused = interaction(ALICE)
        assert not await view.interaction_check(refused)
        assert await view.interaction_check(interaction(ADMIN))

    asyncio.run(go())


def test_members_get_a_tweak_of_a_random_saved_base_for_one_token():
    lib = LayoutLibrary(None)
    saved = lib.save(_saved_like_base(), "https://link/1", "Bob's secret war base", 77)
    bot = make_bot(lib, tokens=2)
    cmd = bot.tree.get_command("generate")

    async def go():
        a = interaction(ALICE)
        await cmd.callback(a, title="")
        assert a.response.sent[0] == "deferred" and f"Tweak of base #{saved.id}" in a.response.sent[1]
        assert bot.tokens.balance(ALICE) == 1
        await cmd.callback(interaction(ALICE))  # the unused token isn't carried over
        assert bot.tokens.balance(ALICE) == 0
        broke = interaction(ALICE)
        await cmd.callback(broke)
        assert "out of tokens" in broke.response.sent[0] and bot.tokens.balance(ALICE) == 0

    asyncio.run(go())


def test_nobody_pays_when_there_is_no_tweak_to_give(monkeypatch):
    from basebot import bot as botmod

    lib = LayoutLibrary(None)
    bot = make_bot(lib, tokens=1)
    cmd = bot.tree.get_command("generate")

    async def go():
        lib.save(Layout([Building("wall", i, 0) for i in range(40)]), "https://link/2", "Half", ALICE)
        a = interaction(ALICE)
        await cmd.callback(a)  # nothing whole enough to tweak
        assert len(a.response.sent) == 1 and "no saved base to tweak" in a.response.sent[0]
        assert bot.tokens.balance(ALICE) == 1

        lib.save(_saved_like_base(), "https://link/1", "", ADMIN)

        def broken(*a, **kw):
            raise RuntimeError("no picture")

        monkeypatch.setattr(botmod, "render_png_bytes", broken)
        with pytest.raises(RuntimeError):
            await cmd.callback(interaction(ALICE))
        assert bot.tokens.balance(ALICE) == 1  # given back

    asyncio.run(go())


def test_the_base_is_random_and_its_title_stays_private():
    from basebot.bot import random_tweak, tweaked_embed

    lib = LayoutLibrary(None)
    for seed in (9, 10):
        lib.save(generate(seed=seed, iterations=0).layout, f"https://link/{seed}", "Bob's secret war base", 77)
    assert {random_tweak(lib)[1] for _ in range(40)} == set(lib.ids())
    made, number = random_tweak(lib)
    e = tweaked_embed(made, number, True)
    assert "secret" not in str(e.to_dict()) and "https://link" not in str(e.to_dict())
    assert random_tweak(lib, "Mine now")[0].layout.title == "Mine now"


def test_the_token_covers_build_it_also_after_a_restart(tmp_path):
    from basebot.bot import ScanView
    from basebot.scans import ScanStore

    lib = LayoutLibrary(None)
    lib.save(_saved_like_base(), "https://link/1", "", 77)
    bot = make_bot(lib, tokens=1)
    bot.scans = ScanStore(tmp_path / "scans.db")
    shown = []

    async def go():
        a = interaction(ALICE)

        async def send(text=None, view=None, **kw):
            if view is not None:
                shown.append(view)
            return SimpleNamespace(id=5, channel=SimpleNamespace(id=6))

        a.followup = SimpleNamespace(send=send)
        await bot.tree.get_command("generate").callback(a, title="New one")

    asyncio.run(go())
    view, = shown
    assert isinstance(view, ScanView) and view.owner == ALICE and view.rescan not in view.children
    assert view.ticket.paid and not view.ticket.built and bot.tokens.balance(ALICE) == 0
    kept, = ScanStore(tmp_path / "scans.db").all()
    assert kept.ticket == view.ticket.id and kept.title == "New one"
    assert _where(kept.layout) == _where(view.layout)
