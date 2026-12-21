"""The base generator: valid layouts every time, learning from saved bases, admins only."""

import asyncio
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np

from basebot.catalogue import DEFENCES, GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from basebot.generate import (close_gaps, depth_rank, generate, generate_from_library, learn_profile, remix_plan,
                              ring_walls, wall_depth)
from basebot.layout import Building, Layout
from basebot.library import LayoutLibrary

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


def test_generate_command_is_for_admins_only(monkeypatch):
    from basebot import bot as botmod
    from basebot.bot import BaseBot, GenerateView

    bot = BaseBot(None, None, None, admin_ids=frozenset({ADMIN}))
    cmd = bot.tree.get_command("generate")
    assert cmd is not None

    made = generate(seed=2, iterations=20)
    monkeypatch.setattr(botmod, "generate_from_library", lambda lib, seed, title="", style="saved": made)

    async def go():
        stranger = interaction(ALICE)
        await cmd.callback(stranger, None, "")
        assert stranger.response.sent == ["Only bot admins can use /generate."]

        admin = interaction(ADMIN)
        await cmd.callback(admin, 5, "")
        assert admin.response.sent[0] == "deferred" and "Generated base" in admin.response.sent[1]

        view = GenerateView(bot, made)
        assert view.build_it not in view.children  # building isn't switched on
        refused = interaction(ALICE)
        assert not await view.interaction_check(refused)
        assert await view.interaction_check(interaction(ADMIN))

    asyncio.run(go())
