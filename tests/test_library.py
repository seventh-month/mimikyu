import asyncio
import time
from types import SimpleNamespace

from basebot.layout import Building, Layout
from basebot.library import KEEP_SECONDS, LayoutLibrary, similarity


def base(shift=0, walls=40) -> Layout:
    b = [Building("town_hall", 20, 20), Building("x_bow", 10, 12), Building("cannon", 30, 8)]
    b += [Building("wall", 5 + i % 20, 5 + i // 20 * 30) for i in range(walls)]
    return Layout(buildings=[Building(p.type, p.x + shift, p.y) for p in b])


def test_similarity_allows_a_tile_of_slack():
    a = base()
    assert similarity(a, base()) == 1.0
    nudged = base()
    nudged.buildings[1].x += 1  # one piece read a tile off
    assert similarity(a, nudged) == 1.0
    moved = base()
    moved.buildings[1].x += 3  # really somewhere else
    assert similarity(a, moved) < 1.0
    assert similarity(a, Layout()) == 0.0
    other = Layout(buildings=[Building("cannon", 1, 1), Building("wall", 40, 40)])
    assert similarity(a, other) < 0.1


def test_a_type_must_match():
    a = Layout(buildings=[Building("cannon", 1, 1)])
    assert similarity(a, Layout(buildings=[Building("x_bow", 1, 1)])) == 0.0


def test_save_find_and_replace(tmp_path):
    path = tmp_path / "saved.db"
    lib = LayoutLibrary(path)
    assert lib.find(base()) is None
    lib.save(base(), "https://link/1", "first", 42, now=time.time() - 100)
    rescan = base()
    del rescan.buildings[-2:]  # two walls missed this time
    hit = lib.find(rescan)
    assert hit.link == "https://link/1" and hit.saved_by == 42 and 0.9 <= hit.score < 1
    assert lib.find(Layout(buildings=[Building("cannon", 0, 0)])) is None
    assert lib.find(base(walls=5)) is None  # too different in size to be the same base

    lib.save(rescan, "https://link/2", "again", 7, now=time.time() - 50)  # the same base: replaced, not added
    assert len(lib) == 1 and lib.find(base()).link == "https://link/2"
    lib.save(base(shift=10), "https://link/3")  # a different base
    assert len(lib) == 2
    assert LayoutLibrary(path).find(base(shift=10)).link == "https://link/3"  # kept on disk


def test_a_scan_of_a_saved_base_shows_its_link():
    from basebot.bot import BaseBot, send_scan

    class Scanner:
        corner_model = None

        def scan(self, path, title):
            return SimpleNamespace(layout=base(), notes=[])

    class Attachment:
        filename, size = "a.png", 10

        async def read(self):
            return b"png"

    sent = []

    class Followup:
        async def send(self, embed=None, view=None, **kw):
            sent.append((embed, view))

    bot = BaseBot(Scanner(), None)
    who = SimpleNamespace(followup=Followup(), user=SimpleNamespace(id=1))
    asyncio.run(send_scan(bot, who, Attachment(), "t"))
    embed, view = sent[-1]
    assert not any("Already built" in f.name for f in embed.fields)
    assert "Open saved layout" not in [c.label for c in view.children]

    bot.library.save(base(), "https://link.clashofclans.com/en?action=OpenLayout&id=x", now=time.time())
    asyncio.run(send_scan(bot, who, Attachment(), "t"))
    embed, view = sent[-1]
    assert any("Already built" in f.name and "OpenLayout" in f.value for f in embed.fields)
    assert "Open saved layout" in [c.label for c in view.children]


def test_save_and_share_keeps_the_link(tmp_path):
    from basebot.bot import share_layout
    from basebot.remote_build import BuildService

    class Service(BuildService):
        def share(self, save=False):
            return "https://link.clashofclans.com/en?action=OpenLayout&id=y"

    class Response:
        async def defer(self, **kw):
            pass

    class Followup:
        async def send(self, *a, **kw):
            pass

    svc = Service(out_root=tmp_path)
    bot = SimpleNamespace(builder=svc, build_user_ids=frozenset({42}), library=LayoutLibrary(None))
    who = SimpleNamespace(user=SimpleNamespace(id=42), response=Response(), followup=Followup())
    assert asyncio.run(share_layout(bot, who, save=False, service=svc, layout=base()))
    assert len(bot.library) == 0  # only a saved layout is kept
    assert asyncio.run(share_layout(bot, who, save=True, service=svc, layout=base(), title="mine"))
    hit = bot.library.find(base())
    assert hit.link.endswith("id=y") and hit.title == "mine" and hit.saved_by == 42


def test_saved_layouts_last_five_months_then_go(tmp_path):
    path = tmp_path / "saved.db"
    now = time.time()
    lib = LayoutLibrary(path)
    lib.save(base(), "https://link/old", now=now - KEEP_SECONDS - 60)  # just over 5 months ago
    lib.save(base(shift=10), "https://link/new", now=now - KEEP_SECONDS + 3600)  # just under
    assert lib.find(base()) is None  # too old to hand out
    assert lib.find(base(shift=10)).link == "https://link/new"
    reopened = LayoutLibrary(path)  # a restart keeps the fresh one and clears the stale one
    assert len(reopened) == 1 and reopened.find(base(shift=10)).link == "https://link/new"


def test_all_lists_newest_first_with_screenshots(tmp_path):
    lib = LayoutLibrary(tmp_path / "saved.db")
    other = Layout(buildings=[Building("cannon", i, 1) for i in range(30)])
    lib.save(base(), "https://link/1", "first", 1, now=time.time() - 100, screenshot=b"png1")
    lib.save(other, "https://link/2", "second", 2)
    listed = lib.all()
    assert [s.title for s in listed] == ["second", "first"]
    assert lib.screenshot(listed[1].id) == b"png1" and lib.screenshot(listed[0].id) is None
    lib.save(base(), "https://link/3", "first again", 1)  # same base, no new screenshot: keeps the old one
    assert lib.screenshot(listed[1].id) == b"png1"
