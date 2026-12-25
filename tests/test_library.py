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
    assert "Already built" in embed.description and "OpenLayout" in embed.description
    assert "Open saved layout" in [c.label for c in view.children]


def test_save_and_share_keeps_the_link(tmp_path):
    from basebot.bot import share_layout
    from basebot.remote_build import BuildService

    class Service(BuildService):
        def share(self, save=False, context=None):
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


def test_the_bot_keeps_an_empty_library_on_disk(tmp_path):
    from basebot.bot import BaseBot

    path = tmp_path / "saved.db"
    bot = BaseBot(SimpleNamespace(corner_model=None), None, library=LayoutLibrary(path))  # nothing saved yet
    bot.library.save(base(), "https://link/1")
    assert LayoutLibrary(path).find(base()).link == "https://link/1"  # a restart still has it


def test_bases_pages_list_six_with_a_summary_and_open_one_full_size(tmp_path):
    from basebot import bot as botmod
    from basebot.library import Saved

    lib = LayoutLibrary(None)
    now = time.time()
    for n in range(8):
        lay = base(shift=n * 3, walls=40 + n)
        lay.buildings[0].level = 12 + n % 3  # the town hall
        lib.save(lay, f"https://link/{n}", f"Base {n}", 42 if n % 2 else 7, now=now - n * 86400)
    every = lib.all()
    assert len(every) == 8 and every[0].title == "Base 0"  # newest first
    bot = SimpleNamespace(library=lib)

    page = asyncio.run(botmod.library_page(bot, every, 0, len(every)))
    e = page["embed"]
    assert "**8** saved" in e.description and "**7** this week" in e.description and "2** members" in e.description
    assert "<@" not in e.description and not any("<@" in f.value for f in e.fields)  # who saved them isn't shown
    assert [f.name for f in e.fields] == [f"{n + 1}. Base {n} · #{every[n].id}" for n in range(6)]
    assert "TH12" in e.fields[0].value and "[Open in game](https://link/0)" in e.fields[0].value
    assert "Page 1 of 2" in e.footer.text
    last = asyncio.run(botmod.library_page(bot, every, 1, len(every)))["embed"]
    assert len(last.fields) == 2 and "bases 7-8 of 8" in last.footer.text

    one = asyncio.run(botmod.base_page(bot, every, 2))["embed"]
    names = [f.name for f in one.fields]
    assert one.title.endswith("Base 2") and "Expires" in names and any("Walls" in n for n in names)
    assert "Saved by" not in names
    assert next(f.value for f in one.fields if "Town Hall" in f.name) == "Level **14**"



def test_contact_sheet_numbers_the_pictures():
    from PIL import Image
    import io

    from basebot.render import contact_sheet, render_png_bytes

    sheet = Image.open(io.BytesIO(contact_sheet([render_png_bytes(base())] * 5 + [b"broken"])))
    assert sheet.size == (3 * 400 + 4 * 8, 2 * 300 + 3 * 8)  # 3 across, 2 down


def test_admins_add_and_remove_bases(monkeypatch):
    import io

    from PIL import Image

    from basebot import bot as botmod

    png = io.BytesIO()
    Image.new("RGB", (40, 30), "green").save(png, format="PNG")

    class Upload:
        filename, size = "base.png", 100

        async def read(self):
            return png.getvalue()

    class Replies:
        def __init__(self):
            self.sent = []

        async def send_message(self, text=None, **kw):
            self.sent.append(text)

        async def defer(self, **kw):
            pass

        async def send(self, text=None, **kw):
            self.sent.append(text)

    class Scanner:
        corner_model = None
        layout = base()

        def scan(self, path, title):
            return SimpleNamespace(layout=self.layout, notes=[])

    lib = LayoutLibrary(None)
    scanner = Scanner()
    bot = SimpleNamespace(library=lib, scanner=scanner, is_admin=lambda u: u.id == 1)

    def run(fn, uid, *args):
        r = Replies()
        asyncio.run(fn(bot, SimpleNamespace(user=SimpleNamespace(id=uid), response=r, followup=r), *args))
        return r.sent[-1]

    good = "https://link.clashofclans.com/en?action=OpenLayout&id=TH16%3AWB%3AAAAATQAAAAIbbEbr"
    assert "Only bot admins" in run(botmod.add_base, 2, good, Upload(), "mine")
    assert "isn't a Clash of Clans layout link" in run(botmod.add_base, 1, "https://evil.example/x", Upload(), "x")
    assert "isn't a Clash of Clans" in run(botmod.add_base, 1, "https://link.clashofclans.com/en?action=Other&id=1",
                                           Upload(), "x")
    assert "Added **Ring base**" in run(botmod.add_base, 1, good, Upload(), "Ring base")
    added = lib.all()[0]
    assert added.link == good and added.saved_by == 1 and lib.screenshot(added.id).startswith(b"\x89PNG")
    assert lib.find(base()).id == added.id  # a later scan of this base shows the link

    scanner.layout = botmod.Layout()  # can't read the screenshot: kept, with a warning
    assert "couldn't read the base" in run(botmod.add_base, 1, good, Upload(), "Unread")
    assert len(lib) == 2

    nameless = run(botmod.add_base, 1, good.replace("AAAAT", "BBBBT"), Upload(), "")  # no name: a placeholder
    assert "Added **TH16 base · " in nameless
    assert botmod.placeholder_base_name("https://link.clashofclans.com/en?action=OpenLayout&id=x", base(),
                                        now=0) == "Base · 1 Jan 1970"

    assert "Only bot admins" in run(botmod.remove_base, 2, added.id)
    assert "Removed **Ring base**" in run(botmod.remove_base, 1, added.id)
    assert "no base #" in run(botmod.remove_base, 1, added.id) and len(lib) == 2


def test_random_reaches_every_kept_layout_and_no_expired_one():
    lib = LayoutLibrary(None)
    assert lib.random() is None
    now = time.time()
    lib.save(base(), "https://link/1", now=now)
    lib.save(base(shift=10), "https://link/2", now=now)
    lib.save(base(walls=5), "https://link/old", now=now)
    lib.db.execute("UPDATE saved SET saved_at=? WHERE link='https://link/old'", (now - KEEP_SECONDS - 1,))
    assert {lib.random(now).link for _ in range(100)} == {"https://link/1", "https://link/2"}


def test_leak_posts_a_saved_base_for_everyone_but_only_for_admins():
    from basebot.bot import BaseBot

    ADMIN, MEMBER, SAVER = 1, 2, 424242
    lib = LayoutLibrary(None)
    bot = BaseBot(None, None, library=lib, admin_ids=frozenset({ADMIN}))
    leak = bot.tree.get_command("leak").callback

    def run(uid):
        calls = []

        def note(what):
            async def call(*args, **kw):
                calls.append((what, args, kw))
            return call

        asyncio.run(leak(SimpleNamespace(
            user=SimpleNamespace(id=uid), response=SimpleNamespace(send_message=note("reply"), defer=note("defer")),
            followup=SimpleNamespace(send=note("post")))))
        return calls

    [(what, args, kw)] = run(ADMIN)  # nothing saved yet
    assert what == "reply" and "No bases saved" in args[0] and kw["ephemeral"]

    lib.save(base(), "https://link/1", "War base", SAVER)
    [(what, args, kw)] = run(MEMBER)
    assert what == "reply" and "admins" in args[0] and kw["ephemeral"]

    (first, _, deferred), (second, _, post) = run(ADMIN)
    assert (first, second) == ("defer", "post")
    assert not deferred.get("ephemeral") and not post.get("ephemeral")  # the whole channel sees it
    embed = post["embed"]
    assert "War base" in embed.title and "https://link/1" in embed.description
    assert str(SAVER) not in str(embed.to_dict())  # not whose it is
    [picture] = post["files"]
    assert embed.image.url == f"attachment://{picture.filename}"
    assert [b.url for b in post["view"].children] == ["https://link/1"]
