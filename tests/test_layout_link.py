"""/addbase from layout links: the bot opens each link in the game and screenshots the base."""

import asyncio
from types import SimpleNamespace

import numpy as np

from basebot.layout import Building, Layout
from basebot.layout_link import layout_link, layout_links, town_hall
from basebot.library import LayoutLibrary
from basebot.remote_build import BuildNotReady, BuildService

ID = "TH19%3AHV%3AAAAARgAAAAJYoYKZB6AXduPvAQjEDAK9"
LINK = f"https://link.clashofclans.com/en?action=OpenLayout&id={ID}"


def test_layout_links_are_checked_and_rebuilt():
    assert layout_link(LINK) == LINK
    assert layout_link(f"look: <{LINK}>.") == LINK
    assert layout_link(LINK.replace("%3A", ":")) == LINK  # unescaped ids come out escaped
    assert layout_link(LINK.replace("/en?", "/?")) == LINK  # no language: English
    assert layout_link("https://evil.example/en?action=OpenLayout&id=" + ID) is None
    assert layout_link(LINK.replace("OpenLayout", "OpenReplay")) is None
    assert layout_link(LINK + "';reboot;'") is None  # nothing but the id's own characters reaches the shell
    assert layout_link("https://link.clashofclans.com/en?action=OpenLayout&id=TH19:HV:short") is None
    other = LINK.replace("AAAARg", "BBBBRg")
    assert layout_links(f"{LINK}  {other},{LINK}\nnot a link") == [LINK, other]  # each once, in order
    assert town_hall(LINK) == 19


def base():
    return Layout(buildings=[Building("town_hall", 20, 20), Building("cannon", 10, 10)]
                  + [Building("wall", 5 + i, 5) for i in range(30)])


class Replies:
    def __init__(self):
        self.sent, self.edits = [], []

    async def send_message(self, text=None, **kw):
        self.sent.append(text)

    async def defer(self, **kw):
        pass

    async def send(self, text=None, wait=False, **kw):
        self.sent.append(text)
        replies = self

        class Message:
            async def edit(self, content=None, **kw):
                replies.edits.append(content)

        return Message()


def make_bot(tmp_path, fail_on=()):
    from basebot.bot import BaseBot

    class Account(BuildService):
        def __init__(self):
            super().__init__(out_root=tmp_path, name="main")
            self.opened = []

        def capture_layout(self, link):
            self.opened.append(link)
            if link in fail_on:
                raise BuildNotReady("The game didn't open that layout link.")
            return np.zeros((30, 40, 3), np.uint8)

    class Scanner:
        corner_model = None

        def scan(self, path, title):
            return SimpleNamespace(layout=base(), notes=[])

    acc = Account()
    bot = BaseBot(Scanner(), None, acc, admin_ids=frozenset({1}), library=LayoutLibrary(None))
    return bot, acc


def run(bot, uid, links, **kw):
    from basebot.bot import add_base

    r = Replies()
    asyncio.run(add_base(bot, SimpleNamespace(user=SimpleNamespace(id=uid, roles=[]), guild_id=None, response=r,
                                              followup=r), links, **kw))
    return r


def test_addbase_screenshots_each_link_itself(tmp_path):
    bot, acc = make_bot(tmp_path)
    assert "Only bot admins" in run(bot, 2, LINK).sent[-1]
    assert "isn't a Clash of Clans layout link" in run(bot, 1, "https://example.com").sent[-1]

    r = run(bot, 1, LINK)
    assert acc.opened == [LINK] and "Added **1** of 1 base" in r.sent[-1] and "TH19 base" in r.sent[-1]
    saved = bot.library.all()[0]
    assert saved.link == LINK and bot.library.screenshot(saved.id).startswith(b"\x89PNG")
    assert bot.library.find(base()).id == saved.id  # the screenshot was scanned: later scans match it
    assert acc.reserve()  # the account was given back


def test_addbase_takes_several_links_and_skips_or_reports_each(tmp_path):
    other = LINK.replace("AAAARg", "BBBBRg")
    broken = LINK.replace("AAAARg", "CCCCRg")
    bot, acc = make_bot(tmp_path, fail_on={broken})
    run(bot, 1, LINK)  # already in the library: not opened again
    acc.opened.clear()
    r = run(bot, 1, f"{LINK} {other} {broken}", name="Ring")
    assert acc.opened == [other, broken]
    last = r.sent[-1]
    assert "Added **1** of 3 bases" in last and "1. already in the library" in last
    assert "2. \N{WHITE HEAVY CHECK MARK} **Ring 2**" in last and "3. \N{CROSS MARK} couldn't open it" in last
    assert r.edits and "1 of 3 done" in r.edits[0]  # progress while it works

    assert "A screenshot only goes with one link" in run(bot, 1, f"{LINK} {other}",
                                                          screenshot=SimpleNamespace(filename="a.png")).sent[-1]
    many = " ".join(LINK.replace("AAAARg", f"A{n:04d}g") for n in range(21))
    assert "at most 20" in run(bot, 1, many).sent[-1]
