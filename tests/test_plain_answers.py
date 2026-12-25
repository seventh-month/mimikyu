"""What people are told when the bot can't do what they asked: people without tokens get a way to
buy some, members get no instructions meant for whoever runs the bot, and everyone hears early
that it only builds Town Hall 19 bases."""

import asyncio
from types import SimpleNamespace

import basebot.bot as botmod
from basebot import buy, helptext, looks
from basebot.checks import missing
from basebot.layout import Building, Layout
from basebot.pipeline import GridNotFound, ScanResult
from test_shop import ADMIN, ALICE, BOB, TEN, make_shop
from test_topup import Clicker


def run(coro):
    return asyncio.run(coro)


def said(who):
    """(text, labels of the buttons) of the last reply."""
    text, kw = who.replies[-1]
    text = text if text is not None else kw["embed"].title + ": " + kw["embed"].description
    return text, [b.label for b in getattr(kw.get("view"), "children", [])]


class Picture:
    filename, size = "a.png", 10

    async def read(self):
        return b"x"


def test_people_without_tokens_are_shown_the_shop(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    who = Clicker(BOB, guild)
    assert not bot.may_scan(who.user)
    run(botmod.scan_command(bot, who, Picture()))
    text, buttons = said(who)
    assert "whitelist" not in text and f"<#{shop.buy_channel_id}>" in text and buttons == ["Buy tokens"]
    run(botmod.scan_command(bot, who, None, "https://link.clashofclans.com/en?action=OpenReplay&id=1"))
    assert "need a token to scan" in said(who)[0] and said(who)[1] == ["Buy tokens"]
    if bot.builder is not None:
        run(botmod.start_build(bot, who, Layout([Building("town_hall", 1, 1)]), "x"))
        assert "need a token to build" in said(who)[0] and said(who)[1] == ["Buy tokens"]
    shop.store.spot_limit = 1
    shop.store.channels[ALICE] = 5
    bot.tokens.give(ALICE, 1)
    assert "/waitlist join" in botmod.no_access_text(bot, "scan")  # full: how to hear of a free spot


def test_out_of_tokens_outside_the_shops_server_still_links_to_it(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    who = Clicker(BOB, guild)
    who.guild_id = guild.id + 1  # Top up buttons only work in the shop's server
    run(botmod.say_out_of_tokens(bot, who))
    assert "out of tokens" in said(who)[0] and said(who)[1] == ["Buy tokens"]


def test_without_a_shop_they_are_told_who_to_ask():
    assert botmod.no_access_text(SimpleNamespace(shop=None), "build") == (
        "You can't build bases yet: ask an admin for tokens.")


def test_scan_errors_keep_the_bots_insides_for_admins(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)

    class Scanner:
        corner_model = None
        error = GridNotFound("detections don't line up on a tile grid (fit 1.02 of 2)")

        def scan(self, path, title=""):
            if self.error:
                raise self.error
            return ScanResult(layout=Layout(), grid=None, frame=None)

    bot.scanner = Scanner()
    for error in (Scanner.error, None):  # no grid found, then nothing read in it
        Scanner.error = error
        texts = {}
        for uid in (ALICE, ADMIN):
            who = Clicker(uid, guild)
            assert not run(botmod.send_scan(bot, who, Picture(), "Base"))
            texts[uid] = said(who)[0]
        for inside in ("README", "model", "tile grid", "fit 1.02"):
            assert inside not in texts[ALICE], inside
        assert "Rescan" in texts[ALICE] and "zoomed all the way out" in texts[ALICE].replace("\n", " ")
        assert "For admins" in texts[ADMIN] and "training/README.md" in texts[ADMIN]


def test_town_hall_19_only_is_said_before_anyone_pays_or_builds(tmp_path):
    bot, shop, api, guild = make_shop(tmp_path)
    assert "Town Hall 19 bases only" in str(buy.front_embed(shop).to_dict())
    assert "Town Hall 19" in str(buy.welcome_embed(shop, guild.get_member(ALICE), shop.packs[TEN]).to_dict())
    assert "Town Hall 19" in botmod.SCAN_HOW and "Town Hall 19" in bot.tree.get_command("scan").description
    viewer = helptext.Viewer(building=True, may_build=True)
    assert all("Town Hall 19 bases only" in helptext.topic_embed(viewer, t).description for t in ("scan", "build"))

    from test_missing import full  # a lower level is always short of something: said on its scan card
    few = looks._missing_text(missing(full(army_camp=1)), True, True)
    assert "Not a Town Hall 19 base?" in few
    assert "Not a Town Hall 19 base?" not in looks._missing_text(missing(full(wall=3)), True, True)  # only walls


def test_a_newcomer_in_the_wrong_channel_gets_the_shop_button(tmp_path):
    import discord

    bot, shop, api, guild = make_shop(tmp_path)
    bot.allowed_channel_ids = frozenset()
    bot.channel_allowed = lambda interaction: False
    who = Clicker(BOB, guild)
    who.type, who.channel_id = discord.InteractionType.application_command, 1
    assert not run(bot.tree.interaction_check(who))
    assert "Buy tokens" in said(who)[0] and said(who)[1] == ["Buy tokens"]
    shop.store.channels[BOB] = 5  # has a channel already: just sent there
    assert not run(bot.tree.interaction_check(who))
    assert "<#5>" in said(who)[0] and said(who)[1] == []
