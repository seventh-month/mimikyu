"""/help command: a detailed card for one command, offered only to people who can use it."""

from types import SimpleNamespace

from basebot import helptext
from basebot.helptext import Viewer, find, topic_embed, topics_for

EVERYTHING = Viewer(building=True, may_build=True, admin=True, pays=True, multi=True, auto_share=True,
                    shop=True, season_pass=True, buy_channel_id=123)


def test_every_card_fits_discords_limits():
    for v in (EVERYTHING, Viewer()):
        for t in helptext.TOPICS:
            e = topic_embed(v, t.key)
            assert len(e) <= 6000 and len(e.title) <= 256 and len(e.description) <= 4096


def test_people_are_only_offered_what_they_can_use():
    member = Viewer(building=True, may_build=True, auto_share=True)
    keys = [t.key for t in topics_for(member)]
    assert {"scan", "build", "share", "resume", "status"} <= set(keys)
    assert "replay" not in keys  # /scan takes replay links
    assert not {"admin", "generate", "bases", "whitelist", "tokens", "shop", "accounts"} & set(keys)
    assert "no help for `bases`" in topic_embed(member, "bases").description
    for t in topics_for(member):  # nothing members read sends them to it
        assert "`/bases" not in topic_embed(member, t.key).description, t.key
        assert "/generate" not in topic_embed(member, t.key).description, t.key
    assert "/addbase" in topic_embed(EVERYTHING, "bases").description
    assert [t.key for t in topics_for(Viewer())] == ["scan", "report", "updates"]  # building off
    asked = topic_embed(member, "whitelist").description  # asked anyway: no hint that admin commands exist
    assert "no help for `whitelist`" in asked and "admin" not in asked.lower()
    assert find("replay").key == "scan" and find("buy").key == "shop"


def test_admins_get_every_admin_command_in_one_card():
    text = topic_embed(EVERYTHING, "admin").description
    for cmd in ("/tokens give", "/tokens take", "/tokens set", "/tokens remove", "/tokens list", "/whitelist add",
                "/generate", "/addbase", "/accounts", "/refund", "/season end", "/servers", "/announce"):
        assert cmd in text, cmd
    assert find("give").key == "admin"


def test_members_never_read_about_emulators_or_game_accounts():
    member = Viewer(building=True, may_build=True, pays=True, multi=True, auto_share=True, shop=True)
    for t in topics_for(member):
        text = (t.title + topic_embed(member, t.key).description).lower()
        assert "emulator" not in text and "account" not in text and "slot" not in text, t.key
    assert "`account`" in topic_embed(EVERYTHING, "resume").description  # bot admins still get it


def test_names_people_type_find_their_topic():
    assert find("/share").key == "share" and find("Save & share").key == "share"
    assert find("addbase").key == "bases" and find("cancel").key == "build" and find("SCAN").key == "scan"
    e = topic_embed(EVERYTHING, "nonsense")
    assert "no help for `nonsense`" in e.description and "`/help share`" in e.description


def test_cards_follow_the_bots_settings():
    auto = topic_embed(Viewer(building=True, auto_share=True), "share").description
    button = topic_embed(Viewer(building=True), "share").description
    assert "by itself" in auto and "leftmost card" in auto
    assert "by itself" not in button and "**Save & share** (under a finished build)" in button
    assert "token" in topic_embed(Viewer(building=True, pays=True), "scan").description
    assert "token" not in topic_embed(Viewer(building=True), "scan").description
    assert "`account`" in topic_embed(Viewer(building=True, multi=True, admin=True), "resume").description
    assert "`account`" not in topic_embed(Viewer(building=True, multi=True), "resume").description


def test_help_takes_a_command(tmp_path):
    import asyncio

    from basebot.bot import BaseBot, help_embed, help_viewer
    from basebot.remote_build import BuildService

    bot = BaseBot(None, None, BuildService(out_root=tmp_path), frozenset({42}), frozenset(), admin_ids=frozenset({42}))
    cmd = bot.tree.get_command("help")
    assert [p.name for p in cmd.parameters] == ["command"] and not cmd.parameters[0].required
    assert help_viewer(bot, SimpleNamespace(id=42)).admin
    assert "/help share" in help_embed(bot, SimpleNamespace(id=7)).footer.text

    sent = []
    i = SimpleNamespace(user=SimpleNamespace(id=7, roles=[]), response=SimpleNamespace(
        send_message=lambda **kw: _record(sent, kw)))
    asyncio.run(cmd.callback(i, command="share"))
    assert sent[-1]["embed"].title.startswith("\N{LINK SYMBOL} Sharing")
    asyncio.run(cmd.callback(i))
    assert sent[-1]["embed"].title == "Mimikyu"


async def _record(sent, kw):
    sent.append(kw)
