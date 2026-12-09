import asyncio
from types import SimpleNamespace

import discord

from basebot.updates import OFF, UpdateChannels, can_post, pick_channel


def perms(send=True, embed=True, view=True):
    return SimpleNamespace(view_channel=view, send_messages=send, embed_links=embed)


class Channel:
    def __init__(self, id, name="general", ok=True, embed=True):
        self.id, self.name, self.ok, self.embed = id, name, ok, embed
        self.sent = []
        self.mention = f"<#{id}>"

    def permissions_for(self, me):
        return perms(send=self.ok, embed=self.embed)

    async def send(self, embed=None, **kw):
        if self.id == 999:
            raise discord.HTTPException(SimpleNamespace(status=403, reason="Forbidden"), "Missing Access")
        self.sent.append(embed)


class Guild:
    def __init__(self, id, name, channels, system=None):
        self.id, self.name = id, name
        self.channels = {c.id: c for c in channels}
        self.system_channel = system
        self.me = object()

    def get_channel(self, cid):
        return self.channels.get(cid)


def test_choices_are_saved(tmp_path):
    path = tmp_path / "update_channels.json"
    u = UpdateChannels(path)
    u.set(1, 11)
    u.turn_off(2)
    again = UpdateChannels(path)
    assert again.get(1) == 11 and again.get(2) == OFF and again.get(3) is None
    again.reset(1)
    assert UpdateChannels(path).get(1) is None


def test_pick_channel_prefers_the_choice_then_the_bot_channel_then_system():
    chosen, bots, system = Channel(1, "news"), Channel(2, "bot"), Channel(3, "welcome")
    g = Guild(10, "S", [chosen, bots, system], system=system)
    assert pick_channel(g, 1, {2}) == (chosen, "chosen")
    assert pick_channel(g, None, {2}) == (bots, "bot channel")
    assert pick_channel(g, None, set()) == (system, "system channel")
    assert pick_channel(g, OFF, {2}) == (None, "turned off")
    assert pick_channel(g, 77, {2})[0] is None  # its chosen channel was deleted: don't guess another
    quiet = Guild(11, "Q", [Channel(4, ok=False)], system=Channel(5, embed=False))
    assert pick_channel(quiet, None, {4}) == (None, "no channel it can post in")
    assert not can_post(Channel(6, embed=False), object())  # cards need Embed Links


def test_announce_goes_to_each_servers_channel_and_reports(tmp_path):
    from basebot.bot import BaseBot, send_announcement, update_targets

    a_news, b_sys, broken = Channel(1, "news"), Channel(2, "welcome"), Channel(999, "locked")
    guilds = [Guild(10, "Alpha", [a_news]), Guild(20, "Bravo", [b_sys], system=b_sys),
              Guild(30, "Charlie", [Channel(3)]), Guild(40, "Delta", [broken], system=broken),
              Guild(50, "Echo", [Channel(5, ok=False)])]
    bot = BaseBot(None, None, updates=UpdateChannels(tmp_path / "u.json"))
    bot.updates.set(10, 1)
    bot.updates.turn_off(30)
    type(bot).guilds = property(lambda self: guilds)  # noqa: the real list comes from Discord
    try:
        go, skip = update_targets(bot)
        assert [(g.name, ch.name) for g, ch, _ in go] == [("Alpha", "news"), ("Bravo", "welcome"), ("Delta", "locked")]
        assert [(g.name, why) for g, why in skip] == [("Charlie", "turned off"), ("Echo", "no channel it can post in")]
        embed = discord.Embed(title="x")
        report = asyncio.run(send_announcement(bot, embed))
    finally:
        del type(bot).guilds
    assert a_news.sent == [embed] and b_sys.sent == [embed]
    assert "Sent to **2** servers" in report and "Charlie (turned off)" in report and "Failed: Delta" in report


def test_commands_are_registered():
    from basebot.bot import BaseBot

    names = {c.name for c in BaseBot(None, None).tree.get_commands()}
    assert {"updates", "announce"} <= names
