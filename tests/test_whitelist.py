"""/whitelist: who may build, and on which accounts."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from basebot.layout import Building, Layout
from basebot.remote_build import BuildNotReady, BuildPool, BuildService
from basebot.whitelist import Grant, Whitelist

ADMIN, ALICE, BOB = 1, 2, 3
HOME, OTHER = 100, 200
BUILDERS = 500


def member(uid, guild=None, roles=()):
    """A Member in ``guild`` (a plain User in DMs when ``guild`` is None)."""
    return SimpleNamespace(id=uid, guild=SimpleNamespace(id=guild) if guild else None,
                           roles=[SimpleNamespace(id=r) for r in roles])


def test_grants_are_saved_and_add_up(tmp_path):
    path = tmp_path / "wl.json"
    wl = Whitelist(path)
    assert wl.add(Grant("member", ALICE, "alt"))
    assert not wl.add(Grant("member", ALICE, "alt"))  # already there
    assert wl.add(Grant("server", HOME))
    assert wl.add(Grant("role", BUILDERS, "main", guild=HOME))
    assert wl.accounts_for(ALICE, set(), None) == {"alt"}  # a member grant counts in DMs too
    assert wl.accounts_for(ALICE, set(), HOME) == {"alt", None}  # plus her server's grant
    assert wl.accounts_for(BOB, {BUILDERS}, OTHER) == {"main"}
    assert wl.accounts_for(BOB, set(), OTHER) == set()

    again = Whitelist(path)  # read back from the file
    assert again.grants == wl.grants
    assert again.add(Grant("member", ALICE))  # "any account" replaces her single-account grant
    assert [g for g in again.grants if g.kind == "member"] == [Grant("member", ALICE)]
    assert not again.add(Grant("member", ALICE, "main"))  # covered by "any account"
    assert again.remove("server", HOME) == 1 and again.remove("server", HOME) == 0
    assert "server" not in path.read_text()

    path.write_text("{not json")
    with pytest.raises(SystemExit, match="broken"):
        Whitelist(path)


def bot_with(tmp_path, *grants, **kw):
    from basebot.bot import BaseBot

    wl = Whitelist(tmp_path / "wl.json")
    for g in grants:
        wl.add(g)
    main = BuildService(out_root=tmp_path / "a", name="main")
    alt = BuildService(out_root=tmp_path / "b", name="alt")
    return BaseBot(None, None, BuildPool([main, alt]), admin_ids=frozenset({ADMIN}), whitelist=wl, **kw), main, alt


def test_grants_choose_the_accounts(tmp_path):
    from basebot.bot import usable

    bot, main, alt = bot_with(tmp_path, Grant("member", ALICE, "alt"), Grant("server", HOME, "main"),
                              Grant("role", BUILDERS, guild=OTHER))
    assert usable(bot, member(ADMIN)) == [main, alt]  # admins: everything, everywhere
    assert usable(bot, member(ALICE)) == [alt]
    assert usable(bot, member(ALICE, HOME)) == [main, alt]
    assert usable(bot, member(BOB, HOME)) == [main]  # everyone in a whitelisted server
    assert usable(bot, member(BOB, OTHER)) == []
    assert usable(bot, member(BOB, OTHER, [BUILDERS])) == [main, alt]
    assert not bot.may_build(member(BOB, OTHER)) and bot.may_build(member(BOB, HOME))


def test_admins_alone_switch_building_on(tmp_path):
    from basebot.bot import BaseBot

    svc = BuildService(out_root=tmp_path)
    assert BaseBot(None, None, svc).builder is None
    assert BaseBot(None, None, svc, admin_ids=frozenset({ADMIN})).builder is not None
    wl = Whitelist(None)
    wl.add(Grant("member", ALICE))
    assert BaseBot(None, None, svc, whitelist=wl).builder is not None  # saved grants do too


class Replies:
    def __init__(self):
        self.sent = []

    async def send_message(self, text, ephemeral=False, **kw):
        self.sent.append(text)

    async def defer(self, **kw):
        pass

    async def send(self, text, ephemeral=False, **kw):
        self.sent.append(text)


def interaction(user, guild=None):
    r = Replies()
    return SimpleNamespace(user=user, guild_id=guild, response=r, followup=r)


def test_builds_only_go_to_allowed_accounts(tmp_path):
    from basebot.bot import resume_build, share_layout, start_build

    tried = []

    class Service(BuildService):
        def preflight(self):
            tried.append(self.name)
            raise BuildNotReady("stopped for the test")

    wl = Whitelist(None)
    wl.add(Grant("member", ALICE, "alt"))
    from basebot.bot import BaseBot
    main, alt = Service(out_root=tmp_path / "a", name="main"), Service(out_root=tmp_path / "b", name="alt")
    bot = BaseBot(None, None, BuildPool([main, alt]), whitelist=wl)

    one = Layout(buildings=[Building("gold_mine", 3, 3)])  # an empty layout is refused before any account
    asyncio.run(start_build(bot, interaction(member(ALICE)), one, "x"))
    assert tried == ["alt"]  # main was free too, but isn't hers
    assert alt.reserve()
    i = interaction(member(ALICE))
    bot.queue = None  # no queue: a busy bot turns the build away
    assert asyncio.run(start_build(bot, i, one, "x")) is False
    assert "busy" in i.response.sent[-1] and "account" not in i.response.sent[-1]  # no account names
    alt.release()

    i = interaction(member(ALICE))
    assert asyncio.run(resume_build(bot, i, "main")) is False
    assert i.response.sent == ["That isn't one of your builds."]
    i = interaction(member(ALICE))
    assert asyncio.run(share_layout(bot, i, save=True, service=main)) is False
    assert i.response.sent[-1].startswith("You can only save and share your own builds")  # none started
    i = interaction(member(BOB))
    assert asyncio.run(start_build(bot, i, Layout(), "x")) is False
    assert i.response.sent == ["You can't build bases yet: ask an admin for tokens."]


def test_whitelist_command(tmp_path):
    from basebot.bot import whitelist_change, whitelist_text

    bot, main, alt = bot_with(tmp_path, build_user_ids=frozenset({9}))
    assert "whitelist" in {c.name for c in bot.tree.get_commands()}

    def run(user, add=True, guild=HOME, **kw):
        return asyncio.run(whitelist_change(bot, interaction(user, guild), add, **kw))

    alice = SimpleNamespace(id=ALICE, mention=f"<@{ALICE}>")
    role = SimpleNamespace(id=BUILDERS, guild=SimpleNamespace(id=HOME))
    assert run(member(ALICE), member=alice) == "Only whitelist admins can change the whitelist."
    assert run(member(ADMIN)).startswith("Pick exactly one")
    assert run(member(ADMIN), member=alice, server="this").startswith("Pick exactly one")
    assert run(member(ADMIN), member=alice, account="nope") == "No account called 'nope'. Accounts: main, alt."
    assert "can now build on account **alt**" in run(member(ADMIN), member=alice, account="alt")
    assert "already" in run(member(ADMIN), member=alice, account="alt")
    assert "Everyone in it can now build on any account" in run(member(ADMIN), server="this")
    assert "`this` only works in a server" in run(member(ADMIN), guild=None, server="this")
    assert "isn't a server ID" in run(member(ADMIN), server="home")
    run(member(ADMIN), server=str(OTHER), account="main")
    run(member(ADMIN), role=role)
    assert {g.kind for g in bot.whitelist.grants} == {"member", "server", "role"}
    saved = json.loads((tmp_path / "wl.json").read_text())["grants"]
    assert {"kind": "role", "id": BUILDERS, "account": None, "guild": HOME} in saved

    text = whitelist_text(bot)
    assert f"<@{ADMIN}> (admin)" in text and "<@9>" in text
    assert f"member: <@{ALICE}> \N{RIGHTWARDS ARROW} alt" in text and f"server `{OTHER}`" in text

    assert "Removed" in run(member(ADMIN), add=False, server=str(HOME))
    assert "wasn't on the whitelist" in run(member(ADMIN), add=False, server=str(HOME))
    assert "Removed" in run(member(ADMIN), add=False, member=alice)
    assert not any(g.kind == "member" for g in bot.whitelist.grants)


def test_one_account_ignores_account_names(tmp_path):
    from basebot.bot import BaseBot, whitelist_change

    bot = BaseBot(None, None, BuildService(out_root=tmp_path), admin_ids=frozenset({ADMIN}), whitelist=Whitelist(None))
    alice = SimpleNamespace(id=ALICE, mention=f"<@{ALICE}>")
    text = asyncio.run(whitelist_change(bot, interaction(member(ADMIN)), True, member=alice, account="whatever"))
    assert "the bot's account" in text and bot.whitelist.grants == [Grant("member", ALICE)]
