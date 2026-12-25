"""``/help command``: a card with the details of one command, for whoever asks.

``/help`` on its own stays short (bot.help_embed); this is where the details live. Each topic
says who it's for, so people are only offered the commands they can use. Pure functions of a
``Viewer`` (what the bot has switched on, and what this person may do), so they can be tested
without Discord.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import discord

BRAND = discord.Colour.from_rgb(242, 211, 91)  # Mimikyu yellow (looks.BRAND)


@dataclass(frozen=True)
class Viewer:
    """What the bot has switched on, and what the person asking may do."""
    building: bool = False  # the bot builds on game accounts
    may_build: bool = False
    admin: bool = False  # a bot admin
    pays: bool = False  # uses tokens
    multi: bool = False  # several game accounts
    auto_share: bool = False
    shop: bool = False
    season_pass: bool = False
    buy_channel_id: int | None = None
    editor: bool = False  # an editor is set up (the Activity, or EDITOR_URL): scans get an Edit button
    editor_in_discord: bool = False  # the editor opens inside Discord (the Activity)
    free_scans: int = 0  # FREE_SCANS_PER_DAY: screenshot scans are free; this many a day without tokens
    try_channel_id: int | None = None  # where anyone may try a free scan
    referrals: int = 0  # tokens a referrer gets (0: no /refer)


@dataclass(frozen=True)
class Topic:
    key: str  # what to type after /help
    title: str  # the card's title: the command and its options
    summary: str  # one line, for the list of topics
    shown: Callable[[Viewer], bool]
    text: Callable[[Viewer], str]


def _building(v: Viewer) -> bool:
    return v.building


def _admin(v: Viewer) -> bool:
    return v.admin


def _scan(v: Viewer) -> str:
    return (
        "Give it **either**:\n"
        "\N{BULLET} a **screenshot** in `image` (PNG, JPG, WEBP), or a short **screen recording** of a replay "
        "(MP4, MOV, WEBM, up to 50 MB), **or**\n"
        "\N{BULLET} a **replay link** in `replay_link`: in the game, battle log, the share icon next to "
        "**Replay**, then **Share link**.\n"
        "You get a blueprint picture of the base back, and the screenshot with everything it read outlined: "
        "a building without an outline was missed.\n\n"
        "**Tips**\n"
        "\N{BULLET} Town Hall 19 bases only: the bot can't read or build other levels.\n"
        "\N{BULLET} Zoom all the way out with the whole base on screen.\n"
        "\N{BULLET} For a replay, the first few seconds before troops land are enough.\n"
        "\N{BULLET} `image2`–`image4`: close-ups of parts hidden behind tall buildings fill in what the first "
        "one missed.\n\n"
        "**Buttons under the blueprint** (only you, or an admin, can press them)\n"
        "\N{BULLET} **Rescan**: scan again, with the same files or clearer ones.\n"
        + (("\N{BULLET} **Edit**: opens the blueprint in the editor, right here in Discord. Drag pieces "
            "and walls where they should be, add or remove them, then press **Build it** there.\n")
           if v.editor_in_discord else
           ("\N{BULLET} **Edit**: open the blueprint in the editor in your browser to move, add or remove "
            "pieces, then **Copy code** and `/build code:`.\n") if v.editor else "")
        + "\N{BULLET} **layout.json**: every piece and its tile, to fix by hand and build with `/build`.\n"
        + ("\N{BULLET} **Build it**: build it in the game (see `/help build`).\n" if v.building else "")
        + ("\n**Check the card**: anything that can't be built as read is listed under **Fix before "
           "building**, buildings the scan didn't find under **Missing**, and pieces the scan wasn't sure of are outlined in yellow. Traps and Hidden "
           "Teslas can't be seen in a screenshot: a build puts them in free space.")
        + ("\nIf the base was built before, the card says **Already built** with its link, so you needn't "
           "build it again" + (" (and the scan is free)." if v.pays else ".") if v.building else "")
        + (("\n\n**Screenshot scans are free**: the token is taken when you press **Build it**. A replay link "
            "scan takes a token (it covers building it), given back if the replay can't be read." if v.free_scans
            else "\n\nA scan takes a token, which also covers building it. Rescans are free until it's built, "
            "and a scan that can't read the base gives the token back.") if v.pays else "")
        + (f"\n\n**No tokens yet?** You get {v.free_scans} free screenshot scan{'s' if v.free_scans != 1 else ''} a "
           "day to try it" + (f", in <#{v.try_channel_id}>" if v.try_channel_id else "")
           + ". Building what you scanned takes a token." if v.free_scans and v.shop and not v.pays else "")
    )


def _build(v: Viewer) -> str:
    done = ("When it's done you're pinged with the result picture and the **share link**: the bot saves "
            "and shares it by itself (see `/help share`)." if v.auto_share else
            "When it's done, check the result, then press **Save & share** for the link.")
    return (
        "**Build it** (under a scan), `/build code:` with a code from the editor, or `/build layout:` with a "
        "`layout.json` builds the base in the game for you. Town Hall 19 bases only.\n\n"
        "**How it goes**\n"
        "\N{BULLET} Walls go first, in straight runs; then the buildings; then traps and anything left in "
        "free space.\n"
        "\N{BULLET} A full base takes about 15 min. The progress card updates as it goes.\n"
        f"\N{BULLET} {done}\n"
        "\N{BULLET} The finished base is scanned again and checked against the blueprint. Pieces that missed "
        "their spot are listed on the result as **Place by hand**, with which way to move them (traps and "
        "Hidden Teslas aren't listed: where they go hardly matters).\n\n"
        "**Cancel build** on the progress card stops it after the piece being placed. Nothing is saved; "
        "`/resume` carries on from there.\n\n"
        "If the bot is busy, your build joins the queue and starts by itself; you're pinged."
        + (("\n\n**Build it** and `/build` take a token each (screenshot scans are free)." if v.free_scans else
            "\n\n`/build` from a code or layout.json takes a token; **Build it** under your scan is already paid for.")
           if v.pays else "")
    )


def _share(v: Viewer) -> str:
    auto = (
        "**After a build** the bot saves the base and posts its share link with the result, by itself.\n"
        "\N{BULLET} The game only saves once nothing is left in the tray. If something is, the bot puts the "
        "leftmost card down in free space and tries again (up to 6 times). What went down that way is "
        "listed on the result: move it where it belongs.\n"
        "\N{BULLET} If saving still fails, the result says why and has a **Save & share** button to try "
        "again once you've sorted it out in the game.\n\n"
    ) if v.auto_share else (
        "**Save & share** (under a finished build) saves the base and posts its share link. The game only "
        "saves once nothing is left in the tray.\n\n"
    )
    return (
        auto
        + "**/share** posts the link of your latest build again."
        + (" Bot admins: `account` picks which game account (default: the newest build)."
           if v.multi and v.admin else "")
        + "\n\nYou can only save and share your own builds. Saved links are remembered: scanning the same "
        "base later shows its link straight away."
    )


def _resume(v: Viewer) -> str:
    return (
        "Carries on with the last build if it stopped part way (cancelled, or an error) or left pieces it "
        "could still place. It picks up from what's already down, so nothing is built twice.\n\n"
        "If the game disconnects during a build, the bot reloads it and carries on by itself: no need to "
        "`/resume`."
        + ("\n\nBot admins: `account` picks which game account (default: the newest stopped build)."
           if v.multi and v.admin else "")
        + ("\n\n`/resume` is free." if v.pays else "")
    )


def _status(v: Viewer) -> str:
    return (
        "How long a new build would wait, and who's waiting in the queue, with rough start times."
        + (" Bot admins also see what each game account is doing." if v.admin else "") + "\n\n"
        "A build that has to wait joins the queue and starts by itself when the bot is free; you're "
        "pinged. **Leave queue** on the queue message takes you out"
        + (" and keeps your token." if v.pays else ".")
    )


def _accounts(v: Viewer) -> str:
    return (
        "The game accounts the bot builds on (one emulator each), and whether each one is free, building, "
        "offline or has the game closed.\n\n"
        "A new build goes to the first free account you may use. Saving, sharing and `/resume` happen on "
        "the account that built it; `/share` and `/resume` take an `account` to pick another.\n\n"
        "If a share fails, that account is taken out of use (nothing more is built, shared or opened on it) and "
        "the bot's owner gets a DM with the channel, the emulator and what went wrong; it's logged in "
        "`data/emulator_issues/`. Fix it, then `/fixed account` puts it back."
    )


def _tokens(v: Viewer) -> str:
    if v.free_scans:
        text = (
            "**One token = one base built.**\n"
            "\N{BULLET} Screenshot scans and rescans are free: **Build it** takes the token.\n"
            "\N{BULLET} A replay link scan takes a token, which also covers building it.\n"
            "\N{BULLET} `/build` from a code or layout.json takes a token.\n"
            "\N{BULLET} `/resume` and sharing are free.\n"
            "\N{BULLET} A build that fails before placing anything gives the token back.\n\n"
            "`/tokens balance` shows how many you have."
        )
    else:
        text = (
            "**One token = one `/scan` + one Build it of that scan.**\n"
            "\N{BULLET} Rescans are free until the scan is built.\n"
            "\N{BULLET} If you never build a scan, your next `/scan` reuses its token.\n"
            "\N{BULLET} `/build` from a layout.json takes a token.\n"
            "\N{BULLET} `/resume` and sharing are free.\n"
            "\N{BULLET} A scan that can't read the base, or a build that can't start, gives the token back.\n\n"
            "`/tokens balance` shows how many you have."
        )
    if v.shop:
        text += " Buy more" + (f" in <#{v.buy_channel_id}>." if v.buy_channel_id else " from the shop.")
    if v.admin:
        text += ("\n\n**Admins**: `/tokens give`, `take`, `set` and `remove` change a member's tokens; "
                 "`/tokens list` shows everyone's; `/tokens balance member` shows someone else's.")
    return text


def _buy(v: Viewer) -> str:
    return (
        "The shop is the message" + (f" in <#{v.buy_channel_id}>" if v.buy_channel_id else " in the buy channel")
        + ": pick a pack of tokens" + (" or a season pass" if v.season_pass else "")
        + " and pay on Stripe's checkout page. What you bought arrives within seconds of paying, with a "
        "private channel of your own to use the bot in."
        + ("\n\n`/season status` says when the season, and every season pass, ends." if v.season_pass else "")
        + "\n\nIn your own channel, the **Top up** buttons buy more right there, and you get a reminder "
        "when you're down to your last token."
        + (f"\n\n**Try before you buy**: {v.free_scans} free screenshot scan{'s' if v.free_scans != 1 else ''} a "
           "day" + (f" in <#{v.try_channel_id}>" if v.try_channel_id else "") + ", to see the blueprint first."
           if v.free_scans else "")
        + (f"\n\n**Referrals**: someone sent you? `/refer member` before your first purchase, and they get "
           f"{v.referrals} free token{'s' if v.referrals != 1 else ''} when you buy. Bring friends yourself the same "
           "way." if v.referrals else "")
        + "\n\n**Sold out?** Only so many members can have tokens at once. When it's full, press **Join Waitlist** "
        "(or `/waitlist join`): when a spot opens, the whole waitlist is told at once and the first to buy gets it. "
        "`/spots status` shows how many are free; `/waitlist leave` takes you off."
        + ("\n\n**Admins**: `/spots limit number` caps how many members have tokens at once (0: no limit); "
           "`/spots notify` picks how the waitlist is told (role ping or DMs). "
           "`/refund member` refunds the unused part of their latest purchase"
           + ("; `/season end` and `/season auto` set when the season ends." if v.season_pass else ".")
           if v.admin else "")
    )


def _generate(v: Viewer) -> str:
    return (
        "Makes a new version of a saved Town Hall 19 base: the walls and the Town Hall stay, and about 24 other "
        "buildings trade places, so an attack planned on the original doesn't fit. It never scores lower than the "
        "original on the bot's own estimate of its defences.\n"
        "\N{BULLET} `base`: pick one of the bases built for you, or type any saved base's number. Leave it out and "
        "the bot picks one.\n"
        "\N{BULLET} `seed`: the same base and `seed` make the same tweak again.\n\n"
        "The blueprint shows what moved, outlined in pink."
        + (" Like it? Press **Build it** (see `/help build`)." if v.building else "")
        + ("\n\nEach `/generate` takes a token, which also covers building that base." if v.pays else "")
        + ("\n\n**Bot admins**: `style` makes a completely new base instead, for free. **On a saved base's spots** "
           "keeps a saved base's walls, turned or mirrored, and rearranges every building. **In rings** makes a new "
           "ring-shaped wall plan." if v.admin else "")
    )


def _bases(v: Viewer) -> str:
    text = ("The library of saved bases, with their links. Every build that's saved and shared adds to it, and "
            "scans of a base in it show its link instead of building it again.\n"
            "\N{BULLET} `/bases`: browse them, with pictures and numbers; pick one to see it full size and open "
            "its layout link in the game. Free, even with no tokens left.\n"
            "\N{BULLET} It opens on your Town Hall level if you've set one (`/townhall`); `th` picks another "
            "level, `every:True` shows them all.")
    if v.admin:
        text += ("\n\N{BULLET} `/addbase links`: add bases from layout links (up to several at once); the bot "
                 "opens each one in the game and screenshots it, or give your own `screenshot` for a single link.\n"
                 "\N{BULLET} `/removebase number`: take one out (the # on its page in `/bases`).")
    return text


def _mybases(v: Viewer) -> str:
    return (
        "Every base the bot has built for you, newest first, with its link and how the build went. It's kept "
        "even after your channel closes, so your links are never lost.\n\n"
        "Under a finished build, **Share card** makes a picture of it (with how long it took and how much "
        "landed on target) to post in clan chat or anywhere else."
    )


def _townhall(v: Viewer) -> str:
    return (
        "Tell the bot your Town Hall level and `/bases` opens on bases for it.\n"
        "\N{BULLET} `/townhall level:16`: set it (`/bases every:True` still shows every level).\n"
        "\N{BULLET} `/townhall alerts:True`: a DM when a new base for your level is added to the library.\n"
        "\N{BULLET} `/townhall clear:True`: forget it.\n"
        "\N{BULLET} `/townhall` on its own: what's set."
    )


def _refer(v: Viewer) -> str:
    return (
        f"Someone told you about the bot? Before your first purchase, `/refer member` names them, and when you "
        f"buy they get {v.referrals} free token{'s' if v.referrals != 1 else ''}. It works the other way too: "
        "bring a friend, and when they `/refer` you and buy, the tokens are yours. `/mybases` shows how many "
        "you've brought in."
    )


def _report(v: Viewer) -> str:
    return (
        "Something broken, or not how it should be? `/report problem` sends it to the bot's owner, from any "
        "channel. Say what you were doing and what happened; a `screenshot` helps."
        + ("\n\n**Admins**: `/issues` shows the open reports and the errors the bot logged, with a file of the "
           "details; `/issues done:number` closes a report." if v.admin else "")
    )


def _whitelist(v: Viewer) -> str:
    return (
        "Who may build, besides people with tokens.\n"
        "\N{BULLET} `/whitelist add` / `remove`: a `member`, a `role` or a whole `server`, optionally only on "
        "one `account`.\n"
        "\N{BULLET} `/whitelist list`: everyone on it, and where."
    )


def _updates(v: Viewer) -> str:
    return (
        "Where this server gets news about the bot (server admins with Manage Server).\n"
        "\N{BULLET} `/updates channel`: post it in this channel, or the one you pick.\n"
        "\N{BULLET} `/updates off`: stop it here.\n"
        "\N{BULLET} `/updates status`: where it goes now."
        + ("\n\n**Bot admins**: `/announce` sends an update to every server; `/servers` lists them."
           if v.admin else "")
    )


def _admin_commands(v: Viewer) -> str:
    """Every bot-admin command in one card (``/help admin``)."""
    lines = [
        "**Tokens**",
        "\N{BULLET} `/tokens give member amount`: add tokens (one = one scan + its build)",
        "\N{BULLET} `/tokens take member amount`: take some away",
        "\N{BULLET} `/tokens set member amount`: set their number of tokens",
        "\N{BULLET} `/tokens remove member`: take all their tokens, and the access that came with them",
        "\N{BULLET} `/tokens list`: everyone's tokens · `/tokens balance member`: one person's",
        "",
        "**Who may build** (free, without tokens)",
        "\N{BULLET} `/whitelist add` / `remove`: a `member`, `role` or `server`"
        + (", optionally on one `account`" if v.multi else ""),
        "\N{BULLET} `/whitelist list`: who's on it",
        "",
        "**Bases**",
        "\N{BULLET} `/generate style:`: a completely new TH19 base (without `style`: a tweak of a saved one, for everyone)",
        "\N{BULLET} `/bases`, `/addbase links`, `/removebase number`: the saved bases",
    ]
    if v.building:
        lines += ["", "**The game accounts**",
                  "\N{BULLET} `/accounts`: what each game account is doing"
                  + ("; `/share` and `/resume` take an `account`" if v.multi else ""),
                  "\N{BULLET} `/status` also shows each account to admins",
                  "\N{BULLET} `/fixed account`: put an account back in use after a failed share took it out "
                  "(you get a DM with the channel, the emulator and what went wrong)"]
    if v.shop:
        lines += ["", "**Shop**", "\N{BULLET} `/refund member`: refund the unused part of their latest purchase",
                  "\N{BULLET} `/spots limit number`: most members with tokens at once (0: no limit); "
                  "`/spots notify role|dm`: how the waitlist hears a spot opened; `/spots status`: who's waiting"]
        if v.season_pass:
            lines.append("\N{BULLET} `/season end date` / `/season auto`: when the season (and its passes) ends")
    lines += ["", "**The bot**",
              "\N{BULLET} `/stats [days]`: how builds have gone (times, accuracy, what's missed)",
              "\N{BULLET} `/dashboard`: scans, builds, shared bases and members over time, as a picture and a page to open",
              "\N{BULLET} `/issues [days]`: members' reports and the errors the bot logged; `done` closes a report",
              "\N{BULLET} `/servers`: the servers it's in · `/announce`: send an update to all of them",
              "\N{BULLET} Admin commands are hidden from the `/` menu of members without Administrator; "
              "the bot DMs you if a game account goes offline"]
    return "\n".join(lines)


TOPICS: list[Topic] = [
    Topic("scan", "\N{TRIANGULAR RULER} /scan `image` or `replay_link` `[title]`",
          "scan a base from a screenshot or a replay link", lambda v: True, _scan),
    Topic("build", "\N{HAMMER} Build it · /build `code` or `layout` `[title]`",
          "build a base in the game", _building, _build),
    Topic("share", "\N{LINK SYMBOL} Sharing · /share",
          "how a build gets saved and its link posted", _building, _share),
    Topic("resume", "\N{BLACK RIGHT-POINTING TRIANGLE} /resume",
          "carry on with a build that stopped", _building, _resume),
    Topic("status", "\N{BAR CHART} /status", "the queue and how long builds will wait", _building, _status),
    Topic("admin", "\N{CROWN} Bot admin commands", "everything only bot admins can do", _admin, _admin_commands),
    Topic("accounts", "\N{VIDEO GAME} /accounts (admins)", "the game accounts and what each is doing",
          lambda v: v.building and v.multi and v.admin, _accounts),
    Topic("tokens", "\N{ADMISSION TICKETS} Tokens · /tokens balance", "what a token buys",
          lambda v: v.pays or v.admin, _tokens),
    Topic("shop", "\N{SHOPPING TROLLEY} Buying tokens", "buy tokens", lambda v: v.shop, _buy),
    Topic("generate", "\N{GAME DIE} /generate `[base]` `[title]` `[seed]`",
          "a tweaked version of a saved base", _building, _generate),
    Topic("bases", "\N{BOOKS} /bases `[th]` `[every]`", "browse the saved bases and their links", lambda v: True,
          _bases),
    Topic("mybases", "\N{GHOST} /mybases", "every base built for you, and the share card", _building, _mybases),
    Topic("townhall", "\N{CROWN} /townhall `[level]` `[alerts]`", "your Town Hall: bases for it, and alerts",
          lambda v: True, _townhall),
    Topic("refer", "\N{WRAPPED PRESENT} /refer `member`", "free tokens for bringing friends",
          lambda v: v.shop and v.referrals > 0, _refer),
    Topic("report", "\N{MEMO} /report `problem` `[screenshot]`", "tell the bot's owner about a problem",
          lambda v: True, _report),
    Topic("whitelist", "\N{SCROLL} /whitelist add · remove · list (admins)", "who may build", _admin,
          _whitelist),
    Topic("updates", "\N{CHEERING MEGAPHONE} /updates channel · off · status", "bot news in your server",
          lambda v: True, _updates),
]
# Other names people might type for a topic.
ALIASES = {"build it": "build", "cancel": "build", "save": "share", "save & share": "share", "link": "share",
           "queue": "status", "token": "tokens", "buy": "shop", "season": "shop", "refund": "shop",
           "waitlist": "shop", "spots": "shop", "replay": "scan", "free": "scan", "try": "scan",
           "tweak": "generate", "history": "mybases", "share card": "mybases", "card": "mybases", "th": "townhall", "alerts": "townhall",
           "referral": "refer", "invite": "refer",
           "addbase": "bases", "removebase": "bases", "library": "bases", "announce": "updates",
           "servers": "updates",
           "issue": "report", "issues": "report", "bug": "report", "problem": "report",
           "admins": "admin", "give": "admin", "take": "admin"}


def topics_for(v: Viewer) -> list[Topic]:
    """The topics this person is offered."""
    return [t for t in TOPICS if t.shown(v)]


def find(key: str) -> Topic | None:
    key = key.strip().lower().lstrip("/")
    key = ALIASES.get(key, key)
    return next((t for t in TOPICS if t.key == key), None)


def topic_embed(v: Viewer, key: str) -> discord.Embed:
    """The card for ``/help key``; an unknown or not-allowed one lists what there is."""
    t = find(key)
    if t is None or not t.shown(v):
        why = f"There's no help for `{key.strip()[:40]}`."
        e = discord.Embed(title="\N{BLACK QUESTION MARK ORNAMENT} Help", colour=BRAND,
                          description=why + " Try one of these:\n" + topic_list(v))
        return e
    e = discord.Embed(title=t.title, colour=BRAND, description=t.text(v)[:4096])
    e.set_footer(text="/help on its own for everything at a glance")
    return e


def topic_list(v: Viewer) -> str:
    return "\n".join(f"`/help {t.key}`: {t.summary}" for t in topics_for(v))
