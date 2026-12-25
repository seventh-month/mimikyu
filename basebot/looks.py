"""How the bot's Discord messages look: embeds (cards with a colour bar, fields and a picture)
for scans, a build's live progress, its result, saved links and the accounts list.

Pure functions from data to ``discord.Embed``, so they can be tested without Discord.
"""

from __future__ import annotations

import time
from collections import Counter

import discord

from .build_queue import FILL_MINUTES, FILL_PIECES, SECONDS_PER_PIECE
from .catalogue import get_type
from .checks import FULL_BUILDINGS, MANY_MISSING, buildings_in, missing, problems, tally, unplanned, warnings
from .layout import Layout
from .render import unsure
from . import voice

# One colour per kind of message, so a channel reads at a glance.
# Mimikyu's palette: costume yellow, cheek pink, warm greens and reds, brown-grey.
BRAND = discord.Colour.from_rgb(242, 211, 91)  # Mimikyu yellow: help, shop and other bot cards
SCAN = BRAND  # a blueprint
WORKING = discord.Colour.from_rgb(232, 135, 125)  # cheek pink: building now
GOOD = discord.Colour.from_rgb(156, 201, 122)  # green: built, little or nothing left to do
CHECK = discord.Colour.from_rgb(240, 160, 75)  # orange: built, a fair bit to fix by hand
BAD = discord.Colour.from_rgb(229, 86, 75)  # red: failed
QUIET = discord.Colour.from_rgb(140, 127, 112)  # brown-grey: cancelled

# A build left with at most this many pieces to place by hand counts as a clean result.
CLEAN = 5

STAGES = {
    "buildings": "\N{HOUSE BUILDING} Buildings",
    "walls": "\N{BRICK} Walls",
    "fill": "\N{BOMB} Traps & leftovers",
}

# Catalogue categories, grouped and named the way a player thinks of them.
GROUPS = [
    ("\N{CROWN} Town Hall", {"townhall"}),
    ("\N{SHIELD} Defences", {"defense"}),
    ("\N{BRICK} Walls", {"wall"}),
    ("\N{MONEY BAG} Resources", {"resource"}),
    ("\N{CROSSED SWORDS} Army", {"army"}),
    ("\N{HAMMER AND WRENCH} Builders", {"builder"}),
    ("\N{BOMB} Traps", {"trap"}),
]


TITLE_MAX = 256  # Discord refuses an embed with a longer title


def fit(title: str) -> str:
    """An embed title cut to what Discord takes."""
    return title if len(title) <= TITLE_MAX else title[:TITLE_MAX - 1].rstrip("\\ ") + "\N{HORIZONTAL ELLIPSIS}"


def bar(fraction: float, width: int = 14) -> str:
    """A text progress bar, e.g. ``▰▰▰▰▱▱▱▱``."""
    fraction = min(1.0, max(0.0, fraction))
    full = width if fraction == 1 else min(width - 1, round(fraction * width))  # full only when it's done
    return "▰" * full + "▱" * (width - full)


def percent(good: int, total: int) -> int:
    """Whole percent; 100 only when it's all of them (446 of 447 is 99%)."""
    return 100 if good >= total else min(99, round(100 * good / total))


def minutes(seconds: float) -> str:
    m = max(0, round(seconds / 60))
    return "under a minute" if m == 0 else f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def _clip(text: str, limit: int = 1024) -> str:
    """Field values are capped at 1024 characters by Discord."""
    return text if len(text) <= limit else text[: limit - 2].rstrip() + " …"


def _names(counts: Counter, limit: int = 12) -> str:
    """``Wall ×11 · Hero Hall · …``, biggest first."""
    parts = [f"{k} ×{n}" if n > 1 else k for k, n in counts.most_common()]
    more = len(parts) - limit
    return " · ".join(parts[:limit]) + (f" · and {more} more" if more > 0 else "")


def _pieces(counts: Counter, limit: int = 12) -> str:
    """Building names from a count by type, walls left out (``tally`` counts those)."""
    return _names(Counter({get_type(k).name: n for k, n in counts.items() if k != "wall"}), limit)


# ---- /scan ----------------------------------------------------------------

def _missing_text(gone: Counter, can_build: bool, editor: bool) -> str:
    """What a full base has and the scan didn't find, and what to do about it."""
    n = buildings_in(gone)
    other = " Not a Town Hall 19 base? The bot can't build it." if n and can_build else ""
    if n > MANY_MISSING:  # not a few misses: another Town Hall level, or half a base
        return (f"Only **{FULL_BUILDINGS - n}** of a full Town Hall 19 base's {FULL_BUILDINGS} buildings were found. "
                "The bot only builds Town Hall 19 bases: check that this is one, and that all of it is in the picture.")
    return ((f"**{_pieces(gone)}**\n" if n else "")
            + "A full Town Hall 19 base has these too, but the scan didn't find them. "
            + ("Built as it is, they'd go in free space. " if can_build else "")
            + ("Press **Edit** to add them, or **Rescan** with a clearer screenshot." if editor else
               "**Rescan** with a clearer screenshot, or add close-ups (up to 4).") + other)


def scan_embed(layout: Layout, title: str, notes: list[str] | None = None, can_build: bool = False,
               image: str = "blueprint.png", saved=None, editor: bool = False, pick=None) -> discord.Embed:
    """``saved``: a layout built and saved before that matches this scan (``library.Saved``).
    Also flags what to check before building: pieces that can't go down as read (checks.py),
    buildings the scan missed, odd counts, and pieces it wasn't sure of (dashed on the blueprint). ``editor``: the
    browser editor is set up (the Edit button)."""
    counts = Counter(get_type(b.type).category for b in layout.buildings)
    has_th = counts.get("townhall", 0) > 0
    e = discord.Embed(
        title=fit(f"\N{TRIANGULAR RULER} {title or 'Blueprint'}"),
        colour=SCAN,
        description=f"*{voice.scanned(pick)}* Read **{len(layout.buildings)}** buildings and walls."
        + ("" if has_th else "\n\N{WARNING SIGN} **No Town Hall found**: check the blueprint."),
    )
    for name, cats in GROUPS:
        n = sum(counts.get(c, 0) for c in cats)
        if n or cats == {"townhall"}:
            e.add_field(name=name, value=f"**{n}**" if n else "none", inline=True)
    if saved is not None:  # the answer they came for: first, before the counts
        e.description = (f"\N{LINK SYMBOL} **Already built!** [Open it in Clash of Clans]({saved.link}) "
                         f"({round(saved.score * 100)}% match, built <t:{int(saved.saved_at)}:R>)\n`{saved.link}`\n\n"
                         + e.description)
    fix = problems(layout)
    if fix:
        e.colour = CHECK
        e.add_field(name=f"\N{WARNING SIGN} Fix before building ({len(fix)})", inline=False, value=_clip(
            "\n".join(f"\N{BULLET} {p}" for p in fix)
            + ("\nPress **Edit** to fix it, or **Rescan**." if editor else "\nFix the **layout.json**, or **Rescan**.")))
    gone = missing(layout)
    if gone:
        if buildings_in(gone):
            e.colour = CHECK
        e.add_field(name=f"\N{JIGSAW PUZZLE PIECE} Missing ({tally(gone)})", inline=False,
                    value=_clip(_missing_text(gone, can_build, editor)))
    odd = warnings(layout)
    if odd:
        e.add_field(name="\N{LEFT-POINTING MAGNIFYING GLASS} Worth a look", inline=False,
                    value=_clip(" · ".join(odd)))
    doubtful = [b for b in layout.buildings if unsure(b)]
    if doubtful:
        e.add_field(name=f"\N{BLACK QUESTION MARK ORNAMENT} Unsure ({len(doubtful)})", inline=False, value=_clip(
            "Outlined in yellow: "
            + _names(Counter(get_type(b.type).name for b in doubtful), limit=6)))
    if notes:
        e.add_field(name="\N{FRAME WITH PICTURE} Screenshots", value=_clip("\n".join(notes)), inline=False)
    e.set_image(url=f"attachment://{image}")
    tip = ("Traps and Hidden Teslas can't be seen in a screenshot: a build puts them in free space. "
           + ("Something misread? Edit it, or Rescan." if editor else
              "Something misread? Rescan with a clearer screenshot, or add close-ups (up to 4)."))
    if saved is not None:
        e.set_footer(text="No need to build it: use the saved link. " + tip)
    else:
        first = "Add what's missing" if 0 < buildings_in(gone) <= MANY_MISSING else "Check it"
        e.set_footer(text=(f"{first}, then press Build it. " if can_build else "") + tip)
    return e


def outlines_embed(image: str, colour: discord.Colour = SCAN) -> discord.Embed:
    """Under the scan card: the screenshot with what the scan read outlined on it (shots.scan_picture)."""
    e = discord.Embed(
        title="\N{LEFT-POINTING MAGNIFYING GLASS} What it read, on the screenshot", colour=colour,
        description="Everything with an outline was read. **No outline: it was missed.** Yellow: it wasn't sure.")
    e.set_image(url=f"attachment://{image}")
    return e


def targets_embed(steps, image: str, rechecked: bool = False) -> discord.Embed:
    """Under the result card: the finished base with where each piece belongs (shots.targets_picture).
    ``rechecked``: the finished base was scanned again to check it (recheck.py)."""
    off = sum(1 for s in steps if s.status not in ("placed", "corrected"))
    doubt = any(s.status == "misplaced" and not s.sure for s in steps)
    e = discord.Embed(
        title="\N{DIRECT HIT} Where each piece belongs", colour=CHECK if off else GOOD,
        description=(f"**{off}** {'may have ' if doubt else ''}missed {'its' if off == 1 else 'their'} spot: outlined in red where "
                     f"{'it belongs' if off == 1 else 'they belong'}." if off else
                     "Every piece on the blueprint is on its spot.")
        + ("\nI scanned the finished base again to check." if rechecked else ""))
    e.set_image(url=f"attachment://{image}")
    return e


def error_embed(title: str, text: str) -> discord.Embed:
    return discord.Embed(title=f"\N{CROSS MARK} {title}", description=text, colour=BAD)


# ---- a build in progress --------------------------------------------------

def eta_seconds(p, now: float | None = None) -> float | None:
    """Rough time left: the pace so far over what's left of the layout, plus the fill. None until
    a few pieces are down."""
    now = time.time() if now is None else now
    if p.stage == "fill":
        return FILL_MINUTES * 60 * max(0.1, 1 - p.filled / FILL_PIECES)
    if not p.total or p.done < 5:
        return None
    # Walls go first and quickest, so their pace says too little about the buildings to come: never
    # reckon with less than a usual build's. (Six real builds: typically 1 min out, not 2.)
    pace = max(SECONDS_PER_PIECE, (now - p.started) / p.done)
    return (p.total - p.done) * pace + FILL_MINUTES * 60


def done_share(p) -> float:
    """How much of the whole build is done (0 to 1), by the time it takes: the layout, then the
    fill. Never quite 1: the bar once sat at 100% for the minutes the fill takes."""
    if not p.total:
        return 0.0
    layout, fill = p.total * SECONDS_PER_PIECE, FILL_MINUTES * 60
    done = layout * min(1.0, p.done / p.total)
    if p.stage == "fill":
        done = layout + fill * min(1.0, p.filled / FILL_PIECES)
    return min(0.99, done / (layout + fill))


def progress_embed(title: str, p, who: discord.abc.User | None = None, account: str = "",
                   gif: str | None = None, what: str = "", now: float | None = None) -> discord.Embed:
    """The live status card of a build (``p``: remote_build.Progress, or None before it starts)."""
    now = time.time() if now is None else now
    e = discord.Embed(title=fit(f"\N{HAMMER} Building {title}"), colour=WORKING)
    if p is None or not p.total:
        e.description = f"{bar(0)}  **0%**\nGetting the game ready…" + (f"\n{what}" if what else "")
    else:
        frac = done_share(p)
        e.description = f"{bar(frac)}  **{round(100 * frac)}%**\n**{p.done}** of {p.total} pieces placed"
        if p.stage == "fill":
            e.description += f"\nNow filling free space: **{p.filled}** traps and leftovers down"
        e.add_field(name="\N{WHITE HEAVY CHECK MARK} On target", value=f"**{p.placed}**", inline=True)
        e.add_field(name="\N{WARNING SIGN} To check", value=f"**{p.problems}**", inline=True)
        e.add_field(name="\N{CONSTRUCTION SIGN} Stage", value=STAGES.get(p.stage, p.stage), inline=True)
        e.add_field(name="\N{STOPWATCH} Elapsed", value=minutes(now - p.started), inline=True)
        left = eta_seconds(p, now)
        e.add_field(name="\N{HOURGLASS WITH FLOWING SAND} Left",
                    value="working it out…" if left is None else
                    minutes(left) if left < 30 else f"about {minutes(left)}", inline=True)
    if who is not None:
        e.set_author(name=f"for {getattr(who, 'display_name', None) or who.name}",
                     icon_url=getattr(getattr(who, "display_avatar", None), "url", None))
    e.set_footer(text=(f"Account {account} · " if account else "") + "Updates as it goes · you're pinged when it's done")
    if gif:
        e.set_image(url=gif)
    return e


def stopped_embed(title: str, text: str, cancelled: bool = True) -> discord.Embed:
    head = "\N{OCTAGONAL SIGN} Cancelled" if cancelled else "\N{CROSS MARK} Stopped"
    return discord.Embed(title=fit(f"{head}: {title}"), description=text, colour=QUIET if cancelled else BAD)


# ---- a finished build -----------------------------------------------------

def _item_name(line: str) -> str:
    """"Wall at (3, 4): refused" -> "Wall"; "Hero Hall (meant for (1, 2)): …" -> "Hero Hall"."""
    return line.split(" at (")[0].split(" (meant for")[0].strip()


# Up to this many pieces to place by hand are listed one by one, with their spots.
SPOTS_SHOWN = 6


def result_embed(title: str, outcome, account: str = "", image: str = "result.jpg",
                 link: str | None = None, leftovers: list[str] | None = None, share_error: str | None = None,
                 auto: bool = False, pick=None, admin: bool = False) -> discord.Embed:
    """The card under a finished build: how it went, what's left to do by hand, and the
    screenshot with the planned outlines. With ``auto`` the bot saved and shared it straight
    after the build: ``link`` is the share link, or ``share_error`` says why there isn't one;
    ``leftovers`` names what it put down in free space to make the game save. Pieces the
    blueprint didn't have count as off target: they're in free space, not where they belong.
    ``admin``: it's a bot admin's build, so it may say what to do about the bot itself."""
    steps = outcome.report.steps
    counts = outcome.report.counts()
    good = counts.get("placed", 0) + counts.get("corrected", 0)
    left = list(outcome.left_by_hand)
    leftovers = list(leftovers or [])
    unknown = getattr(outcome, "unrecognised", 0)
    extra = unplanned(getattr(outcome, "layout", None), steps, outcome.filled, leftovers)
    n_extra = sum(extra.values())
    clean = len(left) + n_extra <= CLEAN and not (unknown and not leftovers) and not share_error
    e = discord.Embed(title=fit(f"\N{WHITE HEAVY CHECK MARK} Built {title}"), colour=GOOD if clean else CHECK)
    if steps:
        total = len(steps) + n_extra
        e.description = (f"{bar(good / total)}  **{percent(good, total)}%**\n**{good}** of {total} on target "
                         f"in **{minutes(outcome.minutes * 60)}**")
    else:
        e.description = f"Finished the layout in **{minutes(outcome.minutes * 60)}**."
    if link:
        e.description += (f"\n\n*{voice.built(pick, bool(left or extra))}*\n\N{LINK SYMBOL} **[Open it in Clash of Clans]({link})**\n`{link}`"
                          "\n**Share card** below makes a picture of it to post anywhere.")
    if share_error:
        e.add_field(name="\N{WARNING SIGN} Not saved yet", inline=False, value=_clip(
            f"{share_error}\nSort that out in the game, then press **Save & share** below."))
    if extra:
        names = _pieces(extra)
        e.add_field(name=f"\N{JIGSAW PUZZLE PIECE} Not on the blueprint ({tally(extra)})", inline=False, value=_clip(
            (f"**{names}**\n" if names else "")
            + "The blueprint didn't have them, so they went in free space: move them where they belong."))
    if left and len(left) <= SPOTS_SHOWN:
        e.add_field(name=f"\N{HAMMER AND WRENCH} Place by hand ({len(left)})",
                    value=_clip("\n".join(f"\N{BULLET} {s}" for s in left)), inline=False)
    elif left:
        e.add_field(name=f"\N{HAMMER AND WRENCH} Place by hand ({len(left)})",
                    value=_clip(_names(Counter(_item_name(s) for s in left))
                                + "\nSpots and reasons are in summary.txt."), inline=False)
    elif not extra:
        e.add_field(name="\N{HAMMER AND WRENCH} Place by hand", value="Nothing \N{PARTY POPPER}", inline=False)
    if leftovers:
        e.add_field(name=f"\N{INBOX TRAY} Put down so the game would save ({len(leftovers)})", inline=False,
                    value=_clip(_names(Counter(leftovers), limit=8)
                                + "\nThey went in free space: move them where they belong."))
    flagged = sum(1 for s in steps if s.status == "misplaced" and not s.sure)
    if flagged:
        e.add_field(name=f"\N{LEFT-POINTING MAGNIFYING GLASS} Worth a look ({flagged})",
                    value="May be a tile off (often just hard to read in a crowded spot): compare with the "
                          "red outlines on the second picture.", inline=False)
    # Everything else in free space: traps mostly. What the blueprint didn't have is listed above.
    put = Counter(f.type for f in (outcome.filled or []) if f.status in ("placed", "misplaced")) - extra
    if put:
        traps = Counter({get_type(k).name: n for k, n in put.items() if get_type(k).category == "trap"})
        rest = Counter({get_type(k).name: n for k, n in put.items()}) - traps  # first: it matters more where they are
        e.add_field(name=f"\N{PACKAGE} Put in free space ({sum(put.values())})", inline=False,
                    value=_clip(" · ".join(_names(c, limit=8) for c in (rest, traps) if c)))
    if unknown:
        what = ("They went down in free space so the layout would save." if leftovers
                else "Place them by hand.")
        e.add_field(name=f"\N{BLACK QUESTION MARK ORNAMENT} Not recognised ({unknown})",
                    value=f"{unknown} kind{'s' if unknown > 1 else ''} of card left in the tray: the picture "
                          f"probably changed (an upgrade or a new look). {what}"
                          + (" Label the new pictures (`autobuild calibrate`) so the next build places them."
                             if admin else ""), inline=False)
    stuck = Counter(get_type(f.type).name for f in (outcome.filled or []) if f.status == "not_found")
    if stuck:
        e.add_field(name="\N{NO ENTRY SIGN} No room left for", value=_clip(_names(stuck)), inline=False)
    e.set_image(url=f"attachment://{image}")
    where = f"Account {account} · " if account else ""
    if link:
        e.set_footer(text=where + "Saved and shared")
    elif auto:
        e.set_footer(text=where + "Not saved yet")
    else:
        e.set_footer(text=where + "Not saved yet: check it in the game, then press Save & share")
    return e


def sharing_embed(title: str, built_minutes: float) -> discord.Embed:
    """The status card between the build finishing and its share link coming back."""
    return discord.Embed(title=fit(f"\N{LINK SYMBOL} Saving & sharing {title}"), colour=WORKING, description=(
        f"Built in {minutes(built_minutes * 60)}. Saving it in the game and getting its share link…\n"
        "If something's still in the tray, it goes down in free space first."))


def link_embed(link: str, where: str, saved: bool, leftovers: list[str] | None = None) -> discord.Embed:
    e = discord.Embed(title="\N{LINK SYMBOL} " + ("Layout saved and shared" if saved else "Layout link"),
                      colour=GOOD, description=f"[Open the layout in Clash of Clans]({link})\n`{link}`")
    if leftovers:
        e.add_field(name=f"\N{INBOX TRAY} Put down so the game would save ({len(leftovers)})", inline=False,
                    value=_clip(_names(Counter(leftovers), limit=8)
                                + "\nThey went in free space: move them where they belong."))
    e.set_footer(text=where)
    return e


# ---- /accounts ------------------------------------------------------------

def accounts_embed(rows: list[tuple[str, str, object]]) -> discord.Embed:
    """``rows``: (name, state, detail): state free | building (detail: its progress) | busy |
    offline | no_game | blocked | issue (detail: why)."""
    e = discord.Embed(title="\N{VIDEO GAME} Accounts", colour=SCAN)
    for name, state, p in rows:
        if state == "building" and p is not None and getattr(p, "total", 0):
            frac = done_share(p)
            value = f"\N{HAMMER} Building\n{bar(frac, 10)} {round(100 * frac)}%"
        elif state == "building":
            value = "\N{HAMMER} Building\ngetting ready…"
        elif state == "busy":
            value = "\N{LARGE YELLOW CIRCLE} Busy\nsetting up, saving or sharing"
        elif state == "offline":
            value = f"\N{LARGE RED CIRCLE} Offline\n{p or 'the emulator is off'}"
        elif state == "no_game":
            value = f"\N{LARGE ORANGE CIRCLE} Game closed\n{p or 'open Clash of Clans on it'}"
        elif state == "blocked":
            value = f"\N{LARGE ORANGE CIRCLE} Stuck on a popup\n{p or 'look at the emulator'}"
        elif state == "issue":
            value = _clip(f"\N{NO ENTRY} Out of use (failed share)\n{p or 'see the DM'}\n`/fixed` puts it back")
        else:
            value = "\N{LARGE GREEN CIRCLE} Free"
        e.add_field(name=name, value=value, inline=True)
    return e


# ---- /status: every emulator and the queue ---------------------------------

def _about(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    return "now" if seconds < 30 else f"~{minutes(seconds)}"


def status_embed(accounts: list[tuple], queue: list[tuple], more: int = 0, show_accounts: bool = True) -> discord.Embed:
    """What each emulator is doing, how long until it's free, and who's waiting. Without
    ``show_accounts`` (members) just the wait and the queue: nothing about accounts or emulators.

    ``accounts``: (name, state, progress, free_in, wait) per account: state as for
    ``accounts_embed``; progress a remote_build.Progress while building; free_in seconds until
    its current job is done (0: free, None: can't build); wait seconds a new build would wait
    for it once the queue ahead has gone through.
    ``queue``: (title, pieces, starts_in, account, yours) per waiting request, in order;
    ``more``: requests left off the end of ``queue``."""
    waits = [a[4] for a in accounts if a[4] is not None]
    total = len(queue) + more
    e = discord.Embed(title="\N{BAR CHART} Build status", colour=SCAN)
    head = (f"**{total}** build{'s' if total != 1 else ''} waiting" if total else "Nobody waiting")
    e.description = head + (f" · a new build would start in **{_about(min(waits))}**" if waits
                            else " · the bot can't build right now")
    for name, state, p, free_in, wait in (accounts if show_accounts else []):
        if state == "building" and p is not None and getattr(p, "total", 0):
            frac = done_share(p)
            lines = [f"\N{HAMMER} Building · {STAGES.get(p.stage, p.stage)}",
                     f"{bar(frac, 10)} {round(100 * frac)}% · {p.done} of {p.total} pieces"]
        elif state == "building":
            lines = ["\N{HAMMER} Building", "getting the game ready…"]
        elif state == "busy":
            lines = ["\N{LARGE YELLOW CIRCLE} Busy", "setting up, saving or sharing"]
        elif state == "offline":
            lines = ["\N{LARGE RED CIRCLE} Offline", str(p or "the emulator is off")]
        elif state == "no_game":
            lines = ["\N{LARGE ORANGE CIRCLE} Game closed", str(p or "Clash of Clans isn't open")]
        elif state == "blocked":
            lines = ["\N{LARGE ORANGE CIRCLE} Stuck on a popup", str(p or "look at the emulator")]
        elif state == "issue":
            lines = ["\N{NO ENTRY} Out of use (failed share)", str(p or "see the DM")]
        else:
            lines = ["\N{LARGE GREEN CIRCLE} Free"]
        if state in ("building", "busy"):
            lines.append(f"\N{HOURGLASS WITH FLOWING SAND} Done in {_about(free_in)}")
        if wait is not None:
            lines.append(f"\N{BUSTS IN SILHOUETTE} Wait for a new build: **{_about(wait)}**")
        e.add_field(name=name, value=_clip("\n".join(lines)), inline=True)
    if queue:
        rows = []
        for i, (title, pieces, starts_in, account, yours) in enumerate(queue, 1):
            where = f" on {account}" if account else ""
            when = f"starts {'now' if starts_in is not None and starts_in < 30 else 'in ' + _about(starts_in)}{where}" \
                if starts_in is not None else "waiting for the bot to be able to build again"
            rows.append(f"`#{i}` **{title or 'untitled'}** · " + (f"{pieces} pieces · " if pieces else "") + when
                        + (" \N{LEFTWARDS ARROW} **you**" if yours else ""))
        if more:
            rows.append(f"…and {more} more")
        e.add_field(name="\N{TICKET} Queue", value=_clip("\n".join(rows)), inline=False)
    e.set_footer(text="Times are estimates from each build's pace so far. Builds in the queue start by "
                      "themselves when the bot is free.")
    return e


# ---- update announcements ---------------------------------------------------

def announcement_embed(title: str, text: str) -> discord.Embed:
    e = discord.Embed(title=fit(f"\N{CHEERING MEGAPHONE} {title}"), description=text[:4000], colour=SCAN)
    e.set_footer(text="Mimikyu update \N{MIDDLE DOT} server admins: /updates channel to move these, /updates off to stop them")
    return e
