"""Discord bot: send a screenshot or replay recording of a base, get a blueprint back,
and (for allowed users) have it built on the account attached to this machine.

Slash commands:
  /help                  what the bot does and how to use it (only the asker sees it)
  /scan image|replay_link [title] [image2..4]
                         reads the base (up to 4 screenshots of it read together, the first
                         zoomed out; see basebot/multiscan.py) and replies with a blueprint ("layout.json" button
                         sends the layout privately); with
                         building switched on, a "Build it" button rebuilds it in the game;
                         "Rescan" scans again (the same file, or a new upload). Whitelisted
                         users only (anyone if no one is set up); the buttons work only for
                         whoever ran the scan and WHITELIST_ADMINS
  /build layout [title]  builds a layout.json (e.g. one corrected by hand); the build's
                         progress message has a "Cancel build" button
  /resume [account]      carries on with the last build if it stopped part way or left pieces
  /share [account]       posts the share link of layout slot 3 (game on the Layout Editor; the
                         share-catcher helper app in android/sharecatcher receives it)
  /accounts              which game accounts the bot builds on, and what each is doing
  /status                anyone, in any channel: each emulator's progress, the build queue and
                         about how long a new build would wait on each one
  /updates channel|off|status  (server admins) where this server gets the bot's update news
  /announce              (WHITELIST_ADMINS only) posts an update to every server, after a preview
  /whitelist add|remove|list
                         (WHITELIST_ADMINS only) lets servers, members or roles build, on one
                         account or any; kept in data/whitelist.json (basebot/whitelist.py)
  /bases                 (everyone, in BASES_GUILD_IDS; admins anywhere) the saved bases: numbers, six a page as a picture
                         grid, and any one full size with its screenshot (or blueprint) and link
  /addbase, /removebase  (WHITELIST_ADMINS only) add layout links to the library (up to 20 at once;
                         the bot opens each in the game on a free account and screenshots it,
                         basebot/layout_link.py, or takes your own screenshot for one link). The
                         screenshot is scanned, so later scans of that base show the link. Or take
                         one out by its #
  /generate [base] [title] [seed] [style]
                         a tweak of a saved base (basebot/generate.py): the same walls, with some
                         buildings trading places. Takes a token, which covers Build it on it. With
                         style (WHITELIST_ADMINS only): a new TH19 base, all buildings rearranged on
                         a saved base's spots or in a ring template
  /season, /refund, /spots, /waitlist
                         the Stripe shop (basebot/buy.py), when STRIPE_KEY is set; buying
                         is the shop message's buttons, not a command
  /tokens give|take|set|remove|list|balance
                         (WHITELIST_ADMINS, except balance) gives members tokens: one token is one
                         scan + build; kept in data/tokens.json (basebot/tokens.py)

With several game accounts (BUILD_ACCOUNTS, one emulator instance each) builds run side by
side: a new build goes to the first free account, and saving, sharing and resuming go to the
account that built the layout. When every account someone may use is busy, their build joins
the queue (basebot/build_queue.py) and starts by itself when one frees up.

Building drives the emulator over ADB (basebot/autobuild.py): it must be running on this
machine with the game open. A new build opens Layout Editor slot 3 in Village Edit Mode and
presses Remove All itself (basebot/navigate.py). Only Discord users listed in
BUILD_USER_IDS or WHITELIST_ADMINS, members with a role in BUILD_ROLE_IDS, and whoever
/whitelist lets in (on the accounts it names) can start a build. It only saves when one of them presses "Save & share" under
the finished build (Village Edit Mode on slot 3), which also posts the layout's share link.

Run:  python -m basebot.bot
"""

from __future__ import annotations

import asyncio
import contextvars
import io
import json
import logging
import random
import re
import secrets
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import discord
from discord import app_commands

from . import brag, checks, dashboard, dashpic, disk, helptext, issuelog, layoutcode, looks, shots, stats, usage, voice
from .activity import MAX_BODY, ActivityServer, EditSession
from .autobuild import BuildCancelled, StepResult
from .catalogue import get_type
from .build_queue import BUSY_SECONDS, BuildLedger, BuildQueue, Waiting, job_seconds, plan
from .config import BASES_GUILD_DEFAULT, STATUS_DM_DEFAULT, load_config
from .frames import FILE_TYPES, IMAGE_EXTS, VIDEO_EXTS
from .generate import Generated, Tweaked, generate_from_library, learn_profile, tweak, tweakable
from .grid import GridNotFound
from .pipeline import Scanner, ScanResult
from .layout import MAX_PIECES, Layout
from .library import KEEP_SECONDS, LayoutLibrary, Saved
from .members import TH_MAX, TH_MIN, Members
from .remote_build import BuildNotReady, BuildPool, BuildService, LayoutNotFinished, Resume, SlotGone, SlotUnsure
from .render import contact_sheet, render_png_bytes
from .scans import BUTTON_SECONDS, KeptScan, ScanStore, Shot
from .tokens import Ticket, Tokens
from .updates import OFF, UpdateChannels, pick_channel
from .whitelist import Grant, Whitelist

log = logging.getLogger("basebot")


@dataclass
class Payment:
    """The token a new build was paid with: taken for it (``charged``), or the one its scan took
    (``ticket``). Given back if the build doesn't start, or fails before placing anything."""
    user: int
    ticket: Ticket | None = None
    charged: bool = False
    settled: bool = False
    key: str = ""  # its entry in the bot's BuildLedger until the build starts (refunded after a restart)
    told: bool = False  # the member has already been told it was given back

    def give_back(self, bot, why: str) -> bool:
        """Back to the member's balance (once); the scan it came from isn't paid for any more."""
        if self.settled:
            return False
        self.settled = True
        bot.tokens.refund(self.user, why)
        build_ledger(bot).settled(self.key)
        t = self.ticket
        if t is not None and t.user == self.user:
            t.user, t.built = None, False
            build_ledger(bot).note_tickets(t)
            if getattr(bot, "open_tickets", {}).get(self.user) is t:
                del bot.open_tickets[self.user]
        return True


# The payment for the build being started, seen by its run_build task (tasks copy the context).
BUILD_PAYMENT: contextvars.ContextVar[Payment | None] = contextvars.ContextVar("BUILD_PAYMENT", default=None)
GAVE_BACK = "Your token was given back."
MAX_UPLOAD = 50 * 1024 * 1024
SHOP_COMMANDS = ("help", "tokens", "season", "waitlist", "spots", "refer")  # these also work in the buy channel
GLOBAL_COMMANDS = ("status", "bases", "mybases", "townhall", "report")  # these work in every channel, for everyone
TRY_COMMANDS = ("scan", "help", "refer")  # these also work in TRY_CHANNEL_ID, for everyone
PUMP_EVERY = 10  # seconds between checks for a free account for the queue


class ChannelLimitedTree(app_commands.CommandTree):
    """In a server with channels in ``client.allowed_channel_ids``, refuses commands outside
    them with a private note naming them. Other servers and DMs are open; whitelist admins may
    use the bot anywhere."""

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        bot = self.client
        if bot.channel_allowed(interaction):
            command = getattr(interaction, "command", None)
            if interaction.type == discord.InteractionType.application_command and command is not None:
                usage.note(bot, "command", interaction.user, name_of=command.qualified_name)
            return True
        if interaction.type == discord.InteractionType.application_command:
            newcomer = (bot.shop is not None and interaction.guild_id == bot.shop_guild_id()
                        and interaction.user.id not in bot.shop.store.channels
                        and not bot.channels_in(interaction.guild_id))
            await interaction.response.send_message(bot.where_to_use(interaction), ephemeral=True,
                                                    **({"view": shop_button(bot, "Buy tokens")} if newcomer else {}))
        return False

    async def on_error(self, interaction: discord.Interaction, error: app_commands.AppCommandError, /) -> None:
        """Anything a command didn't handle: logged, and always a reply, so it's never left on
        "thinking…" or "The application did not respond"."""
        command = getattr(interaction.command, "name", None)
        await reply_error(self.client, interaction, error, f"/{command}" if command else "a command")


def _unwrap(error: BaseException) -> BaseException:
    """The exception a command or button really raised (discord.py wraps it)."""
    return getattr(error, "original", None) or error


def error_text(bot, user, error: BaseException) -> str:
    """An unexpected error as a member sees it (a plain "a problem on our side") or a bot admin
    does (the error itself)."""
    error = _unwrap(error)
    if not _admin(bot, user):
        return FRIENDLY
    name, said = f"`{type(error).__name__}`", str(error).strip()[:1500]
    return f"Something went wrong: {name}: {said}" if said else f"Something went wrong: {name}"


async def reply_error(bot, interaction: discord.Interaction, error: BaseException, where: str = "") -> None:
    """Log an error nothing else handled and tell whoever pressed or typed something, privately."""
    error = _unwrap(error)
    log.error("unhandled error in %s", where or "an interaction", exc_info=error, extra=asked_by(interaction, where))
    text = error_text(bot, getattr(interaction, "user", None), error)
    try:
        if interaction.response.is_done():
            await interaction.followup.send(text, ephemeral=True)
        else:
            await interaction.response.send_message(text, ephemeral=True)
    except discord.HTTPException:  # the interaction ran out: nothing more to do
        pass


class BaseBot(discord.Client):
    def __init__(self, scanner: Scanner, dev_guild_id: int | None,
                 builder: BuildPool | BuildService | None = None,
                 build_user_ids: frozenset[int] = frozenset(), build_role_ids: frozenset[int] = frozenset(),
                 admin_ids: frozenset[int] = frozenset(), whitelist: Whitelist | None = None,
                 allowed_channel_ids: frozenset[int] = frozenset(), updates: UpdateChannels | None = None,
                 library: LayoutLibrary | None = None, tokens: Tokens | None = None,
                 members: Members | None = None, members_intent: bool = False):
        intents = discord.Intents.default()
        intents.members = members_intent  # MEMBERS_INTENT: hear at once when a customer leaves the server
        super().__init__(intents=intents)
        # `is not None`, not `or`: an empty library has len 0, so `or` would swap the on-disk one for a
        # memory-only one and nothing saved would survive a restart.
        self.library = library if library is not None else LayoutLibrary(None)  # built and saved layouts
        self.allowed_channel_ids = allowed_channel_ids
        self.updates = updates if updates is not None else UpdateChannels(None)  # where each server wants update posts
        self.tree = ChannelLimitedTree(self)
        self.scanner = scanner
        self.dev_guild_id = dev_guild_id
        if isinstance(builder, BuildService):
            builder = BuildPool([builder])
        self.whitelist = whitelist if whitelist is not None else Whitelist(None)
        self.tokens = tokens if tokens is not None else Tokens(None)  # scan + build goes left, for members who pay
        self.members = members if members is not None else Members(None)  # history, Town Hall, free scans, referrals
        self.free_scans = 0  # FREE_SCANS_PER_DAY: screenshot scans are free, and this many a day for non-buyers
        self.try_channel_id: int | None = None  # TRY_CHANNEL_ID: anyone may /scan there
        self.share_url = ""  # SHARE_URL: on the share card
        self.referral_tokens = 0  # REFERRAL_TOKENS: for whoever referred a first-time buyer
        # member -> their newest paid scan's ticket: while it hasn't built, their next /scan reuses its token
        self.open_tickets: dict[int, Ticket] = {}
        self.started_by: dict[BuildService, int] = {}  # account -> who started its newest build
        self.queue = BuildQueue()  # builds waiting for an account
        self.jobs: dict[BuildService, tuple[int, float]] = {}  # account -> (pieces, when) of its build
        # Paid builds not started yet, running builds' cards, started_by: kept across a restart
        # (main() gives it a file; see recover_builds).
        self.build_state = BuildLedger(None)
        self.scans = ScanStore(None)  # scans whose buttons still work (main() gives it a file; see restore_scans)
        self._scan_timers: set[asyncio.Task] = set()  # grey out the buttons of scans from before a restart
        self._pump_task: asyncio.Task | None = None
        self.editor_server = None  # the editor Activity's web server (activity.ActivityServer), when on
        self.edit_sessions: dict[int, EditSession] = {}  # member -> the scan they pressed Edit on
        self.reports = issuelog.Reports(None)  # what members send with /report (main() gives it a folder)
        self.logs_dir = issuelog.LOGS_DIR  # where /issues reads the logged errors
        self.usage = usage.UsageLog(None)  # scans, commands and share cards, for /dashboard (main() gives it a file)
        self.shop = None  # the Stripe shop (basebot/buy.py), set by main() when STRIPE_KEY is
        on = build_user_ids or build_role_ids or admin_ids or self.whitelist.grants or self.tokens.balances
        self.builder = builder if on else None
        self.build_user_ids = build_user_ids
        self.build_role_ids = build_role_ids
        self.admin_ids = admin_ids
        self.bases_guild_ids = BASES_GUILD_DEFAULT  # servers where every member may use /bases
        _register_commands(self)

    def may_build(self, user: discord.abc.User) -> bool:
        """Allowed on at least one account (see ``usable``)."""
        return bool(usable(self, user))

    def may_scan(self, user: discord.abc.User) -> bool:
        """May use /scan: anyone allowed to build (on any account), whether or not building is
        switched on, and anyone given tokens. With no BUILD_USER_IDS, BUILD_ROLE_IDS,
        WHITELIST_ADMINS, grants or tokens at all, everyone may."""
        if self.open_to_all():
            return True
        return unlimited(self, user) or self.tokens.known(user.id)

    def open_to_all(self) -> bool:
        """No BUILD_USER_IDS, BUILD_ROLE_IDS, WHITELIST_ADMINS, grants or tokens: anyone may scan."""
        return not (self.build_user_ids or self.build_role_ids or self.admin_ids or self.whitelist.grants
                    or self.tokens.balances)

    def channels_in(self, guild_id: int | None) -> set[int]:
        """The ALLOWED_CHANNEL_IDS that belong to this server (those the bot can see)."""
        if guild_id is None:
            return set()
        return {c for c in self.allowed_channel_ids
                if getattr(getattr(self.get_channel(c), "guild", None), "id", None) == guild_id}

    def shop_guild_id(self) -> int | None:
        return getattr(self.shop.guild(), "id", None) if self.shop is not None else None

    def channel_allowed(self, interaction: discord.Interaction) -> bool:
        """A server with channels in ALLOWED_CHANNEL_IDS only allows those and threads inside
        them; the shop's server also allows its customer channels, and /help, /tokens,
        /season, /waitlist and /spots in the buy channel. Other servers, DMs, and whitelist admins: anywhere."""
        if self.is_admin(interaction.user):
            return True
        name = getattr(getattr(interaction, "command", None), "qualified_name", "")
        if name in GLOBAL_COMMANDS:
            return True
        if (self.try_channel_id and interaction.channel_id == self.try_channel_id
                and name.split(" ")[0] in TRY_COMMANDS):
            return True
        here = self.channels_in(interaction.guild_id)
        shop_here = interaction.guild_id is not None and interaction.guild_id == self.shop_guild_id()
        if not here and not shop_here:
            return True
        ids = {interaction.channel_id, getattr(interaction.channel, "parent_id", None)}
        if ids & here:
            return True
        if shop_here:
            if ids & self.shop.store.channel_ids():
                return True
            if interaction.channel_id == self.shop.buy_channel_id and name.split(" ")[0] in SHOP_COMMANDS:
                return True
        return False

    def where_to_use(self, interaction: discord.Interaction) -> str:
        """Where to go instead, for someone using the bot in the wrong channel."""
        if self.shop is not None and interaction.guild_id == self.shop_guild_id():
            mine_ = self.shop.store.channels.get(interaction.user.id)
            if mine_:
                return f"Use me in your channel, <#{mine_}>."
            if not self.channels_in(interaction.guild_id):
                try_ = (f" Or try a free scan in <#{self.try_channel_id}>."
                        if self.try_channel_id and self.free_scans else "")
                return f"Buy tokens in <#{self.shop.buy_channel_id}> to get your own channel.{try_}"
        where = ", ".join(f"<#{c}>" for c in sorted(self.channels_in(interaction.guild_id)))
        return f"Use me in {where}."

    def is_admin(self, user: discord.abc.User) -> bool:
        """May change the whitelist (WHITELIST_ADMINS in .env)."""
        return user.id in self.admin_ids

    def invite_url(self) -> str:
        # View Channels, Send Messages, Embed Links (the cards), Attach Files, Read Message History
        return (
            f"https://discord.com/oauth2/authorize?client_id={self.application_id}"
            "&scope=bot+applications.commands&permissions=117760"
        )

    async def setup_hook(self) -> None:
        restore_scans(self, restore_tickets(self))
        if self.builder is not None and self._pump_task is None:
            self._pump_task = asyncio.create_task(self._pump_forever())
        if getattr(self, "activity_port", None) and getattr(self, "client_secret", "") and self.editor_server is None:
            server = ActivityServer(lambda: self.application_id, self.client_secret,
                                    lambda uid: editor_session(self, uid),
                                    lambda uid, layout, title: build_from_editor(self, uid, layout, title),
                                    port=self.activity_port)
            try:
                await server.start()
                self.editor_server = server
            except OSError as e:
                log.error("couldn't serve the editor Activity on port %s: %s", self.activity_port, e)
        if self.builder is not None and getattr(self, "_watch_task", None) is None:
            self._watch_task = asyncio.create_task(watchdog(self))
        if self.builder is not None:
            # Build buttons keep answering after a restart: Cancel (nothing's running any more),
            # Save & share (works while slot 3 still holds that build) and Leave queue.
            for svc in pool(self).services:
                self.add_view(CancelView(self, svc, restored=True))
            self.add_dynamic_items(SaveShareButton, LeaveQueueButton)
            try:
                await recover_builds(self)
            except Exception:  # noqa: BLE001 - never stop the bot starting over this
                log.exception("sorting out the builds a restart interrupted failed")
        if self.dev_guild_id:
            guild = discord.Object(id=self.dev_guild_id)
            self.tree.copy_global_to(guild=guild)
            try:
                await self.tree.sync(guild=guild)
                log.info("slash commands synced to guild %s", self.dev_guild_id)
                # Drop global copies left by an earlier run: Discord would show /scan twice, and the
                # stale one fails with CommandSignatureMismatch.
                self.tree.clear_commands(guild=None)
                await sync_global_commands(self)
                log.info("old global commands removed")
                return
            except discord.Forbidden:
                log.error(
                    "Can't register commands in guild %s (Missing Access). Check DEV_GUILD_ID is a server ID and "
                    "the bot was invited with the applications.commands scope:\n    %s\n"
                    "Falling back to global commands (can take up to an hour to appear).",
                    self.dev_guild_id,
                    self.invite_url(),
                )
                self.tree.clear_commands(guild=guild)
        await sync_global_commands(self)
        log.info("slash commands synced globally. Invite link: %s", self.invite_url())

    async def close(self) -> None:
        if self.editor_server is not None:
            try:
                await self.editor_server.stop()
            except Exception:  # noqa: BLE001 - shutting down anyway
                log.exception("stopping the editor server")
            self.editor_server = None
        await super().close()

    async def _pump_forever(self) -> None:
        """Now and then, give free accounts to the queue (it's also nudged whenever one frees up;
        this catches emulators that come back online)."""
        while True:
            await asyncio.sleep(PUMP_EVERY)
            if len(self.queue):
                try:
                    await pump_queue(self)
                except Exception:  # noqa: BLE001 - keep the queue moving whatever happened
                    log.exception("handing an account to the queue failed")

    async def on_ready(self) -> None:
        log.info("logged in as %s", self.user)
        if self.shop is not None:
            if self.shop.guild() is None:
                log.error("BUY_CHANNEL_ID: can't see channel %s; the shop is off", self.shop.buy_channel_id)
            else:
                self.shop.start()  # checks Stripe every minute (once, however often Discord reconnects)
                self.shop.left_due = 0.0  # someone may have left while the bot was away
        for c in sorted(self.allowed_channel_ids):
            ch = self.get_channel(c)
            if ch is None:
                log.warning("ALLOWED_CHANNEL_IDS: can't see channel %s (wrong ID, or the bot isn't in "
                            "that server or can't view it); it limits nothing", c)
            else:
                log.info("server %s: commands only in #%s", ch.guild.name, ch.name)


    async def on_member_remove(self, member: discord.Member) -> None:
        """Only with MEMBERS_INTENT on; without it the shop finds out within the hour (``check_members``)."""
        if self.shop is not None and member.guild.id == self.shop_guild_id():
            await self.shop.member_left(member.id)

    async def on_member_join(self, member: discord.Member) -> None:
        if self.shop is not None and member.guild.id == self.shop_guild_id():
            await self.shop.member_back(member.id)


MAX_SHOTS = 4  # screenshots of one base read together


def _as_list(images) -> list:
    return list(images) if isinstance(images, (list, tuple)) else [images]


async def scan_attachment(scanner: Scanner, attachments, title: str) -> ScanResult:
    """Scan one uploaded screenshot or recording, or several of the same base together (the
    first zoomed out, showing the whole base; the rest can be close-ups)."""
    attachments = _as_list(attachments)
    for a in attachments:
        suffix = Path(a.filename).suffix.lower()
        if suffix not in IMAGE_EXTS | VIDEO_EXTS:
            what = f"I can't read `{suffix}` files" if suffix else f"`{a.filename}` doesn't say what type of file it is"
            raise ValueError(f"{what}. Send {FILE_TYPES}.")
        if a.size > MAX_UPLOAD:
            raise ValueError(f"`{a.filename}` is too large (max 50 MB).")
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, a in enumerate(attachments):
            path = Path(tmp) / f"upload{i}{Path(a.filename).suffix.lower()}"
            try:
                data = await a.read()
            except discord.HTTPException as e:  # Discord's link to an old upload runs out (a Rescan later on)
                raise ValueError(f"Couldn't fetch `{a.filename}` from Discord any more. **Rescan** and upload "
                                 "the screenshot again.") from e
            path.write_bytes(data)
            paths.append(path)
        # Image processing is CPU-bound; keep the bot responsive.
        if len(paths) == 1:
            return await asyncio.to_thread(scanner.scan, paths[0], title)
        return await asyncio.to_thread(scanner.scan_paths, paths, title)


ENTRY_POINT = 4  # application command type: an Activity's Launch command (made by Discord)
# What a command sent back in a bulk update may carry (Discord's read-only fields left out).
COMMAND_KEYS = ("id", "name", "name_localizations", "description", "description_localizations", "type",
                "handler", "integration_types", "contexts", "default_member_permissions", "nsfw")


async def sync_global_commands(bot) -> None:
    """``bot.tree.sync()`` for the global commands, keeping the app's Entry Point command. With
    Activities on, Discord adds a "Launch" command the bot doesn't define, and refuses a bulk
    update that would remove it (error 50240), so it's sent back along with the bot's own."""
    tree = bot.tree
    commands = tree._get_all_commands(guild=None)
    if tree.translator:
        payload = [await c.get_translated_payload(tree, tree.translator) for c in commands]
    else:
        payload = [c.to_dict(tree) for c in commands]
    existing = await bot.http.get_global_commands(bot.application_id)
    payload += [{k: v for k, v in c.items() if k in COMMAND_KEYS} for c in existing
                if c.get("type") == ENTRY_POINT]
    await bot.http.bulk_upsert_global_commands(bot.application_id, payload=payload)


def editor_on(bot) -> bool:
    """Is there an editor to open: the Activity (served by the bot) or a hosted page?"""
    return getattr(bot, "editor_server", None) is not None or bool(getattr(bot, "editor_url", ""))


async def open_editor(bot, interaction: discord.Interaction, layout: Layout, title: str, ticket=None) -> None:
    """**Edit**: the Activity inside Discord when it's on (the scan is kept for this member, so
    the editor opens on it and its Build it uses the scan's token), else the hosted page's link."""
    if getattr(bot, "editor_server", None) is not None:
        bot.edit_sessions[interaction.user.id] = EditSession(
            interaction.user.id, layout, title, getattr(interaction, "channel_id", None),
            getattr(interaction, "guild_id", None), ticket)
        try:
            await interaction.response.launch_activity()
            return
        except discord.HTTPException as e:  # Activities not enabled for the app, or a client without them
            log.warning("couldn't open the editor Activity: %s", e)
    if interaction.response.is_done():
        return
    if getattr(bot, "editor_url", ""):
        await interaction.response.send_message(**editor_reply(bot.editor_url, layout), ephemeral=True)
    else:
        await interaction.response.send_message(
            "The editor couldn't open here. Try again in the Discord app, or use **layout.json**.", ephemeral=True)


class EditorInteraction:
    """Stands in for a Discord interaction when a build is started from the editor Activity, so it
    goes through start_build like **Build it** (checks, tokens, queue). What would be private
    replies are kept in ``messages`` for the editor to show; once the editor has had its answer
    (``late``), they go to the channel with a ping instead. Channel posts (the progress card)
    go to the channel as usual."""

    def __init__(self, user, channel, guild_id: int | None = None):
        self.user, self.channel, self.guild_id = user, channel, guild_id
        self.channel_id = getattr(channel, "id", None)
        self.guild = getattr(user, "guild", None)
        self.messages: list[str] = []
        self.late = False
        self._done = False
        self.response = self.followup = self

    def is_done(self) -> bool:
        return self._done

    async def defer(self, **kw) -> None:
        self._done = True

    async def send_message(self, content=None, *, embed=None, **kw) -> None:
        self._done = True
        await self._note(content, embed)

    async def edit_message(self, content=None, *, embed=None, **kw) -> None:
        await self._note(content, embed)

    async def send(self, content=None, *, embed=None, **kw) -> None:
        await self._note(content, embed)

    async def _note(self, content, embed) -> None:
        text = content or " ".join(t for t in (getattr(embed, "title", None), getattr(embed, "description", None)) if t)
        if not text:
            return
        if not self.late:
            self.messages.append(str(text))
            return
        try:
            await self.channel.send(f"{self.user.mention} {text}")
        except (discord.HTTPException, AttributeError):
            log.warning("couldn't tell %s: %s", self.user, text)


EDITOR_ANSWER_SECONDS = 8  # how long the editor's Build it waits for the first answer


async def editor_session(bot, user_id: int) -> dict:
    """What the editor Activity opens on: the scan this member last pressed Edit on."""
    sess = bot.edit_sessions.get(user_id)
    if sess is None or sess.expired:
        return {"layout": None, "can_build": False,
                "message": "Press Edit under one of your scans to open it here."}
    can = bot.builder is not None
    return {"layout": sess.layout.to_dict(), "title": sess.title, "can_build": can,
            "message": "Move, add or remove pieces, then press Build it." if can
            else "Building is switched off right now: you can still look at the layout."}


async def build_from_editor(bot, user_id: int, layout: Layout, title: str) -> tuple[bool, list[str]]:
    """**Build it** in the editor Activity: build the edited base in the channel the scan was in,
    as the member who pressed it. Returns (started or queued, what to tell them)."""
    sess = bot.edit_sessions.get(user_id)
    if sess is None or sess.expired:
        return False, ["Press Edit under one of your scans first, then build from there."]
    if bot.builder is None:
        return False, ["Building is switched off right now."]
    too_many = checks.over_limits(layout)
    if too_many:
        return False, ["More than a base can have: " + "; ".join(too_many[:4]) + ". Remove the extras first."]
    channel = bot.get_channel(sess.channel_id) if sess.channel_id else None
    if channel is None:
        return False, ["I can't post in the channel that scan was in any more."]
    guild = getattr(channel, "guild", None)
    try:
        user = (guild.get_member(user_id) or await guild.fetch_member(user_id)) if guild is not None \
            else await bot.fetch_user(user_id)
    except discord.HTTPException:
        return False, ["I couldn't find you in that server."]
    it = EditorInteraction(user, channel, sess.guild_id)
    task = asyncio.create_task(start_build(bot, it, layout, title or sess.title or "Edited base", ticket=sess.ticket))
    done, _ = await asyncio.wait({task}, timeout=EDITOR_ANSWER_SECONDS)
    it.late = True  # from now on, anything it says goes to the channel
    if task in done:
        try:
            ok = bool(task.result())
        except Exception:  # noqa: BLE001 - tell the member, log the rest
            log.exception("a build from the editor failed to start")
            return False, [FRIENDLY]
    else:
        ok = True  # still getting the game ready, or waiting in the queue
    messages = list(it.messages)
    if ok:
        sess.layout = layout  # Edit again reopens what they built
        where = f"<#{channel.id}>"
        messages.append(f"You'll be pinged in {where} when it's done. You can close the editor now."
                        if task in done or messages else
                        f"It's getting the game ready: the progress card will appear in {where}. "
                        "You can close the editor now.")
    elif not messages:
        messages = ["It didn't start."]
    return ok, [m.replace("**", "") for m in messages]


EDITOR_LINK_MAX = 1900  # a message is at most 2000 characters


def editor_reply(base_url: str, layout: Layout) -> dict:
    """The ephemeral reply to **Edit**: the editor link with the layout in it, or (a big base
    whose link won't fit in a message) the link and the code as a file to paste in."""
    how = ("Move, add or remove pieces, then press **Copy code** and use `/build code:` "
           "(or download the layout.json and `/build layout:`).")
    link = layoutcode.editor_link(base_url, layout)
    if len(link) + len(how) + 40 <= EDITOR_LINK_MAX:
        return {"content": f"\N{PENCIL} [Open the editor]({link})\n{how}"}
    code = layoutcode.encode(layout)
    return {"content": f"\N{PENCIL} [Open the editor]({base_url}) and paste in the code from the file "
                       f"(**Load**).\n{how}",
            "file": discord.File(io.BytesIO(code.encode()), filename="layout-code.txt")}


class ScanView(discord.ui.View):
    """The buttons under a /scan reply: **Build it** (when there's a blueprint and building is
    on) and **Rescan** (scan again, the same file or a new upload; also under a failed scan).
    Only ``owner`` (whoever ran the scan) and whitelist admins can press them."""

    def __init__(self, bot: BaseBot, images, title: str, layout: Layout | None = None,
                 owner: int | None = None, saved: Saved | None = None, ticket: Ticket | None = None,
                 scan_id: str = ""):
        super().__init__(timeout=BUTTON_SECONDS)
        self.scan_id = scan_id or secrets.token_hex(8)  # in its buttons' ids, the same after a restart
        for item, what in ((self.build_it, "build"), (self.rescan, "rescan"), (self.edit, "edit"),
                           (self.get_json, "json")):
            item.custom_id = f"scan:{self.scan_id}:{what}"
        self.saved = saved
        self.images = _as_list(images)  # the screenshot(s) scanned
        self.image = self.images[0]
        self.bot, self.title, self.layout, self.owner = bot, title, layout, owner
        self.message = None  # the reply it's under, once sent: greyed out when the buttons stop working
        self.ticket = ticket or Ticket()  # the token this scan was paid with (covers one build)
        if layout is None or bot.builder is None:
            self.remove_item(self.build_it)
        elif saved is not None:
            self.build_it.label = "Build again"
        if layout is None:
            self.remove_item(self.get_json)
        if layout is None or not editor_on(bot):
            self.remove_item(self.edit)
        if saved is not None and saved.link.startswith(("http://", "https://")):
            # a link button: anyone can open it, the owner-only check never sees it
            self.add_item(discord.ui.Button(label="Open saved layout", url=saved.link, emoji="\N{LINK SYMBOL}"))

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if self.owner is None or interaction.user.id == self.owner or self.bot.is_admin(interaction.user):
            if self.message is not None:
                self.bot.scans.used(self.scan_id)
            return True
        await interaction.response.send_message("Only whoever ran this scan (or an admin) can use these buttons.",
                                                ephemeral=True)
        return False

    async def on_timeout(self) -> None:
        """After 6 hours the buttons stop working: grey them out (the link button still opens),
        rather than leave them to fail with "This interaction failed"."""
        for item in self.children:
            if getattr(item, "url", None) is None:
                item.disabled = True
        msg = self.message
        if msg is None:
            return
        self.bot.scans.forget(self.scan_id)
        try:  # with the bot's own token: the interaction's (which sent it) ran out long ago
            await self.bot.get_partial_messageable(msg.channel.id).get_partial_message(msg.id).edit(view=self)
        except (discord.HTTPException, AttributeError) as e:
            log.info("couldn't grey out an old scan's buttons: %s", e)

    def sent(self, message) -> None:
        """It's under ``message`` now: keep what its buttons need, so they work after a restart."""
        self.message = message
        channel = getattr(getattr(message, "channel", None), "id", None)
        store = getattr(self.bot, "scans", None)
        if store is None or channel is None:
            return
        shots = [Shot(a.filename, getattr(a, "size", 0), getattr(a, "url", ""), getattr(a, "data", None))
                 for a in self.images]
        store.keep(KeptScan(self.scan_id, channel, message.id, self.owner, self.title, self.ticket.id, shots,
                            self.layout, self.saved.link if self.saved is not None else None))

    def building(self) -> None:
        self.build_it.disabled = True
        self.build_it.label = "Building"

    async def on_error(self, interaction: discord.Interaction, error: Exception, item) -> None:
        await reply_error(self.bot, interaction, error, f"the scan's {getattr(item, 'label', None)} button")

    @discord.ui.button(label="Build it", emoji="\N{HAMMER}", style=discord.ButtonStyle.primary)
    async def build_it(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await start_build(self.bot, interaction, self.layout, self.title or Path(self.image.filename).stem,
                             ticket=self.ticket):
            self.building()
            self.bot.scans.building(self.scan_id)
            try:
                await interaction.message.edit(view=self)
            except discord.HTTPException:
                pass

    @discord.ui.button(label="Rescan", emoji="\N{CLOCKWISE RIGHTWARDS AND LEFTWARDS OPEN CIRCLE ARROWS}",
                       style=discord.ButtonStyle.secondary)
    async def rescan(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_modal(RescanModal(self.bot, self.images, self.title, self.owner,
                                                          self.ticket))

    @discord.ui.button(label="Edit", emoji="\N{PENCIL}", style=discord.ButtonStyle.secondary)
    async def edit(self, interaction: discord.Interaction, button: discord.ui.Button):
        """Opens the blueprint in the editor: inside Discord (the Activity) when that's on,
        else a link to the hosted page, only for whoever clicks."""
        await open_editor(self.bot, interaction, self.layout, self.title, self.ticket)

    @discord.ui.button(label="layout.json", emoji="\N{PAGE FACING UP}", style=discord.ButtonStyle.secondary)
    async def get_json(self, interaction: discord.Interaction, button: discord.ui.Button):
        """Sends the layout only to whoever clicks, for hand-editing and /build."""
        await interaction.response.send_message(
            "Edit it if something was misread, then use `/build` with it.", ephemeral=True,
            file=discord.File(io.BytesIO(self.layout.to_json().encode()), filename="layout.json"))


class RescanModal(discord.ui.Modal, title="Rescan the base"):
    """Scan again: new screenshots or recordings if any are attached, else the same ones."""

    def __init__(self, bot: BaseBot, images, title: str, owner: int | None = None, ticket: Ticket | None = None):
        super().__init__(timeout=15 * 60)
        self.images = _as_list(images)
        self.bot, self.image, self.owner, self.ticket = bot, self.images[0], owner, ticket
        self.upload = discord.ui.FileUpload(required=False, max_values=MAX_SHOTS)
        self.add_item(discord.ui.Label(
            text=f"New screenshots (optional, up to {MAX_SHOTS})",  # Discord: at most 45 characters
            description="Or a recording. First: zoomed out, whole base. Then close-ups. Empty: the same again",
            component=self.upload,
        ))
        self.name = discord.ui.TextInput(label="Title", required=False, max_length=80, default=title or None)
        self.add_item(self.name)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        images = list(self.upload.values) if self.upload.values else self.images
        # new screenshots from someone on free scans: that's a new scan, not a rescan
        who = getattr(interaction, "user", None)
        trial = bool(self.upload.values) and who is not None and on_trial(self.bot, who)
        if trial and not await take_free_scan(self.bot, interaction):
            return
        paid = await pay_for_scan(self.bot, interaction, self.ticket)
        if paid is None:
            return
        await interaction.response.defer(thinking=True)
        ok = await send_scan(self.bot, interaction, images, (self.name.value or "").strip()[:80], self.owner, *paid)
        if trial:
            await after_trial(self.bot, interaction, ok)

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        await reply_error(self.bot, interaction, error, "a Rescan")


class GenerateView(discord.ui.View):
    """The buttons under an admin's new base (/generate with a ``style``): **Build it** (when building is on), **layout.json**
    and **Another one** (a new base with a new seed). Bot admins only, like the command."""

    def __init__(self, bot: BaseBot, made: Generated, title: str = "", style: str = "saved"):
        super().__init__(timeout=6 * 3600)
        self.bot, self.made, self.title, self.style = bot, made, title, style
        if bot.builder is None:
            self.remove_item(self.build_it)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if self.bot.is_admin(interaction.user):
            return True
        await interaction.response.send_message("Only bot admins can use generated bases.", ephemeral=True)
        return False

    @discord.ui.button(label="Build it", emoji="\N{HAMMER}", style=discord.ButtonStyle.primary)
    async def build_it(self, interaction: discord.Interaction, button: discord.ui.Button):
        if await start_build(self.bot, interaction, self.made.layout, self.made.layout.title, pay=False):
            button.disabled = True
            button.label = "Building"
            try:
                await interaction.message.edit(view=self)
            except discord.HTTPException:
                pass

    @discord.ui.button(label="layout.json", emoji="\N{PAGE FACING UP}", style=discord.ButtonStyle.secondary)
    async def get_json(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_message(
            "Edit it if you like, then use `/build` with it.", ephemeral=True,
            file=discord.File(io.BytesIO(self.made.layout.to_json().encode()), filename="layout.json"))

    @discord.ui.button(label="Another one", emoji="\N{GAME DIE}", style=discord.ButtonStyle.secondary)
    async def another(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer(thinking=True)
        await send_generated(self.bot, interaction, None, self.title, self.style)


def generated_embed(made: Generated, can_build: bool) -> discord.Embed:
    s = made.score
    e = discord.Embed(
        title=f"\N{GAME DIE} {discord.utils.escape_markdown(made.layout.title)}",
        colour=looks.SCAN,
        description=(f"A new TH19 base: **{len(made.layout.buildings)}** buildings and walls, seed `{made.seed}`. "
                     + (f"Walls and building spots from saved base **{discord.utils.escape_markdown(made.walls_from)}** "
                        "(turned or mirrored), every building placed again. " if made.walls_from else
                        "Walls from the ring template. ")
                     + (f"Where buildings go was learned from **{made.learned_from}** saved bases."
                        if made.learned_from else "No saved bases to learn from yet: built from defaults.")),
    )
    e.add_field(name="Cover", inline=True, value=f"ground **{s.ground:.0%}**\nair **{s.air:.0%}**")
    e.add_field(name="Fit", inline=True, value=f"depth **{s.depth:.0%}**\nspread **{s.spread:.0%}**")
    e.add_field(name="Town Hall", inline=True, value=f"covered **{s.town_hall:.0%}**")
    if s.exposed:
        e.add_field(name="Open to attack", inline=False,
                    value=f"{s.exposed} defence{'s' if s.exposed != 1 else ''} reachable without breaking a wall")
    if made.left_out:
        e.add_field(name="\N{WARNING SIGN} Didn't fit", inline=False,
                    value=", ".join(get_type(t).name for t in made.left_out)[:1024])
    e.set_image(url="attachment://blueprint.png")
    e.set_footer(text=("Check it, then press Build it. " if can_build else "")
                 + "The score is an estimate from defence reach: the bot can't attack its own bases.")
    return e


async def send_generated(bot: BaseBot, interaction: discord.Interaction, seed: int | None, title: str,
                         style: str = "saved") -> None:
    """Make a base and reply (the interaction is already deferred) with its blueprint and buttons."""
    try:
        made = await asyncio.to_thread(generate_from_library, bot.library, seed, title=title, style=style)
    except Exception as e:  # noqa: BLE001 - tell the admin rather than fail silently
        log.exception("generate failed")
        await interaction.followup.send(embed=looks.error_embed("Couldn't make a base", str(e)))
        return
    png = await asyncio.to_thread(render_png_bytes, made.layout)
    await interaction.followup.send(embed=generated_embed(made, bot.builder is not None),
                                    file=discord.File(io.BytesIO(png), filename="blueprint.png"),
                                    view=GenerateView(bot, made, title, style))


LEARN_FROM = 40  # saved bases /generate looks at for how deep each building type sits


def pick_and_tweak(library: LayoutLibrary, uid: int, admin: bool, number: int | None, seed: int | None,
                   title: str) -> tuple[Tweaked, str]:
    """A tweak of saved base #``number`` (default: any of them, picked by the seed), and what to call
    the base it came from. A base saved for someone else is only called by its number: its title is
    what that member typed. ValueError (saying why) if there's nothing to tweak."""
    seed = random.randrange(10**6) if seed is None else seed
    if number is not None:
        picked = library.get(number)
        if picked is None:
            raise ValueError(f"There's no saved base #{number}. Leave `base` empty to tweak any of them.")
        if base_th(picked) not in (None, 19) or not tweakable(picked.layout):
            raise ValueError(f"Base #{number} can't be tweaked: it has to be a Town Hall 19 base the bot read in "
                             "full. Leave `base` empty to tweak any of the saved ones.")
        sources = [picked]
    else:
        ids = sorted(id_ for id_, _ in library.names())
        random.Random(seed).shuffle(ids)
        found = (library.get(i) for i in ids)
        sources = (s for s in found if s is not None and base_th(s) in (None, 19) and tweakable(s.layout))
    # learned from the newest ones only: all of a big library would outlast Discord's 3 seconds for a reply
    recent = [library.get(id_) for id_, _ in library.names()[:LEARN_FROM]]
    profile = learn_profile([s.layout for s in recent if s is not None])
    for s in sources:
        named = s.title and (admin or s.saved_by == uid)
        name = title or (f"{s.title[:72]} (tweak)" if named else f"Tweak of base #{s.id}")
        try:
            made = tweak(s.layout, seed, profile, title=name)
        except ValueError:
            continue
        return made, f"#{s.id}" + (f" {discord.utils.escape_markdown(s.title)}" if named else "")
    if number is not None:
        raise ValueError(f"Base #{number} has too few buildings that can trade places without making it weaker. "
                         "Try another one.")
    raise ValueError("There's no saved base to tweak yet. Bases are kept here once they're built and shared.")


def tweaked_embed(made: Tweaked, source: str, can_build: bool) -> discord.Embed:
    e = discord.Embed(
        title=looks.fit(f"\N{GAME DIE} {discord.utils.escape_markdown(made.layout.title)}"), colour=looks.SCAN,
        description=(f"Saved base **{source}** with **{2 * len(made.swaps)}** buildings moved, outlined in pink. "
                     "The walls and the Town Hall are where they were."))
    e.add_field(name="Traded places", inline=False, value=looks._clip("\n".join(
        f"\N{BULLET} {get_type(a.type).name} \N{LEFT RIGHT ARROW} {get_type(b.type).name}" for a, b in made.swaps)))
    e.add_field(name="Ground cover", value=f"{made.before.ground:.0%} → **{made.after.ground:.0%}**")
    e.add_field(name="Air cover", value=f"{made.before.air:.0%} → **{made.after.air:.0%}**")
    gone = checks.missing(made.layout)
    if gone:
        e.add_field(name=f"\N{JIGSAW PUZZLE PIECE} Missing ({checks.tally(gone)})", inline=False,
                    value="The saved base doesn't have these, though a full Town Hall 19 base does."
                          + (" Built as it is, they go in free space." if can_build else ""))
    e.set_image(url="attachment://blueprint.png")
    e.set_footer(text=("Check it, then press Build it. " if can_build else "")
                 + f"Seed {made.seed}. Cover is an estimate: the bot can't attack its own bases.")
    return e


async def generate_tweak(bot: BaseBot, interaction: discord.Interaction, base: str = "", title: str = "",
                         seed: int | None = None) -> None:
    """/generate: a tweak of a saved base, for a token that also covers **Build it** on it. The
    tweak is made first, so nobody pays when there's nothing to give them."""
    user = interaction.user
    if not bot.may_scan(user):
        await say_no_access(bot, interaction, "generate")
        return
    number = None
    if base:
        m = re.fullmatch(r"(\d{1,9})|#(\d{1,9})(?: .*)?", base)
        if m is None:
            await interaction.response.send_message(
                "Pick one of your bases from the list, or give a base's number (e.g. `12`). Leave `base` empty to "
                "tweak any of the saved ones.", ephemeral=True)
            return
        number = int(m[1] or m[2])
    try:
        made, source = await asyncio.to_thread(pick_and_tweak, bot.library, user.id, bot.is_admin(user), number,
                                               seed, title)
    except ValueError as e:
        await interaction.response.send_message(str(e), ephemeral=True)
        return
    ticket = await CHARGE(bot, interaction, "generate")
    if ticket is None:
        return
    try:
        await interaction.response.defer(thinking=True)
        png = await asyncio.to_thread(render_png_bytes, made.layout, marked=[b for pair in made.swaps for b in pair])
        view = ScanView(bot, [], made.layout.title, made.layout, user.id, ticket=ticket)
        view.sent(await interaction.followup.send(
            embed=tweaked_embed(made, source, bot.builder is not None),
            file=discord.File(io.BytesIO(png), filename="blueprint.png"), view=view))
    except BaseException:
        REFUND(bot, ticket)
        raise


def out_of_tokens(bot: BaseBot, top_up: bool = False) -> str:
    more = ("top up below" if top_up else
            f"buy more in <#{bot.shop.buy_channel_id}>" if getattr(bot, "shop", None) is not None
            else "ask an admin for more")
    return (f"You're out of tokens. {token_meaning(bot)[0].upper()}{token_meaning(bot)[1:]}: {more} "
            "(`/tokens balance` shows what you have).")


def top_up_buttons(bot: BaseBot, interaction: discord.Interaction) -> discord.ui.View | None:
    """The shop's Top up buttons, where they work: in the shop's server, once it has its prices."""
    shop = getattr(bot, "shop", None)
    if shop is None or not shop.ready or not shop.packs or interaction.guild_id != bot.shop_guild_id():
        return None
    from .buy import TopUpView

    return TopUpView(shop)


async def say_out_of_tokens(bot: BaseBot, interaction: discord.Interaction) -> None:
    view = top_up_buttons(bot, interaction)
    await interaction.response.send_message(
        out_of_tokens(bot, top_up=view is not None),
        view=view or shop_button(bot, "Buy tokens") or discord.utils.MISSING, ephemeral=True)


def free_mode(bot) -> bool:
    """FREE_SCANS_PER_DAY is on: screenshot scans cost no token (the build does)."""
    return getattr(bot, "free_scans", 0) > 0


def no_access_text(bot, what: str) -> str:
    """For someone who may not ``what`` ("scan" or "build"): they were never given tokens. With a
    shop, how to get some; without one, who to ask."""
    if getattr(bot, "shop", None) is None:
        return f"You can't {what} bases yet: ask an admin for tokens."
    spots = spots_line(bot)
    return (f"You need a token to {what} a base, and you don't have any yet. Buy some {where_to_buy(bot)} and you "
            f"get your own private channel to use the bot in. {token_meaning(bot)[0].upper()}{token_meaning(bot)[1:]}."
            + (f"\n{spots}" if spots else ""))


async def say_no_access(bot, interaction: discord.Interaction, what: str) -> None:
    """The reply to someone without tokens, with a button to the shop when there is one."""
    view = shop_button(bot, "Buy tokens")
    await interaction.response.send_message(no_access_text(bot, what), ephemeral=True,
                                            **({"view": view} if view is not None else {}))


def on_trial(bot, user: discord.abc.User) -> bool:
    """Scans on today's free allowance: free scans are on, the bot isn't open to everyone, and
    this member has no tokens, season pass or whitelist grant."""
    if not free_mode(bot) or bot.open_to_all():
        return False
    t = bot.tokens
    return not unlimited(bot, user) and t.balance(user.id) == 0 and not t.has_pass(user.id)


def shop_button(bot, label: str = "Go to the shop") -> discord.ui.View | None:
    """A link button to the shop message, when there's a shop."""
    shop = getattr(bot, "shop", None)
    if shop is None:
        return None
    view = discord.ui.View()
    view.add_item(discord.ui.Button(label=label, emoji="\N{SHOPPING TROLLEY}", url=shop._shop_link()))
    return view


def where_to_buy(bot) -> str:
    shop = getattr(bot, "shop", None)
    return f"in <#{shop.buy_channel_id}>" if shop is not None else "from an admin"


def spots_line(bot) -> str:
    """How many spots are left, when the shop limits them; "" otherwise."""
    shop = getattr(bot, "shop", None)
    return shop.spots_line() if shop is not None else ""


def trial_text(bot, user_id: int) -> str:
    """After a free scan: how many are left today, and what building it takes."""
    left = max(0, bot.free_scans - bot.members.free_used(user_id))
    spots = spots_line(bot)
    return (f"\N{SPARKLES} **Free scan**: {left} left today. Like the blueprint? A token builds it in the game "
            f"and gets you a link to copy it: buy some {where_to_buy(bot)}." + (f"\n{spots}" if spots else ""))


async def take_free_scan(bot, interaction: discord.Interaction) -> bool:
    """Use one of today's free scans; False after saying there are none left."""
    if bot.members.use_free(interaction.user.id, bot.free_scans):
        return True
    view = shop_button(bot)
    await interaction.response.send_message(
        f"You've used today's {bot.free_scans} free scan{'s' if bot.free_scans != 1 else ''}. More tomorrow, or "
        f"buy tokens {where_to_buy(bot)} to scan as much as you like and build what you scan.",
        view=view or discord.utils.MISSING, ephemeral=True)
    return False


LOW_REMINDER_DELAY = 45  # seconds after a token is spent: a scan that reads nothing gives it back first


def remind_if_low(bot: BaseBot, user_id: int) -> None:
    """Just spent their second-last token: a little later (once the scan has had its chance to
    give the token back), remind them in their channel, with Top up buttons. (Their last one is
    handled once its build is over: ``wind_down``.)"""
    shop = getattr(bot, "shop", None)
    if shop is None or bot.tokens.balance(user_id) != 1:
        return

    async def later() -> None:
        await asyncio.sleep(LOW_REMINDER_DELAY)
        try:
            await shop.remind_low(user_id)
        except Exception:  # noqa: BLE001 - only a reminder
            log.exception("reminding %s about their last token failed", user_id)

    tasks = getattr(bot, "reminders", None)
    if tasks is None:
        tasks = bot.reminders = set()
    task = asyncio.create_task(later())
    tasks.add(task)  # kept, so it isn't garbage-collected before it runs
    task.add_done_callback(tasks.discard)


async def pay_for_scan(bot: BaseBot, interaction: discord.Interaction,
                       ticket: Ticket | None = None, replay: bool = False) -> tuple[Ticket, bool] | None:
    """Before a /scan or Rescan: (the ticket it goes on, whether a token was just taken), or
    None after replying that they're out of tokens. A rescan of a paid scan whose build hasn't
    started is free, and so is a new scan while the member's last paid scan never built: its
    unused token moves to the new one. Members who don't pay (see ``pays``) never spend any.
    With free scans on (``free_mode``) only a ``replay`` scan (it takes a game account) costs a
    token: screenshot scans are free, and Build it takes the token."""
    user = getattr(interaction, "user", None)
    if user is None:
        return ticket or Ticket(), False
    if free_mode(bot) and not replay:
        if ticket is not None and not ticket.built and ticket.user == user.id:
            return ticket, False  # a rescan of a paid replay scan: still covers its build
        return Ticket(), False
    if ticket is not None and not ticket.built and (ticket.user == user.id or not pays(bot, user)):
        return ticket, False
    if not pays(bot, user):
        return Ticket(), False
    open_tickets = getattr(bot, "open_tickets", None)
    if open_tickets is None:
        open_tickets = bot.open_tickets = {}
    old = open_tickets.get(user.id)
    if old is not None and old.user == user.id and not old.built:  # its token was never used on a build
        old.user = None  # the token moves on: that scan's Build it needs a new one now
        new = open_tickets[user.id] = Ticket(user.id, carried=True)
        build_ledger(bot).note_tickets(old, new)
        return new, False
    if not bot.tokens.spend(user.id, "scan"):
        await say_out_of_tokens(bot, interaction)
        return None
    remind_if_low(bot, user.id)
    new = open_tickets[user.id] = Ticket(user.id)
    build_ledger(bot).note_tickets(new)  # its token is spent: a restart before it's built mustn't lose it
    return new, True


def has_build_left(bot: BaseBot, user_id: int) -> bool:
    """Something of theirs isn't over yet: a paid scan whose build hasn't started, a build
    running, or one starting or waiting in the queue."""
    t = getattr(bot, "open_tickets", {}).get(user_id)
    if t is not None and t.user == user_id and not t.built:
        return True
    return building(bot, user_id)


def building(bot: BaseBot, user_id: int, channel_id: int | None = None) -> bool:
    """A build of theirs, or anyone's in channel ``channel_id``, is running, starting or waiting
    in the queue."""
    if any(u == user_id and getattr(s, "busy", False) for s, u in getattr(bot, "started_by", {}).items()):
        return True
    ledger = build_ledger(bot)
    if any(b.get("user") == user_id or (channel_id is not None and b.get("channel") == channel_id)
           for b in (*ledger.running.values(), *ledger.pending.values())):
        return True
    queue = getattr(bot, "queue", None)
    return queue is not None and any(e.user == user_id and e.kind == "build" for e in queue)


async def wind_down(bot: BaseBot, user_id: int) -> None:
    """After a build: if that used up the last of their tokens, the shop thanks them and
    starts the countdown to deleting their channel."""
    shop = getattr(bot, "shop", None)
    if shop is None:
        return
    try:
        await shop.wind_down(user_id)
    except Exception:  # noqa: BLE001 - the build's result is already out
        log.exception("winding down %s's channel failed", user_id)


def refund_scan(bot: BaseBot, ticket: Ticket) -> None:
    """Give back the token just taken for a scan that read nothing."""
    bot.tokens.refund(ticket.user, "scan failed")
    if getattr(bot, "open_tickets", {}).get(ticket.user) is ticket:
        del bot.open_tickets[ticket.user]
    ticket.user = None  # refunded: its rescans and build aren't paid for any more
    build_ledger(bot).note_tickets(ticket)


class UploadedImage:
    """A screenshot uploaded before a restart, fetched again from its Discord link for a Rescan.
    The link runs out after a while: then ``read()`` raises, and they're asked to upload it again."""

    def __init__(self, bot: BaseBot, shot: Shot):
        self.bot, self.filename, self.size, self.url = bot, shot.filename, shot.size, shot.url

    async def read(self) -> bytes:
        return await self.bot.http.get_from_cdn(self.url)


class CapturedImage:
    """A screenshot the bot took itself (from a replay), standing in for an upload: scanning,
    Rescan and the scan's buttons only use ``filename``, ``size`` and ``read()``."""

    def __init__(self, data: bytes, filename: str):
        self.data, self.filename, self.size = data, filename, len(data)

    async def read(self) -> bytes:
        return self.data


async def read_layout_file(attachment) -> Layout:
    """The layout in an uploaded layout.json (/build). ValueError with what to tell the member."""
    how = ("In `layout`, attach the file from the **layout.json** button under a scan (or from the editor), or "
           "paste the editor's code in `code`.")
    if Path(attachment.filename).suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
        raise ValueError(f"`{attachment.filename}` is a picture or recording: `/scan` it first, then press "
                         "**Build it**. `/build` takes a layout.json.")
    if attachment.size > MAX_BODY:
        raise ValueError(f"`{attachment.filename}` is too big to be a layout.json. {how}")
    try:
        data = json.loads(await attachment.read())
    except (ValueError, RecursionError) as e:
        raise ValueError(f"`{attachment.filename}` isn't a layout.json. {how}") from e
    try:
        layout = Layout.from_dict(data)
    except ValueError as e:
        raise ValueError(f"`{attachment.filename}` isn't a layout.json the bot can read: {e}. {how}") from e
    if len(layout.buildings) > MAX_PIECES:
        raise ValueError("That's more pieces than a village holds.")
    return layout


SCAN_HOW = ("`/scan` needs one of these:\n"
            "\N{BULLET} **A screenshot** in `image`: the whole base, zoomed all the way out.\n"
            "\N{BULLET} **A replay link** in `replay_link`: in the game, battle log, the share icon next to "
            "**Replay**, then **Share link**.\n"
            "Town Hall 19 bases only: it's the one level the bot can read and build.")


async def scan_command(bot: BaseBot, interaction: discord.Interaction, image, replay_link: str = "", title: str = "",
                       image2=None, image3=None, image4=None) -> None:
    """/scan: a screenshot (or recording) in ``image``, or a replay link in ``replay_link``, never both."""
    link = replay_link.strip()
    images = [a for a in (image, image2, image3, image4) if a is not None]
    if images and link:
        await interaction.response.send_message(
            "Use one or the other: a **screenshot** in `image`, or a **replay link** in `replay_link`.",
            ephemeral=True)
        return
    if link:
        await replay_scan(bot, interaction, link, title.strip()[:80])
        return
    if not images:
        await interaction.response.send_message(SCAN_HOW, ephemeral=True)
        return
    trial = on_trial(bot, interaction.user)
    if trial:
        if not await take_free_scan(bot, interaction):
            return
    elif not bot.may_scan(interaction.user):
        await say_no_access(bot, interaction, "scan")
        return
    paid = await pay_for_scan(bot, interaction)
    if paid is None:
        return
    await interaction.response.defer(thinking=True)
    ok = await send_scan(bot, interaction, images, title.strip()[:80], None, *paid)
    if trial:
        await after_trial(bot, interaction, ok)


async def after_trial(bot, interaction: discord.Interaction, ok) -> None:
    """A free scan is over: given back if it read nothing, else what's left and how to build it."""
    if not ok:
        bot.members.give_back_free(interaction.user.id)
        return
    try:
        await interaction.followup.send(trial_text(bot, interaction.user.id), ephemeral=True,
                                        view=shop_button(bot, "Buy tokens") or discord.utils.MISSING)
    except discord.HTTPException:
        pass


async def replay_scan(bot: BaseBot, interaction: discord.Interaction, link: str, title: str = "") -> bool:
    """/scan with a replay link: open the replay ``link`` (the game's Share link) in the game on
    a free account's emulator, screenshot the base paused at the replay's start, and reply as
    /scan does (blueprint, Build it, Rescan). It costs what a scan costs."""
    from .replay import is_layout_link, replay_link

    admin = bot.is_admin(interaction.user)
    if is_layout_link(link):
        await interaction.response.send_message(
            "That's a **layout link**, not a replay link. There's nothing to scan: tap it in Clash of Clans and it "
            "copies the base into your layouts. To scan that base anyway, open it in the game, zoom all the way "
            "out, and send a screenshot in `image`.", ephemeral=True)
        return False
    if on_trial(bot, interaction.user):
        await interaction.response.send_message(
            "Replay links take a token (the bot opens them in the game). Free scans are for screenshots: "
            "attach one in `image` instead.", view=shop_button(bot, "Buy tokens") or discord.utils.MISSING,
            ephemeral=True)
        return False
    if not bot.may_scan(interaction.user):
        await say_no_access(bot, interaction, "scan")
        return False
    link = replay_link(link)
    if link is None:
        await interaction.response.send_message(
            "That isn't a replay link. In the game: battle log, the share icon next to **Replay**, then "
            "**Share link**. It looks like `https://link.clashofclans.com/en?action=OpenReplay&id=...`.",
            ephemeral=True)
        return False
    if bot.builder is None:
        await interaction.response.send_message("Reading replays needs the bot's emulator, which isn't set up.",
                                                ephemeral=True)
        return False
    allowed = list(pool(bot).services)  # a replay builds nothing: any account can open it
    paid = await pay_for_scan(bot, interaction, replay=True)
    if paid is None:
        return False
    ticket, charged = paid
    try:
        await interaction.response.defer(thinking=True)
        got = await replay_account(bot, interaction, allowed, admin)
    except BaseException as e:  # no account was taken yet: the token goes back, whatever it was
        if charged:
            refund_scan(bot, ticket)
        if not isinstance(e, Exception):
            raise
        log.exception("finding an account for a replay failed",
                      extra=asked_by(interaction, "a replay link scan", title))
        await _tell(ChannelReplies(interaction), False, error_text(bot, interaction.user, e)
                    + ("\n\nYour token was given back." if charged else ""))
        return False
    if got is None:  # it said why (or they left the queue)
        if charged:
            refund_scan(bot, ticket)
            await _tell(ChannelReplies(interaction), False, "Your token was given back.")
        return False
    svc, waited = got
    if waited:  # the interaction may have expired in the queue: answer in the channel instead
        interaction = ChannelReplies(interaction)
    try:
        try:
            frame = await asyncio.to_thread(svc.capture_replay, link)
            import cv2

            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise RuntimeError("couldn't save the replay's screenshot")
        except Exception as e:  # noqa: BLE001 - e.g. a frozen emulator's adb timing out: the token goes back
            if isinstance(e, (BuildNotReady, RuntimeError)):
                log.warning("couldn't open a replay on %s: %s", svc.key, e,
                            extra=asked_by(interaction, "a replay link scan", title))
                why = friendly_error(e, admin)
            else:
                log.exception("replay capture failed", extra=asked_by(interaction, "a replay link scan", title))
                why = error_text(bot, interaction.user, e)
            if charged:
                refund_scan(bot, ticket)
            await interaction.followup.send(embed=looks.error_embed(
                "Couldn't open the replay",
                f"{why}{on_account(svc, bot) if admin else ''}" + ("\n\nYour token was given back." if charged else "")))
            return False
    finally:
        free_account(bot, svc)

    where_ = on_account(svc, bot) if admin else ""
    name, said, default = "replay_link.png", f"The linked replay{where_}", "Linked replay"
    try:
        await interaction.followup.send(f"{said}, paused at its start:",
                                        file=discord.File(io.BytesIO(png.tobytes()), filename=name))
    except Exception as e:  # noqa: BLE001 - only the picture: the scan below still replies (and refunds if it must)
        log.warning("couldn't post the replay's screenshot: %s", e)
    await send_scan(bot, interaction, [CapturedImage(png.tobytes(), name)], title or default, None, *paid)
    return True


class ChannelReplies:
    """Stands in for an interaction that may have expired while its request waited in the queue
    (Discord keeps them 15 minutes): replies go through it while it still works, else to its
    channel, pinging whoever asked. Everything else is the interaction's."""

    def __init__(self, interaction):
        self._interaction = interaction
        self.followup = self
        self._expired = False

    def __getattr__(self, name):
        return getattr(self._interaction, name)

    async def send(self, content=None, *, ephemeral: bool = False, wait: bool = False, **kw):
        if not self._expired:
            try:
                return await self._interaction.followup.send(content, ephemeral=ephemeral, wait=wait, **kw)
            except discord.HTTPException as e:
                if getattr(e, "status", None) not in (401, 404):  # 401/404: the interaction's token ran out
                    raise
                self._expired = True
        user = self._interaction.user
        return await self._interaction.channel.send(f"{user.mention} {content or ''}".strip(), **kw)


async def replay_account(bot: BaseBot, interaction: discord.Interaction, targets: list[BuildService],
                         admin: bool) -> tuple[BuildService, bool] | None:
    """An account to open a replay on (reserved), and whether it had to wait for it: a free one
    whose emulator is on with the game open, else a place in the queue ahead of the builds
    waiting (a replay takes a minute or two, so it goes between builds). None after saying why
    not (every account offline, or they left the queue). ``interaction`` is deferred."""
    queue = getattr(bot, "queue", None)
    targets = [s for s in targets if s.issue is None]  # out of use after a failed share
    if not targets:
        await interaction.followup.send(out_of_use_message(bot, admin), ephemeral=True)
        return None
    # Free, and no earlier replay is waiting for it (builds waiting don't hold a replay back).
    open_ = [s for s in targets if not s.busy and not (queue is not None and queue.wanted(s, "replay"))]
    checks = None
    if open_ and pool(bot).multi:  # one whose emulator is actually on, not just one that's idle
        checks = await check_accounts(bot, open_)
        open_ = [s for s in open_ if checks.get(s, ("",))[0] == "online"]
    svc = next((s for s in open_ if s.reserve()), None)
    if svc is not None:
        return svc, False
    worth_waiting = any(s.busy or (queue is not None and queue.wanted(s, "replay")) for s in targets)
    if queue is None or not worth_waiting:
        text = (not_ready_message(targets, checks, admin) if checks
                else f"{busy_message(bot, None if len(targets) > 1 else targets[0], targets)} Try again when it's done.")
        await interaction.followup.send(text, ephemeral=True)
        return None
    svc = await wait_in_queue(bot, interaction, targets, "Replay scan", 0, True, checks=checks, kind="replay")
    return (svc, True) if svc is not None else None


async def send_scan(bot: BaseBot, interaction: discord.Interaction, images, title: str,
                    owner: int | None = None, ticket: Ticket | None = None, charged: bool = False):
    """Scan the screenshot(s) ``images`` and reply (the interaction is already deferred) with
    the blueprint, or with what went wrong; either way with a Rescan button. The buttons belong
    to ``owner`` (default: whoever started this interaction); a rescan keeps the original scanner.
    ``charged``: a token was just taken for this scan (``ticket.user``'s), given back unless
    the scan reads a base. Returns what ``_send_scan`` did: falsy if it read nothing."""
    ok = False
    try:
        ok = await _send_scan(bot, interaction, images, title, owner, ticket or Ticket())
        if ok == "saved" and charged and ticket is not None:
            # built before: the link is all they need, so this scan is free
            refund_scan(bot, ticket)
            charged = False
            try:
                await interaction.followup.send(
                    "\N{ADMISSION TICKETS} This base was built before, so the scan is free: your token was "
                    "given back. Use the saved link (**Build again** needs a token).", ephemeral=True)
            except discord.HTTPException:
                pass
    except Exception as e:  # noqa: BLE001 - anything unexpected: a reply, and the scan isn't paid for
        if not ok:  # it failed before (or while) replying with the blueprint
            log.exception("scan failed", extra=asked_by(interaction, "a scan", title))
            await _scan_went_wrong(bot, interaction, images, title, owner, ticket or Ticket(), e)
        else:
            log.exception("after a scan")
    finally:
        usage.note(bot, "scan", getattr(interaction, "user", None), ok=ok,
                   how="replay" if any(isinstance(im, CapturedImage) for im in _as_list(images)) else "screenshot")
        if ticket is not None and ticket.carried and not charged:
            ticket.carried = False  # say it once, not on every rescan
            if ok:
                try:
                    await interaction.followup.send(
                        "\N{ADMISSION TICKETS} No new token used: the unused token from your last scan covers "
                        "this one (and **Build it** on it). Your last scan's **Build it** now needs a new token.",
                        ephemeral=True)
                except discord.HTTPException:
                    pass
        if charged and ticket is not None:
            if ok:
                left = bot.tokens.balance(ticket.user)
                try:
                    await interaction.followup.send(
                        f"\N{ADMISSION TICKETS} Used 1 token: **{left}** left. It also covers **Build it** on "
                        "this scan, and rescans until then.", ephemeral=True)
                except discord.HTTPException:
                    pass
            else:
                refund_scan(bot, ticket)
                try:
                    await interaction.followup.send("Your token was given back.", ephemeral=True)
                except discord.HTTPException:
                    pass
    return ok


async def _scan_went_wrong(bot: BaseBot, interaction: discord.Interaction, images, title: str,
                           owner: int | None, ticket: Ticket, error: BaseException) -> None:
    """The reply to a scan that failed in a way nobody planned for: a plain "a problem on our
    side" (bot admins see the error), with **Rescan**."""
    images = _as_list(images)
    if owner is None:
        owner = getattr(getattr(interaction, "user", None), "id", None)
    view = ScanView(bot, images, title, owner=owner, ticket=ticket)
    text = error_text(bot, getattr(interaction, "user", None), error)
    try:
        view.sent(await interaction.followup.send(embed=looks.error_embed(
            "Couldn't scan that", f"{text}\n\n**Rescan** to try again."), view=view))
    except discord.HTTPException:
        try:
            await interaction.followup.send(text, ephemeral=True)
        except discord.HTTPException:
            pass


def scan_pictures(result) -> tuple[bytes, bytes | None]:
    """(the blueprint, the screenshot with what was read outlined on it). None for the second if it
    can't be drawn: the scan is worth having without it."""
    png = render_png_bytes(result.layout)
    if getattr(result, "frame", None) is None or getattr(result, "grid", None) is None:
        return png, None
    try:
        return png, shots.scan_picture(result.frame, result.grid, result.layout)
    except Exception:  # noqa: BLE001
        log.exception("couldn't outline a scan on its screenshot")
        return png, None


async def _send_scan(bot: BaseBot, interaction: discord.Interaction, images, title: str,
                     owner: int | None, ticket: Ticket) -> bool:
    images = _as_list(images)
    if owner is None:
        owner = getattr(getattr(interaction, "user", None), "id", None)
    view = ScanView(bot, images, title, owner=owner, ticket=ticket)
    admin = _admin(bot, getattr(interaction, "user", None))
    try:
        result = await scan_attachment(bot.scanner, images, title)
    except GridNotFound as e:
        log.info("no village grid in a scan by %s: %s", getattr(interaction, "user", None), e)
        hint = ("" if bot.scanner.corner_model is not None else
                " Only the classic green scenery can be read right now (best in edit mode).")
        why = ""
        if admin:  # the reason, and what to do about the bot: nothing a member can use
            why = f"\n\nFor admins: {e}." + (" Other sceneries need the corner model: see training/README.md."
                                             if hint else "")
        view.sent(await interaction.followup.send(embed=looks.error_embed(
            "Couldn't find the base in that picture",
            "The edges of the village aren't clear enough to line the buildings up with." + hint
            + "\n**Rescan** with a screenshot zoomed all the way out: the whole base in view, nothing open on top "
            "of it." + why), view=view))
        return False
    except ValueError as e:
        view.sent(await interaction.followup.send(embed=looks.error_embed("Can't read that", str(e)), view=view))
        return False

    if not result.layout.buildings:
        view.sent(await interaction.followup.send(embed=looks.error_embed(
            "No buildings found",
            "Found the village but couldn't read any buildings in it. **Rescan** with a sharper screenshot, zoomed "
            "all the way out." + ("\n\nFor admins: without a trained building model only walls in Village Edit Mode "
                                  "can be read (see training/README.md)." if admin else "")), view=view))
        return False
    png, outlined = await asyncio.to_thread(scan_pictures, result)
    # how the screenshots went together, and any left out
    notes = [n for n in result.notes if n.startswith(("Read ", "Screenshot "))] if len(images) > 1 else []
    saved = await asyncio.to_thread(bot.library.find, result.layout)  # built and saved before?
    view = ScanView(bot, images, title, result.layout, owner, saved, ticket)
    name = discord.utils.escape_markdown(title or Path(images[0].filename).stem)
    embed = looks.scan_embed(result.layout, name, notes, can_build=bot.builder is not None, saved=saved,
                             editor=editor_on(bot))
    blueprint = discord.File(io.BytesIO(png), filename="blueprint.png")
    if outlined is None:
        reply = {"embed": embed, "file": blueprint}
    else:
        reply = {"embeds": [embed, looks.outlines_embed("outlines.jpg", embed.colour)],
                 "files": [blueprint, discord.File(io.BytesIO(outlined), filename="outlines.jpg")]}
    view.sent(await interaction.followup.send(**reply, view=view))
    return "saved" if saved is not None else True


class CancelView(discord.ui.View):
    """The "Cancel build" button on a build's status message."""

    def __init__(self, bot: BaseBot, svc: BuildService, restored: bool = False):
        super().__init__(timeout=None)
        self.bot, self.svc = bot, svc
        # restored: registered at startup for the buttons of builds a restart stopped
        self.restored = restored
        self.cancel.custom_id = f"build:cancel:{svc.key}"[:100]  # the same after a restart
        self.cancelled_by: discord.abc.User | None = None

    @discord.ui.button(label="Cancel build", emoji="\N{OCTAGONAL SIGN}", style=discord.ButtonStyle.danger)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        if self.svc not in mine(self.bot, interaction.user):
            await interaction.response.send_message("Only whoever started it (or the bot's owner) can cancel "
                                                    "this build." if usable(self.bot, interaction.user) else
                                                    "Only the bot's owner can cancel builds.", ephemeral=True)
            return
        if self.restored:  # the build this card was for stopped when the bot restarted
            await interaction.response.send_message(
                "That build isn't running any more. If it stopped part way, `/resume` carries on from where it "
                "got to.", ephemeral=True)
            return
        if not self.svc.cancel():
            await interaction.response.send_message("That build has already finished.", ephemeral=True)
            return
        self.cancelled_by = interaction.user
        button.disabled, button.label = True, "Cancelling…"
        await interaction.response.edit_message(view=self)
        await interaction.followup.send("Stopping after the piece it's placing now.", ephemeral=True)


def build_gif(bot) -> tuple[str | None, dict]:
    """BUILD_GIF for the progress card: (its image url, send() arguments that attach it)."""
    src = getattr(bot, "build_gif", None)
    if not src:
        return None, {}
    if src.startswith(("http://", "https://")):
        return src, {}
    return "attachment://building.gif", {"file": discord.File(src, filename="building.gif")}


# Ends a build's progress message: no Cancel button, no GIF.
DONE = {"view": None, "attachments": []}

# Admin-only commands are hidden from the / menu of members without Administrator. Bot admins
# (WHITELIST_ADMINS) are checked by ID as well: this only tidies the menu.
ADMIN_ONLY = discord.Permissions(administrator=True)

# Words in an error that mean the bot's own setup went wrong (the emulator, the game account),
# which a member can't do anything about: they get FRIENDLY instead.
SETUP_WORDS = ("emulator", "adb", "device", "serial", "account", "instance", "mumu", "disconnect",
               "game isn't", "game is not", "village", "layout editor", "slot", "reload", "tray",
               "screenshot", "grid", "camera", "zoom")
FRIENDLY = ("The bot ran into a problem on its side (not with your base): try again in a little while, "
            "or tell us with `/report` if it keeps happening.")


def friendly_error(text: str, admin: bool) -> str:
    """Admins see an error as it is. Members see it as it is only when it's about their own
    layout; anything about the bot's setup becomes a plain "a problem on our side"."""
    text = str(text or "").strip()
    if admin or not text:
        return text or FRIENDLY
    low = text.lower()
    if any(w in low for w in SETUP_WORDS) or "traceback" in low or "error" in low:
        return FRIENDLY
    return text

def _admin(bot, user) -> bool:
    is_admin = getattr(bot, "is_admin", None)
    return bool(is_admin and user is not None and is_admin(user))


LIVE_EVERY = 180  # seconds between live pictures on a build's progress card


def account_name(svc: BuildService, bot) -> str:
    """The account's name for a card's footer: none. Members don't need to know the bot builds
    on game accounts in emulators (2026-12-21); bot admins have /accounts and /status."""
    return ""


def pool(bot) -> BuildPool | None:
    """The bot's accounts (a bare BuildService counts as a pool of one)."""
    b = bot.builder
    return BuildPool([b]) if isinstance(b, BuildService) else b


def usable(bot, user: discord.abc.User) -> list[BuildService]:
    """The accounts ``user`` may build, save and share on, here (in this server, or in DMs).

    Everything for BUILD_USER_IDS, WHITELIST_ADMINS and (in a server) members with a role in
    BUILD_ROLE_IDS; otherwise whatever their /whitelist grants name: their own, any role they
    have here, and this server's. Members with none of those but given tokens: every account
    (each new build costs a token; see ``pays`` and ``mine``)."""
    accounts = pool(bot)
    if accounts is None:
        return []
    everyone = list(accounts.services)
    names = _granted(bot, user)
    if names:
        return everyone if None in names else [s for s in everyone if s.name in names]
    tokens = getattr(bot, "tokens", None)
    return everyone if tokens is not None and tokens.known(user.id) else []


def _granted(bot, user: discord.abc.User) -> set[str | None]:
    """The accounts .env or /whitelist let ``user`` use for free (None in the set: all)."""
    if user.id in getattr(bot, "build_user_ids", frozenset()) | getattr(bot, "admin_ids", frozenset()):
        return {None}
    roles = {r.id for r in getattr(user, "roles", None) or []}  # a Member in a server; a plain User in DMs
    if roles & getattr(bot, "build_role_ids", frozenset()):
        return {None}
    wl = getattr(bot, "whitelist", None)
    if wl is None:
        return set()
    return wl.accounts_for(user.id, roles, getattr(getattr(user, "guild", None), "id", None))


def unlimited(bot, user: discord.abc.User) -> bool:
    """Allowed by .env or the whitelist: never spends tokens."""
    return bool(_granted(bot, user))


def pays(bot, user: discord.abc.User) -> bool:
    """Scans and new builds cost ``user`` a token: they were given tokens, and aren't allowed
    by .env or the whitelist."""
    tokens = getattr(bot, "tokens", None)
    return (tokens is not None and tokens.known(user.id) and not unlimited(bot, user)
            and not tokens.has_pass(user.id))


def mine(bot, user: discord.abc.User) -> list[BuildService]:
    """The accounts ``user`` may cancel, resume, save and share on: of those they may use, the
    ones whose newest build they started. The bot's owner (BUILD_USER_IDS) and bot admins
    (WHITELIST_ADMINS) may act on every build."""
    allowed = usable(bot, user)
    if user.id in getattr(bot, "build_user_ids", frozenset()) | getattr(bot, "admin_ids", frozenset()):
        return allowed
    started = getattr(bot, "started_by", {})
    return [s for s in allowed if started.get(s) == user.id]


def not_yours(svc: BuildService) -> str:
    return "That isn't one of your builds."


def on_account(svc: BuildService, bot) -> str:
    """" on account **x**" when the bot has several accounts, else nothing."""
    p = pool(bot)
    return f" on account **{discord.utils.escape_markdown(svc.name)}**" if p and p.multi and svc.name else ""


async def start_build(bot: BaseBot, interaction: discord.Interaction, layout: Layout, title: str,
                      resume: Resume | None = None, service: BuildService | None = None,
                      ticket: Ticket | None = None, pay: bool = True) -> bool:
    """Checks, then starts a build in the background on the first free account (or carries on
    with ``resume`` on ``service``, the account it ran on). Replies to the interaction either way.

    A new build by a member who pays (``pays``) uses ``ticket`` (the scan it came from) if
    that's theirs and hasn't built yet, else takes a token, given back if the build doesn't
    start. Carrying on with ``resume`` is free."""
    user = interaction.user
    if resume is None and pool(bot) is not None and not usable(bot, user) and getattr(bot, "shop", None):
        await interaction.response.send_message(
            "\N{HAMMER} Building it in the game takes a token: one token builds one base and gets you a link that "
            f"copies it into your game. Buy some {where_to_buy(bot)}, then scan it again in your own channel."
            + (f"\n{spots_line(bot)}" if spots_line(bot) else ""),
            view=shop_button(bot, "Buy tokens") or discord.utils.MISSING, ephemeral=True)
        return False
    if resume is None and not layout.buildings and pool(bot) is not None and usable(bot, user):
        # Never start an empty build: preflight would press Remove All on slot 3 and share nothing.
        await interaction.response.send_message("There's nothing to build: the layout is empty.", ephemeral=True)
        return False
    queue = getattr(bot, "queue", None)
    waiting = queue.find(user.id) if queue is not None else None
    if waiting is not None and pool(bot) is not None:  # before any token is taken
        await interaction.response.send_message(
            f"You already have a build waiting (**#{queue.position(waiting)}** in the queue). `/status` shows it.",
            ephemeral=True)
        return False
    starting = _starting(bot)
    if ticket is not None and resume is None and id(ticket) in starting:  # Build it pressed again
        await interaction.response.send_message("That build is already starting (or waiting in the queue).",
                                                ephemeral=True)
        return False
    if resume is None:
        fix = checks.problems(layout)
        if fix:  # before any token is taken
            await interaction.response.send_message(
                "\N{WARNING SIGN} This layout can't be built as it is:\n"
                + "\n".join(f"\N{BULLET} {p}" for p in fix)
                + ("\nFix it with **Edit** on the scan (or in the editor), then `/build code:`."
                   if getattr(bot, "editor_url", "") else "\nFix the layout.json, then `/build` it."),
                ephemeral=True)
            return False
        too_many = checks.over_limits(layout)
        if too_many:  # pieces the bot's game accounts (Town Hall 19) don't have
            await interaction.response.send_message(
                "\N{WARNING SIGN} This layout has more than a Town Hall 19 base can have (the only level the bot "
                "builds), so it can't be built as it is:\n"
                + "\n".join(f"\N{BULLET} {p}" for p in too_many[:8])
                + (f"\n\N{BULLET} …and {len(too_many) - 8} more" if len(too_many) > 8 else "")
                + ("\nMisread? Take the extras out with **Edit** on the scan (or in the editor), or **Rescan**."
                   if editor_on(bot) else "\nMisread? **Rescan**, or take the extras out of the layout.json and "
                   "`/build` it."),
                ephemeral=True)
            return False
    charged = False
    payment = None
    if pay and resume is None and pays(bot, user) and pool(bot) is not None and usable(bot, user):
        covered = ticket is not None and ticket.user == user.id and not ticket.built
        if not covered:
            if not bot.tokens.spend(user.id, "build"):
                await say_out_of_tokens(bot, interaction)
                return False
            remind_if_low(bot, user.id)
            charged = True
        payment = Payment(user.id, ticket if covered else None, charged)
        # Kept on disk until the build starts: a restart before then gives the token back.
        payment.key = build_ledger(bot).paid(user.id, title, _channel_id(interaction),
                                             ticket=ticket.id if covered else "")
    ok = False
    reserved = ticket is not None and resume is None
    was_built = ticket.built if ticket is not None else False
    if reserved:
        # Reserved now, not once the build has started (that can be minutes in the queue): a second
        # press of Build it, a Rescan or a new /scan can't use the scan's token meanwhile.
        ticket.built = True
        starting.add(id(ticket))
    mark = BUILD_PAYMENT.set(payment)  # the build's task (created in _start_build) takes it along
    try:
        ok = await _start_build(bot, interaction, layout, title, resume, service)
    finally:
        BUILD_PAYMENT.reset(mark)
        if reserved:
            starting.discard(id(ticket))
            if not ok:
                ticket.built = was_built  # released (give_back below also detaches a scan's token)
        if payment is not None and ok:
            build_ledger(bot).settled(payment.key)  # started: the token is used
        if payment is not None and not ok and payment.give_back(bot, "build didn't start") and not payment.told:
            try:
                await interaction.followup.send(GAVE_BACK, ephemeral=True)
            except discord.HTTPException:
                pass
    if ok and ticket is not None and resume is None:
        ticket.built = True
        if ticket.user is None and charged:
            ticket.user = user.id
        build_ledger(bot).note_tickets(ticket)
    if ok and charged:
        try:
            await interaction.followup.send(
                f"\N{ADMISSION TICKETS} Used 1 token: **{bot.tokens.balance(user.id)}** left.", ephemeral=True)
        except discord.HTTPException:
            pass
    return ok


def _starting(bot) -> set[int]:
    """ids of the scan tickets whose build is starting or waiting in the queue right now."""
    got = getattr(bot, "starting_tickets", None)
    if got is None:
        got = set()
        try:
            bot.starting_tickets = got
        except AttributeError:
            pass
    return got


def build_ledger(bot) -> BuildLedger:
    """What the bot remembers about builds across a restart (memory-only if it has none)."""
    got = getattr(bot, "build_state", None)
    if got is None:
        got = BuildLedger(None)
        try:
            bot.build_state = got
        except AttributeError:
            pass
    return got


def _channel_id(interaction) -> int | None:
    return getattr(interaction, "channel_id", None) or getattr(getattr(interaction, "channel", None), "id", None)


async def _start_build(bot: BaseBot, interaction: discord.Interaction, layout: Layout, title: str,
                       resume: Resume | None = None, service: BuildService | None = None) -> bool:
    accounts = pool(bot)
    if accounts is None:
        await interaction.response.send_message("Building isn't switched on for this bot.", ephemeral=True)
        return False
    allowed = usable(bot, interaction.user)
    if not allowed:
        await say_no_access(bot, interaction, "build")
        return False
    if service is not None and service not in (mine(bot, interaction.user) if resume else allowed):
        await interaction.response.send_message(not_yours(service), ephemeral=True)
        return False
    left = len(layout.buildings) - (len(resume.done) if resume else 0)
    queue = getattr(bot, "queue", None)
    if queue is not None and not (layout.buildings or resume):
        queue = None  # nothing to build (e.g. /resume with nothing stopped): just say why not
    targets = [service] if service is not None else allowed
    # A failed share took these out of use until a bot admin clears them (/fixed).
    targets = [s for s in targets if s.issue is None]
    if not targets:
        await interaction.response.send_message(
            out_of_use_message(bot, bot.is_admin(interaction.user), service), ephemeral=True)
        return False
    # Accounts this request may take now: free, and nobody in the queue is waiting for them.
    open_ = [s for s in targets if not s.busy and not (queue is not None and queue.wanted(s))]
    deferred = queued = False
    svc, checks = None, None
    if service is None and len(allowed) > 1 and open_:
        # Several accounts: send the build to one whose emulator is on with the game open,
        # not just the first one the bot isn't using (an emulator that's off fails the build).
        await interaction.response.defer(ephemeral=True, thinking=True)  # the checks take a few seconds
        deferred = True
        checks = await check_accounts(bot, open_)
        svc = next((s for s in open_ if checks.get(s, ("",))[0] == "online" and s.reserve()), None)
        if svc is None and not (queue is not None and len(open_) < len(targets)):
            await interaction.followup.send(not_ready_message(allowed, checks, bot.is_admin(interaction.user)),
                                            ephemeral=True)
            return False
    elif open_:
        # Held until run_build finishes, so setup counts as busy too.
        svc = next((s for s in open_ if s.reserve()), None)
    if svc is None:
        if queue is None:
            await _say(interaction, deferred, f"{busy_message(bot, service, allowed)} Try again when it's done.")
            return False
        svc = await wait_in_queue(bot, interaction, targets, title, left, deferred, resume is not None, checks)
        if svc is None:
            return False
        deferred = queued = True
    _job_started(bot, svc, left)
    where = f" (account {svc.name})" if accounts.multi and svc.name and bot.is_admin(interaction.user) else ""
    try:
        if not deferred:
            await interaction.response.defer(ephemeral=True, thinking=True)
        if resume:
            prepared = await asyncio.to_thread(svc.preflight_resume, resume)
        else:
            prepared = await asyncio.to_thread(svc.preflight)
    except BuildNotReady as e:
        free_account(bot, svc)
        log.warning("a build couldn't start on %s: %s", svc.key, e,
                    extra=asked_by(interaction, "starting a build", title))
        await _tell(interaction, queued,
                    f"Can't start yet{where}: {friendly_error(e, _admin(bot, interaction.user))}"
                    + await refund_lost(bot, svc, interaction.user, e))
        return False
    except Exception as e:  # noqa: BLE001 - say so, rather than leave Discord "thinking" for ever
        free_account(bot, svc)
        log.exception("getting %s ready for a build failed", svc.name or "the emulator",
                      extra=asked_by(interaction, "starting a build", title))
        await _tell(interaction, queued, f"Couldn't get the game ready{where}: "
                                         f"{friendly_error(e, _admin(bot, interaction.user))}")
        return False
    except BaseException:
        free_account(bot, svc)
        raise
    if resume:
        what = (f"having another go at the pieces it missed ({len(resume.done)} already placed)"
                if resume.finished else f"carrying on after {len(resume.done)} placed")
    else:
        what = "starting"
    cancel = CancelView(bot, svc)
    gif, gif_file = build_gif(bot)
    try:
        status = await interaction.channel.send(
            # Pinged when it comes out of the queue: they may have stopped watching.
            content=interaction.user.mention if queued else None,
            embed=looks.progress_embed(
                discord.utils.escape_markdown(title), None, interaction.user, account_name(svc, bot), gif,
                what=f"{what[0].upper()}{what[1:]}: {left} pieces to go, about "
                     f"{job_seconds(left, setup=False) / 60:.0f} min."),
            view=cancel, **gif_file,
        )
        if not queued:  # a queued request's interaction may have expired (15 min)
            await interaction.followup.send("Started: you'll be pinged here when it's done.", ephemeral=True)
    except BaseException:
        free_account(bot, svc)
        raise
    if not resume:
        bot.started_by[svc] = interaction.user.id  # who may cancel, resume, save and share it
        build_ledger(bot).starter(svc.key, interaction.user.id)
        payment = BUILD_PAYMENT.get()
        build_ledger(bot).payer(svc.key, payment.user if payment is not None else None, _channel_id(interaction))
    build_ledger(bot).run(svc.key, interaction.user.id, getattr(getattr(status, "channel", None), "id", None),
                          getattr(status, "id", None), title)  # a restart ends this card (recover_builds)
    asyncio.create_task(run_build(bot, status, layout, title, prepared, interaction.user, resume, svc, cancel))
    return True


async def _say(interaction: discord.Interaction, deferred: bool, text: str, **kw) -> None:
    """A private reply, whether or not the interaction was deferred."""
    if deferred:
        await interaction.followup.send(text, ephemeral=True, **kw)
    else:
        await interaction.response.send_message(text, ephemeral=True, **kw)


async def _tell(interaction: discord.Interaction, queued: bool, text: str) -> None:
    """Tell whoever asked. Out of the queue their interaction may have expired (Discord keeps
    them 15 minutes), so say it in the channel with a ping instead."""
    try:
        if queued:
            await interaction.channel.send(f"{interaction.user.mention} {text}")
        else:
            await interaction.followup.send(text, ephemeral=True)
    except discord.HTTPException:
        log.warning("couldn't tell %s: %s", interaction.user, text)


def _job_started(bot, svc: BuildService, pieces: int) -> None:
    jobs = getattr(bot, "jobs", None)
    if jobs is not None:
        jobs[svc] = (pieces, time.time())


def free_account(bot, svc: BuildService) -> None:
    """Release the account a request reserved, and hand it to the queue if anyone's waiting."""
    svc.release()
    jobs = getattr(bot, "jobs", None)
    if jobs is not None:
        jobs.pop(svc, None)
    kick(bot)


_pumps: set[asyncio.Task] = set()  # keeps the nudges below alive until they've run


def kick(bot) -> None:
    """Nudge the queue now (an account may have just freed up)."""
    queue = getattr(bot, "queue", None)
    if not queue:
        return
    try:
        task = asyncio.get_running_loop().create_task(pump_queue(bot))
    except RuntimeError:  # no event loop: the periodic check will get to it
        return
    _pumps.add(task)
    task.add_done_callback(_pumps.discard)


async def pump_queue(bot) -> int:
    """Give each free account to the first request in the queue that may use it. With several
    accounts, only to one whose emulator is on with the game open. Returns how many started."""
    queue, accounts = getattr(bot, "queue", None), pool(bot)
    if not queue or accounts is None:
        return 0
    handed = 0
    async with queue.lock:
        for e in queue.stuck():  # every account it could use is out of use: don't keep them waiting
            queue.drop(e, f"The bot can't do that right now (it's being fixed), so your "
                          f"{'replay' if e.kind == 'replay' else 'build'} has left the queue. Try again later.")
        for svc in accounts.services:
            if svc.busy or queue.first_for(svc) is None:
                continue
            if getattr(svc, "blocked", ""):  # a popup is over the game: every build would fail
                continue
            if accounts.multi:
                try:
                    state = (await in_thread(svc.probe, limit=PROBE_LIMIT))[0]
                except Exception:  # noqa: BLE001 - can't tell: leave it for the next check
                    continue
                if state != "online":
                    continue
            entry = queue.first_for(svc)  # again: the queue may have changed during the check
            if entry is None or not svc.reserve():
                continue
            if queue.hand(entry, svc):
                handed += 1
            else:
                svc.release()
    return handed


class LeaveQueueButton(discord.ui.DynamicItem[discord.ui.Button], template=r"build:leave:(?P<user>\d+):(?P<seq>\d+)"):
    """The "Leave queue" button. Named by who's waiting and their place's number, so it still
    answers after a restart (the queue is gone then: any token it took was given back)."""

    def __init__(self, user: int, seq: int, bot: BaseBot | None = None):
        super().__init__(discord.ui.Button(label="Leave queue", emoji="\N{DOOR}", style=discord.ButtonStyle.secondary,
                                           custom_id=f"build:leave:{user}:{seq}"))
        self.user, self.seq, self.bot = user, seq, bot

    @classmethod
    async def from_custom_id(cls, interaction: discord.Interaction, item: discord.ui.Button, match):
        return cls(int(match["user"]), int(match["seq"]), interaction.client)

    async def callback(self, interaction: discord.Interaction) -> None:
        bot = self.bot or interaction.client
        if interaction.user.id != self.user and not bot.is_admin(interaction.user):
            await interaction.response.send_message("That's someone else's place in the queue.", ephemeral=True)
            return
        entry = bot.queue.get(self.user, self.seq)
        if entry is None or not bot.queue.leave(entry):
            await interaction.response.send_message("It's not in the queue any more (it has started, already left, "
                                                    "or the bot restarted: then any token it took was given back).",
                                                    ephemeral=True)
            return
        await interaction.response.edit_message(content="You left the queue." + (
            " It didn't cost a token." if pays(bot, interaction.user) and entry.kind == "build" else ""),
            view=None)


class QueueView(discord.ui.View):
    """The "Leave queue" button on the private note that someone's build is waiting."""

    def __init__(self, bot: BaseBot, entry: Waiting):
        super().__init__(timeout=None)
        self.bot, self.entry = bot, entry
        self.leave = LeaveQueueButton(entry.user, entry.seq, bot)
        self.add_item(self.leave)


async def wait_in_queue(bot: BaseBot, interaction: discord.Interaction, targets: list[BuildService],
                        title: str, pieces: int, deferred: bool, resume: bool = False,
                        checks: dict | None = None, kind: str = "build") -> BuildService | None:
    """Join the queue for one of ``targets``, say so, and wait for an account (already
    reserved) or None if they left. One place in the queue per person for each ``kind`` (a
    build, or a replay scan, which goes ahead of the builds)."""
    queue = bot.queue
    what = "replay" if kind == "replay" else "build"
    mine_ = queue.find(interaction.user.id, kind)
    if mine_ is not None:
        await _say(interaction, deferred, f"You already have a {what} waiting (**#{queue.position(mine_)}** in the "
                                          "queue). `/status` shows it.")
        return None
    entry = queue.add(interaction.user.id, title, pieces, targets, resume, kind)
    starts, _ = plan(free_in(bot, checks), list(queue))
    start_in = starts.get(entry, (None, None))[1]
    when = f"about **{looks.minutes(start_in)}**" if start_in is not None else "as soon as the bot can build again"
    view = QueueView(bot, entry)
    if kind == "replay":
        text = (f"The bot is building right now, so your replay is **#{queue.position(entry)}** in the queue. "
                f"It goes ahead of the builds waiting and is opened as soon as one finishes, in {when}. "
                "You'll be pinged here with the scan.")
    else:
        text = (f"The bot is busy, so your build is **#{queue.position(entry)}** in the queue: it should start in "
                f"{when}. It starts by itself and you'll be pinged here; `/status` shows the queue.")
    try:
        await _say(interaction, deferred, text, view=view)
    except BaseException:
        queue.leave(entry)
        raise
    kick(bot)  # an account may have freed up in the meantime
    try:
        got = await entry.future
    except BaseException:
        f = entry.future
        if f.done() and not f.cancelled() and f.result() is not None:
            free_account(bot, f.result())  # handed an account just as the wait was cut short
        raise
    finally:
        view.stop()
        queue.leave(entry)  # if the wait was cut short
    if got is None and entry.dropped:  # the bot took it out of the queue: say why, and give the token back
        payment = BUILD_PAYMENT.get() if kind == "build" else None
        back = ""
        if payment is not None and payment.give_back(bot, "build couldn't start"):
            payment.told, back = True, f" {GAVE_BACK}"
        await _tell(interaction, True, entry.dropped + back)
    return got


def free_in(bot, checks: dict | None = None, now: float | None = None) -> dict:
    """{account: about how many seconds until it's free (0: now), or None if it can't build}
    (offline or game closed, as far as ``checks`` from check_accounts knows)."""
    now = time.time() if now is None else now
    jobs = getattr(bot, "jobs", {})
    out = {}
    for s in pool(bot).services:
        p, job = s.current, jobs.get(s)
        guess = max(60.0, job_seconds(job[0]) - (now - job[1])) if job else None
        if s.issue is not None and not s.busy:  # out of use until a bot admin clears it
            out[s] = None
        elif p is not None and not p.finished:
            eta = looks.eta_seconds(p, now)
            if eta is None:
                eta = guess if guess is not None else job_seconds(p.total - p.done, setup=False)
            out[s] = eta
        elif s.busy:
            out[s] = guess if guess is not None else BUSY_SECONDS
        elif checks and s in checks and checks[s][0] != "online":
            out[s] = None
        else:
            out[s] = 0.0
    return out


def status_embed(bot: BaseBot, user: discord.abc.User, checks: dict | None = None,
                 now: float | None = None, limit: int = 15) -> discord.Embed:
    """/status: each account with its progress and wait, and the queue."""
    now = time.time() if now is None else now
    entries = list(bot.queue)
    free = free_in(bot, checks, now)
    starts, after = plan(free, entries)
    jobs = getattr(bot, "jobs", {})
    rows = [(name, "building" if state == "busy" and s in jobs else state, detail, free[s], after[s])
            for s, (name, state, detail) in zip(pool(bot).services, account_rows(bot, checks))]
    multi = pool(bot).multi
    queue = []
    for e in entries[:limit]:
        svc, start_in = starts.get(e, (None, None))
        queue.append((discord.utils.escape_markdown(e.title), e.pieces, start_in,
                      discord.utils.escape_markdown(svc.name or "main") if multi and svc is not None
                      and getattr(bot, "is_admin", lambda u: False)(user) else "",
                      e.user == user.id))
    return looks.status_embed(rows, queue, more=max(0, len(entries) - limit),
                              show_accounts=bool(getattr(bot, "is_admin", lambda u: False)(user)))


def busy_message(bot: BaseBot, service: BuildService | None = None,
                 allowed: list[BuildService] | None = None) -> str:
    """Why a request was turned away: ``service`` (one account) is busy, or all of them are
    (all of ``allowed``, the ones this person may use, when given)."""
    accounts = pool(bot)
    allowed = allowed or accounts.services
    if service is None and len(allowed) > 1:
        return "The bot is busy with other builds."
    svc = service or allowed[0]
    p = svc.current
    if p is not None and not p.finished:
        return f"A build is already running ({p.line()})."
    return "The bot is busy right now (getting ready for a build, or saving and sharing one)."


async def run_build(bot: BaseBot, status: discord.Message, layout: Layout, title: str, prepared,
                    user: discord.abc.User, resume: Resume | None = None, svc: BuildService | None = None,
                    cancel: "CancelView | None" = None) -> None:
    svc = svc or pool(bot).services[0]
    stuck = None
    try:
        await _run_build(bot, svc, status, layout, title, prepared, user, resume, cancel)
    except BuildStalled as e:  # its card says so already
        stuck = e.task
    finally:
        build_ledger(bot).ran(svc.key)
        free_when_done(bot, svc, stuck)  # the reservation start_build took
        if cancel is not None:
            cancel.stop()
        await wind_down(bot, user.id)


STALL_AFTER = 15 * 60  # seconds a build may go without logging anything (a piece takes seconds)
STALL_LOOK = 15  # seconds between looks
STALL_GRACE = 60  # seconds a stalled build gets to stop by itself before it's given up on


class BuildStalled(Exception):
    """A build stopped getting anywhere. ``task``: its thread, which may never end."""

    def __init__(self, task: asyncio.Future):
        super().__init__("the build stopped responding")
        self.task = task


async def in_thread(work, *args, limit: float) -> object:
    """``work(*args)`` in a thread, for ``limit`` seconds at most: then Overdue, with the thread
    (which can't be stopped) still going."""
    task = asyncio.ensure_future(asyncio.to_thread(work, *args))
    done, _ = await asyncio.wait({task}, timeout=limit)
    if not done:
        raise Overdue(task)
    return task.result()


class Overdue(Exception):
    def __init__(self, task: asyncio.Future):
        super().__init__("it stopped answering")
        self.task = task


async def build_or_stall(svc: BuildService, *args) -> object:
    """``svc.build(*args)`` in a thread. BuildStalled if it goes quiet for STALL_AFTER: it's told
    to stop, which a build that's only going round in circles does."""
    task = asyncio.ensure_future(asyncio.to_thread(svc.build, *args))
    while True:
        done, _ = await asyncio.wait({task}, timeout=STALL_LOOK)
        if done:
            return task.result()
        if svc.quiet_for > STALL_AFTER:
            svc.cancel()
            await asyncio.wait({task}, timeout=STALL_GRACE)
            if task.done() and not isinstance(task.exception(), BuildCancelled):
                return task.result()  # it finished (or failed) after all
            raise BuildStalled(task)


def free_when_done(bot, svc: BuildService, task: asyncio.Future | None = None) -> None:
    """``free_account``, but not while a thread that hung (``task``) may still be using the
    emulator: the account stays taken until it ends (or the bot restarts)."""
    if task is None:
        free_account(bot, svc)
        return

    def ended(t: asyncio.Future) -> None:
        if not t.cancelled():
            t.exception()  # looked at, so asyncio doesn't log it as forgotten
        free_account(bot, svc)

    task.add_done_callback(ended)


async def _run_build(bot: BaseBot, svc: BuildService, status: discord.Message, layout: Layout, title: str,
                     prepared, user: discord.abc.User, resume: Resume | None = None,
                     cancel: "CancelView | None" = None) -> None:
    name = discord.utils.escape_markdown(title)
    payment = BUILD_PAYMENT.get()  # None for /resume and for members who don't pay
    account = account_name(svc, bot)
    again = "/resume"
    gif = build_gif(bot)[0]  # already attached to the status message, if it's a file
    admin = _admin(bot, user)
    svc.quick_fill = bool(getattr(bot, "auto_share", False))  # the save puts down what's left

    async def keep_posting() -> None:
        last_live = time.monotonic()
        live = False  # the card shows a live picture (instead of the gif)
        while True:  # the card shows elapsed time, so it changes every time
            await asyncio.sleep(20)
            p = svc.current
            if p is None or p.finished or svc.cancelling:
                continue
            embed = looks.progress_embed(name, p, user, account, gif)
            extra = {}
            if time.monotonic() - last_live >= LIVE_EVERY:
                last_live = time.monotonic()
                jpg = p.picture() if hasattr(p, "picture") else None
                if jpg:
                    extra["attachments"] = [discord.File(io.BytesIO(jpg), filename="live.jpg")]
                    live = True
            if live:
                embed.set_image(url="attachment://live.jpg")
            try:
                await status.edit(embed=embed, **extra)
            except discord.HTTPException:
                pass

    ticker = asyncio.create_task(keep_posting())
    try:
        outcome = await build_or_stall(svc, layout, None, prepared, resume)
    except BuildStalled as e:
        hung = not e.task.done()
        log.error("the build on %s stopped responding%s", svc.key, " and can't be stopped" if hung else "",
                  extra=build_details(svc, status, user, title))
        back = _give_back_if_nothing_placed(bot, svc, payment)
        if svc.current is not None:
            svc.current.finished = True  # shown as busy from now on, not as building
        await _end_card(status, user, embed=looks.stopped_embed(name, (
            f"The build stopped responding, so it was ended. The bot's owner has been told.\n\n`{again}` carries on "
            f"from where it got to, once the bot is free again.{back}"), cancelled=False),
            ping=_stopped_ping(name, back, payment))
        await tell_admins(bot, f"\N{WARNING SIGN} The build on {svc.key} did nothing for {STALL_AFTER // 60} minutes, so "
                               "it was ended. " + ("Its emulator is still not answering, so the account isn't used "
                                                   "until it does: restart that emulator, then the bot if the account "
                                                   "stays busy." if hung else "Check its emulator."))
        raise
    except BuildCancelled:
        p = svc.current
        got = f" after {p.done} of {p.total} pieces" if p is not None and p.total else ""
        by = f" by {cancel.cancelled_by.mention}" if cancel is not None and cancel.cancelled_by else ""
        await _end_card(status, user, embed=looks.stopped_embed(name, (
            f"Cancelled{by}{got}. Nothing was saved: what's placed stays in the layout until the next build "
            f"clears it.\n`{again}` carries on from where it stopped.")))
        return
    except RuntimeError as e:
        log.warning("a build didn't start: %s", e, exc_info=e, extra=build_details(svc, status, user, title))
        back = _give_back_if_nothing_placed(bot, svc, payment)
        await _end_card(status, user, embed=looks.stopped_embed(
            name, f"Didn't start: {friendly_error(e, admin)}{back}", cancelled=False),
            ping=_stopped_ping(name, back, payment))
        return
    except Exception as e:  # noqa: BLE001 - report anything to the channel
        log.exception("build failed", extra=build_details(svc, status, user, title))
        back = _give_back_if_nothing_placed(bot, svc, payment)
        text = (f"{e}\n\nSort that out in the game, then use `{again}` to carry on from where it got to."
                if admin else f"{friendly_error(e, False)}\n\n`{again}` carries on from where it got to.")
        await _end_card(status, user, embed=looks.stopped_embed(name, text + back, cancelled=False),
                        ping=_stopped_ping(name, back, payment))
        return
    finally:
        ticker.cancel()
    try:  # for its Save & share button, which works from the run folder (also after a restart)
        (Path(outcome.out_dir) / "title.txt").write_text(title, encoding="utf-8")
    except (OSError, TypeError):
        pass
    auto = getattr(bot, "auto_share", False)
    link, share_error, leftovers = None, None, []
    if auto:  # save and share it now, while the account is still reserved for this build
        try:
            await status.edit(**DONE, embed=looks.sharing_embed(name, outcome.minutes))
        except discord.HTTPException:
            pass
        before = svc.issue
        context = share_context("auto share after a build", getattr(status, "channel", None), user, status, title)
        try:
            link = await asyncio.to_thread(svc.share, True, context)
        except Exception as e:  # noqa: BLE001 - the result still goes out, with the button to try again
            log_failed_save(svc, e, context)
            share_error = friendly_error(str(e) or type(e).__name__, admin)
            if isinstance(e, LayoutNotFinished):  # a layout problem: the account stays in use
                share_error = (f"{e}" if admin else UNFINISHED_NOTE)
                await tell_unfinished(bot, svc, user, title, e)
            elif svc.issue is not None and svc.issue is not before:
                share_error += SHARE_FAILED_NOTE
                await report_share_failure(bot, svc)
        leftovers = list(getattr(svc, "last_leftovers", None) or [])
        if link:
            build_ledger(bot).take_payer(svc.key)  # saved: they have what they paid for
            await remember_link(bot, layout, link, title, user.id, outcome.final_png,
                                build_numbers(outcome, leftovers))
    try:
        await status.edit(**DONE, embed=discord.Embed(
            title=looks.fit(f"\N{WHITE HEAVY CHECK MARK} Built {name}"), colour=looks.GOOD,
            description=f"Done in {looks.minutes(outcome.minutes * 60)}. Results below \N{DOWNWARDS BLACK ARROW}"))
    except discord.HTTPException:  # the card was deleted: the result below still goes out
        pass
    numbers = build_numbers(outcome, leftovers)
    picture, targets = await asyncio.to_thread(result_pictures, outcome)

    def result() -> dict:  # fresh files for each try
        files = [discord.File(io.BytesIO(picture), filename="result.jpg"),
                 discord.File(io.BytesIO(targets), filename="targets.jpg"),
                 discord.File(io.BytesIO(outcome.summary.encode()), filename="summary.txt")]
        view = (ResultView(bot, link, title, picture, numbers) if link else
                SaveShareView(bot, svc, layout, title, outcome.final_png, again=share_error is not None,
                              numbers=numbers, run=Path(outcome.out_dir).name))
        return {"files": files, "view": view, "embeds": [
            looks.result_embed(name, outcome, account, link=link, leftovers=leftovers, share_error=share_error,
                               auto=auto, admin=_admin(bot, user)),
            looks.targets_embed(outcome.report.steps, "targets.jpg", getattr(outcome, "rechecked", None) is not None)]}

    await _post(status, user, result)


RESULT_PICTURE = "result.jpg"  # in a build's folder: the finished base without the scenery round it


def result_pictures(outcome) -> tuple[bytes, bytes]:
    """(the finished base, the same with where each piece belongs), cut out of the scenery; the
    whole screenshots if that can't be done. The first is kept for the build's share card."""
    grid, layout = getattr(outcome, "grid", None), getattr(outcome, "layout", None)
    if grid is None or layout is None:
        return outcome.final_png, outcome.overlay_png
    try:
        frame = shots.read(outcome.final_png)
        picture = shots.result_picture(frame, grid)
        targets = shots.targets_picture(frame, grid, layout, outcome.report.steps)
    except Exception:  # noqa: BLE001 - the result matters more than how it looks
        log.exception("couldn't cut the village out of a build's screenshot")
        return outcome.final_png, outcome.overlay_png
    try:
        (Path(outcome.out_dir) / RESULT_PICTURE).write_bytes(picture)
    except (OSError, TypeError) as e:
        log.warning("couldn't keep a build's picture: %s", e)
    return picture, targets


def card_picture(svc: BuildService, run: str | None, screenshot: bytes | None) -> bytes | None:
    """What a build's share card shows: its picture without the scenery, or ``screenshot`` when
    there's none (builds from before 2026-12-25)."""
    d = svc.run_dir(run) if run else None
    try:
        return (d / RESULT_PICTURE).read_bytes() if d is not None else screenshot
    except OSError:
        return screenshot


async def _post(status, user: discord.abc.User, make) -> bool:
    """Post ``make()`` (send() arguments) with a ping in the build's channel; if that's gone
    (deleted, or the bot can't post there any more), DM it to ``user`` instead."""
    channel = getattr(status, "channel", None)
    try:
        await channel.send(user.mention, **make())
        return True
    except (discord.HTTPException, AttributeError):
        log.warning("couldn't post a build's result in its channel; DMing %s instead", getattr(user, "id", user))
    try:
        await user.send(**make())
        return True
    except (discord.HTTPException, AttributeError):
        log.warning("couldn't DM a build's result to %s either", getattr(user, "id", user))
        return False


async def _end_card(status, user: discord.abc.User, embed: discord.Embed, ping: str = "") -> None:
    """Show how a build ended on its progress card, or (the card was deleted) post it instead.
    ``ping``: also said in the channel with a ping, as Discord tells nobody about an edited card."""
    try:
        await status.edit(**DONE, embed=embed)
    except discord.HTTPException:
        await _post(status, user, lambda: {"embed": embed})  # that pings them too
        return
    if not ping:
        return
    try:
        await status.channel.send(f"{user.mention} {ping}")
    except (discord.HTTPException, AttributeError):
        await _post(status, user, lambda: {"embed": embed})


def _stopped_ping(name: str, back: str, payment: Payment | None) -> str:
    """The ping when a problem stopped a build. ``back``: _give_back_if_nothing_placed's note."""
    if back:
        return f"Your build of **{name}** stopped because of a problem before anything was placed. {GAVE_BACK}"
    return (f"Your build of **{name}** stopped because of a problem. `/resume` carries on from where it got to"
            + (" for free. If the game lost the pieces, `/resume` finds out and gives your token back."
               if payment is not None else "."))


async def refund_lost(bot: BaseBot, svc: BuildService, user: discord.abc.User, error: BaseException) -> str:
    """``error`` says the game closed and lost the build in slot 3 (SlotGone): give whoever paid for
    it their token back, once. Returns " <note>" for ``user``, who asked; if someone else paid, they're
    told in the channel they built in."""
    if not isinstance(error, SlotGone):
        return ""
    paid = build_ledger(bot).take_payer(svc.key)
    if paid is None or not bot.tokens.known(paid["user"]):
        return ""
    bot.tokens.refund(paid["user"], "build lost when the game closed")
    if paid["user"] == user.id:
        return f" {GAVE_BACK}"
    await _post_in(bot, paid.get("channel"), f"<@{paid['user']}> The game closed and lost the pieces of your build, so "
                                             f"it can't carry on. {GAVE_BACK}")
    return " The token it cost was given back to the member who paid."


def _give_back_if_nothing_placed(bot: BaseBot, svc: BuildService, payment: Payment | None) -> str:
    """A build that failed before placing anything doesn't keep its token: " <note>" if given back."""
    p = svc.current
    if payment is None or (p is not None and p.done):
        return ""
    if not payment.give_back(bot, "build failed"):
        return ""
    build_ledger(bot).take_payer(svc.key)
    return f"\n\n\N{ADMISSION TICKETS} {GAVE_BACK}"


class SaveShareButton(discord.ui.DynamicItem[discord.ui.Button],
                      template=r"build:save:(?P<run>[\w.-]+):(?P<account>.*)"):
    """The "Save & share" button under a finished build: saves the layout (on the account that
    built it) and posts its link, only while slot 3 still holds that build. It's named by the
    build's run folder and account, and reads the layout, title and screenshot from the run
    folder, so it keeps working after a restart."""

    def __init__(self, run: str, account: str = "", label: str = "Save & share", bot: BaseBot | None = None):
        custom_id = f"build:save:{run}:{account}"
        if len(custom_id) > 100:  # Discord's limit: leave the account out (found by its run folder)
            custom_id = f"build:save:{run}:"
        super().__init__(discord.ui.Button(label=label, emoji="\N{LINK SYMBOL}", style=discord.ButtonStyle.success,
                                           custom_id=custom_id))
        self.run, self.account, self.bot = run, account, bot

    @classmethod
    async def from_custom_id(cls, interaction: discord.Interaction, item: discord.ui.Button, match):
        return cls(match["run"], match["account"], item.label or "Save & share", interaction.client)

    async def callback(self, interaction: discord.Interaction) -> None:
        bot = self.bot or interaction.client
        accounts = pool(bot)
        if accounts is None:
            await interaction.response.send_message("Building isn't switched on for this bot.", ephemeral=True)
            return
        svc = (next((s for s in accounts.services if s.key == self.account), None) if self.account else None) or \
            next((s for s in accounts.services if s.run_dir(self.run) is not None), None)
        if svc is None:
            await interaction.response.send_message(f"That build isn't kept any more. {NOT_IN_SLOT_HINT}",
                                                    ephemeral=True)
            return
        layout, title, screenshot, numbers = saved_build(svc, self.run)
        if await share_layout(bot, interaction, save=True, service=svc, layout=layout, title=title,
                              screenshot=screenshot, numbers=numbers, run=self.run):
            self.item.disabled = True
            self.item.label = "Saved"
            try:
                await interaction.message.edit(view=self.view)
            except (discord.HTTPException, AttributeError):
                pass


def saved_build(svc: BuildService, run: str) -> tuple[Layout | None, str, bytes | None, "BuildNumbers"]:
    """(layout, title, screenshot, numbers) of a finished build, from its run folder."""
    d = svc.run_dir(run)
    if d is None:
        return None, "", None, BuildNumbers()
    try:
        layout = Layout.load(d / "layout.json")
    except Exception:  # noqa: BLE001 - the link can still be shared, just not kept with the layout
        layout = None
    try:
        title = (d / "title.txt").read_text(encoding="utf-8").strip()
    except OSError:
        title = ""
    title = title or getattr(layout, "title", "") or f"build {run}"
    try:
        screenshot = (d / "final.png").read_bytes()
    except OSError:
        screenshot = None
    numbers = BuildNumbers()
    try:
        steps = [StepResult(**st) for st in json.loads((d / "report.json").read_text(encoding="utf-8")).get("steps") or []]
        filled = d / "filled.json"  # not there if the build had no fill
        extra = checks.unplanned(layout, steps, [StepResult(**st) for st in json.loads(filled.read_text(encoding="utf-8"))]
                                 if filled.exists() else None)
        numbers = count_pieces(steps, extra)
        numbers.minutes = json.loads((d / "outcome.json").read_text(encoding="utf-8")).get("minutes")
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return layout, title, screenshot, numbers


class SaveShareView(discord.ui.View):
    """Under a finished build that isn't shared yet: the **Save & share** button (SaveShareButton)."""

    def __init__(self, bot: BaseBot, svc: BuildService | None = None, layout: Layout | None = None,
                 title: str = "", screenshot: bytes | None = None, again: bool = False,
                 numbers: "BuildNumbers | None" = None, run: str = ""):
        super().__init__(timeout=None)  # the button names its build: it works as long as slot 3 holds it
        self.bot, self.svc, self.layout, self.title = bot, svc, layout, title
        self.numbers, self.screenshot = numbers, screenshot
        self.button = SaveShareButton(run or "unknown", svc.key if svc is not None else "",
                                      "Try Save & share again" if again else "Save & share", bot)
        self.save_share = self.button.item
        self.add_item(self.button)


# A Save & share button whose build isn't in slot 3 any more: saving now would save another base.
NOT_IN_SLOT_HINT = "Start a new build to get a link."
NOT_IN_SLOT = ("This build isn't in the game any more (the game closed, or the bot has been used for something else "
               "since), so saving now would save a different base. " + NOT_IN_SLOT_HINT)


async def share_layout(bot: BaseBot, interaction: discord.Interaction, save: bool,
                       service: BuildService | None = None, layout: Layout | None = None,
                       title: str = "", screenshot: bytes | None = None,
                       numbers: "BuildNumbers | None" = None, run: str | None = None) -> bool:
    """Save (optionally) and share slot 3 on ``service``'s account (default: the account with
    the newest build). With ``save`` and ``layout`` (what was built there) the link is kept for
    later scans of the same base. With ``run`` (a Save & share button's build), only while slot 3
    still holds that build."""
    accounts = pool(bot)
    if not usable(bot, interaction.user):
        await interaction.response.send_message("You don't have access to saving and sharing.", ephemeral=True)
        return False
    allowed = mine(bot, interaction.user)
    if not allowed:
        await interaction.response.send_message("You can only save and share your own builds, and you haven't "
                                                "started one.", ephemeral=True)
        return False
    if service is not None and service not in allowed:
        await interaction.response.send_message(not_yours(service), ephemeral=True)
        return False
    svc = service or BuildPool(allowed).last_built()
    if svc.issue is not None:
        await interaction.response.send_message(
            "That build's account is out of use until the bot's owner sorts out a problem with it. Your layout is "
            "kept: try again later." + (f" (Account {svc.key}: `/fixed` puts it back.)"
                                        if bot.is_admin(interaction.user) else ""), ephemeral=True)
        return False
    if not svc.reserve():
        await interaction.response.send_message(f"{busy_message(bot, svc)} Try again when it's done.", ephemeral=True)
        return False
    if run is not None and not svc.holds(run):  # checked once reserved: nothing else can change it now
        free_account(bot, svc)
        await interaction.response.send_message(NOT_IN_SLOT, ephemeral=True)
        return False
    before = svc.issue
    context = share_context("Save & share button" if save else "/share", getattr(interaction, "channel", None),
                            interaction.user, getattr(interaction, "message", None), title)
    try:
        await interaction.response.defer(thinking=True)
        link = await asyncio.to_thread(svc.share, save, context)
    except Exception as e:
        flagged = svc.issue is not None and svc.issue is not before
        log_failed_save(svc, e, context)
        if isinstance(e, SlotUnsure):  # the game was closed since: nothing was saved, the account stays in use
            await interaction.followup.send((NOT_IN_SLOT if isinstance(e, SlotGone) else str(e))
                                            + await refund_lost(bot, svc, interaction.user, e))
            return False
        if isinstance(e, LayoutNotFinished):  # a layout problem: the account stays in use
            admin = _admin(bot, interaction.user)
            await interaction.followup.send(f"Can't save and share yet: {e if admin else UNFINISHED_NOTE}")
            await tell_unfinished(bot, svc, interaction.user, title, e)
            return False
        await interaction.followup.send(f"Can't {'save and ' if save else ''}share yet: "
                                        f"{friendly_error(str(e) or type(e).__name__, _admin(bot, interaction.user))}"
                                        + (SHARE_FAILED_NOTE if flagged else ""))
        if flagged:
            await report_share_failure(bot, svc)
        return False
    finally:
        free_account(bot, svc)
    if save:
        build_ledger(bot).take_payer(svc.key)  # saved: they have what they paid for
        await remember_link(bot, layout, link, title, interaction.user.id, screenshot, numbers)
    where = f"Account {svc.name} · layout slot {svc.SHARE_SLOT}" if accounts.multi and svc.name and \
        bot.is_admin(interaction.user) else ""
    leftovers = list(getattr(svc, "last_leftovers", None) or []) if save else []
    view = (ResultView(bot, link, title, card_picture(svc, run, screenshot), numbers) if save and screenshot
            else link_view(link))
    await interaction.followup.send(embed=looks.link_embed(link, where, save, leftovers), view=view)
    return True


@dataclass
class BuildNumbers:
    """How a build went, in numbers: for the member's history and the share card."""
    minutes: float | None = None
    on_target: int | None = None
    pieces: int | None = None


def count_pieces(steps, extra) -> BuildNumbers:
    """``extra``: pieces the blueprint didn't have (checks.unplanned). They're in free space, so they
    count as off target, as on the result card."""
    if not steps:
        return BuildNumbers()
    return BuildNumbers(None, sum(1 for st in steps if st.status in ("placed", "corrected")),
                        len(steps) + sum(extra.values()))


def build_numbers(outcome, leftovers=None) -> BuildNumbers:
    steps = getattr(getattr(outcome, "report", None), "steps", None) or []
    numbers = count_pieces(steps, checks.unplanned(getattr(outcome, "layout", None), steps,
                                                   getattr(outcome, "filled", None), leftovers))
    numbers.minutes = getattr(outcome, "minutes", None)
    return numbers


async def remember_link(bot: BaseBot, layout: Layout | None, link: str, title: str, user_id: int,
                        screenshot: bytes | None, numbers: BuildNumbers | None = None) -> None:
    """Keep a saved layout with its link (``bot.library``), so later scans of the same base get
    the link without building it again; and in the member's own history (``/mybases``)."""
    n = numbers or BuildNumbers()
    try:
        bot.members.record_build(user_id, title, link, n.minutes, n.on_target, n.pieces)
    except Exception:  # noqa: BLE001 - only their history
        log.exception("couldn't add the build to %s's history", user_id)
    library = getattr(bot, "library", None)
    if layout is None or not layout.buildings or library is None:
        return
    try:
        await asyncio.to_thread(library.save, layout, link, title, user_id, screenshot=screenshot)
    except Exception:  # noqa: BLE001 - the link still goes out; only remembering it failed
        log.exception("couldn't keep the saved layout's link")


class ResultView(discord.ui.View):
    """Under a finished, shared build: **Open in Clash of Clans**, and **Share card**: a picture
    of the build with how it went and where to get the bot, to post anywhere."""

    def __init__(self, bot: BaseBot, link: str, title: str, screenshot: bytes | None,
                 numbers: BuildNumbers | None = None):
        super().__init__(timeout=24 * 3600)
        self.bot, self.link, self.title, self.screenshot = bot, link, title, screenshot
        self.numbers = numbers or BuildNumbers()
        if link and link.startswith(("http://", "https://")):
            self.add_item(discord.ui.Button(label="Open in Clash of Clans", url=link, emoji="\N{CROSSED SWORDS}"))
        if not screenshot:  # no picture of the build to make a card from
            self.remove_item(self.card)

    @discord.ui.button(label="Share card", emoji="\N{FRAME WITH PICTURE}", style=discord.ButtonStyle.secondary)
    async def card(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer(ephemeral=True, thinking=True)
        n = self.numbers
        url = getattr(self.bot, "share_url", "")
        png = await asyncio.to_thread(brag.card_png, self.screenshot, self.title, n.minutes, n.on_target,
                                      n.pieces, url)
        await interaction.followup.send(
            share_text(self.link, url), ephemeral=True,
            file=discord.File(io.BytesIO(png), filename="mimikyu-base.png"))
        usage.note(self.bot, "card", interaction.user)


def share_text(link: str, url: str = "") -> str:
    """What to post with the share card (ready to copy)."""
    return ("\N{FRAME WITH PICTURE} Save the picture and post it in clan chat, or anywhere. Ready to copy:\n"
            f"```\nCopied this base with Mimikyu \N{GHOST} {link}" + (f"\nGet it: {url}" if url else "") + "\n```")


def link_view(link: str | None) -> discord.ui.View:
    """A button straight into the game, for a share link."""
    view = discord.ui.View()
    if link and link.startswith(("http://", "https://")):
        view.add_item(discord.ui.Button(label="Open in Clash of Clans", url=link, emoji="\N{CROSSED SWORDS}"))
    return view


def accounts_text(bot: BaseBot, checks: dict | None = None) -> str:
    """One line per account: its name and what it's doing."""
    lines = []
    for name, state, p in account_rows(bot, checks):
        if state == "building":
            state = f"building: {p.line()}" if p is not None else "building"
        elif state == "busy":
            state = "busy (setting up, saving or sharing)"
        elif state in ("offline", "no_game", "blocked"):
            state = f"{ {'offline': 'offline', 'no_game': 'game closed'}.get(state, 'stuck on a popup')} ({p})"
        elif state == "issue":
            state = f"out of use after a failed share ({p}): `/fixed` once it's sorted"
        lines.append(f"\N{BULLET} **{discord.utils.escape_markdown(name)}**: {state}")
    return "\n".join(lines)


def not_ready_message(allowed: list[BuildService], checks: dict, admin: bool = True) -> str:
    """Why no account could take a new build: each one busy, offline or with the game closed
    (for bot admins; others are just told to try again later)."""
    if not admin:
        return "The bot can't start a build right now. Try again in a few minutes."
    why = []
    for s in allowed:
        name = f"**{discord.utils.escape_markdown(s.name or 'main')}**"
        state, reason = checks.get(s, ("busy", ""))
        if s.issue is not None and not s.busy:
            why.append(f"{name} is out of use after a failed share (`/fixed` puts it back)")
        elif s.busy or state == "busy":
            why.append(f"{name} is busy")
        elif state == "no_game":
            why.append(f"{name} has the game closed")
        elif state == "blocked":
            why.append(f"{name} is stuck on a popup ({reason})")
        elif state == "offline":
            why.append(f"{name} is offline ({reason})" if reason else f"{name} is offline")
        else:  # was ready a moment ago, but another build took it first
            why.append(f"{name} was just taken")
    return ("No account is ready for a build right now: " + "; ".join(why) + ". Start an emulator with the "
            "game open (or wait for a build to finish), then try again. `/accounts` shows each one.")


WATCH_EVERY = 300  # seconds between the watchdog's looks at idle accounts
WATCH_WORDS = {"offline": "is offline", "no_game": "has the game closed", "blocked": "is stuck on a popup"}


PROBE_LIMIT = 90  # seconds a look at an account may take (each adb command in it has its own, shorter limit)
HEAL_LIMIT = 300  # and opening or reloading its game


async def watchdog(bot: BaseBot) -> None:
    """Every few minutes: look at each idle account's emulator. A closed game is opened again
    and a "disconnected" dialog answered with Reload game; an account that goes offline (or
    whose game won't open, or is behind a popup like a maintenance break) gets the bot admins a
    DM, once per change."""
    accounts_seen: dict = {}
    disk_seen: dict = {}
    while True:
        await asyncio.sleep(WATCH_EVERY)
        for look, seen in ((watch_once, accounts_seen), (watch_disk, disk_seen)):
            try:
                await look(bot, seen)
            except Exception:  # noqa: BLE001 - never let the watchdog die
                log.exception("watchdog")


async def watch_disk(bot: BaseBot, seen: dict, now: float | None = None) -> None:
    """Once a day clear out old builds' debug pictures (KEEP_DEBUG_DAYS), and DM the bot admins,
    once, when the disk gets too full to build (MIN_FREE_GB). ``seen``: kept between looks."""
    if pool(bot) is None:
        return
    now = time.time() if now is None else now
    if now - seen.get("tidied", 0) >= 86400:
        seen["tidied"] = now
        for root in stats_roots(bot):
            runs, freed = await asyncio.to_thread(disk.tidy, root, getattr(bot, "keep_debug_days", 0), now)
            if runs:
                log.info("cleared %d old builds' debug pictures: %.1f GB freed", runs, freed / disk.GB)
    svc = pool(bot).services[0]
    free = await asyncio.to_thread(disk.free_gb, svc.out_root)
    low = free < svc.min_free_gb
    if low and not seen.get("low"):
        await tell_admins(bot, f"\N{WARNING SIGN} The bot's disk is nearly full: {free:.1f} GB left. No build starts "
                               f"until there's {svc.min_free_gb:g} GB free (MIN_FREE_GB in .env).")
    elif seen.get("low") and not low:
        await tell_admins(bot, f"\N{WHITE HEAVY CHECK MARK} The bot's disk has room again: {free:.1f} GB free.")
    seen["low"] = low


async def watch_once(bot: BaseBot, last: dict) -> list[tuple[str, str]]:
    """One look (see watchdog). ``last``: {service: state} from the previous look, updated.
    Returns the (account, state) changes the admins were told about."""
    accounts = pool(bot)
    if accounts is None:
        return []
    told = []
    checks = await check_accounts(bot)
    for svc, (state, why) in checks.items():
        try:  # one account going wrong mustn't stop the look at the others
            state, why = await _heal(bot, svc, state, why)
        except Overdue as e:
            log.warning("watchdog: %s: %s", svc.name or "the emulator", e)
            state, why = "offline", str(e)
        except Exception:  # noqa: BLE001
            log.exception("watchdog: looking after %s failed", svc.name or "the emulator")
            state, why = "offline", "couldn't check it"
        before = last.get(svc)
        last[svc] = state
        if state in WATCH_WORDS and before != state:
            name = svc.name or "The emulator"
            told.append((name, state))
            await tell_admins(bot, f"\N{WARNING SIGN} {name} {WATCH_WORDS[state]}" + (f": {why}" if why else "")
                              + ". Builds on it can't start until it's back.")
        elif before in WATCH_WORDS and state == "online":
            await tell_admins(bot, f"\N{WHITE HEAVY CHECK MARK} {svc.name or 'The emulator'} is back online.")
    return told


async def _heal(bot: BaseBot, svc: BuildService, state: str, why: str) -> tuple[str, str]:
    """The watchdog's fix-up on one account; its (state, reason) afterwards."""
    if state not in ("no_game", "online", "blocked") or not svc.reserve():
        return state, why
    stuck = None
    try:
        fixed = await in_thread(svc.heal, state, limit=HEAL_LIMIT)
    except Overdue as e:
        stuck = e.task
        raise
    finally:
        free_when_done(bot, svc, stuck)
    if fixed:
        log.info("watchdog: %s %s", svc.name or "the emulator",
                 {"no_game": "opened the game", "blocked": "is past the popup"}.get(state, "reloaded the game"))
    if fixed or getattr(svc, "blocked", ""):
        state, why = await in_thread(svc.probe, limit=PROBE_LIMIT)
    return state, why


async def tell_admins(bot: BaseBot, text: str) -> None:
    """A status DM (an emulator offline, or back): only to STATUS_DM_IDS, nobody else."""
    for uid in sorted(getattr(bot, "status_dm_ids", None) or STATUS_DM_DEFAULT):
        try:
            user = bot.get_user(uid) or await bot.fetch_user(uid)
            await user.send(text)
        except (discord.HTTPException, AttributeError):
            log.warning("couldn't send the status DM to %s", uid)


# ---- a failed share: the emulator is taken out of use and the owner told -----------

SHARE_FAILED_NOTE = ("\n\nThe bot's owner has been told and will sort it out. Your layout is kept: press "
                     "Save & share again later.")
# The game won't save: something's still in the tray and there's no room to put it down. A
# problem with this layout, not the account, so it stays in use; the owner is told.
UNFINISHED_NOTE = ("The game won't save this layout: something is still waiting to be placed and there's no room "
                   "left for it. The bot's owner has been told and can place it by hand; press Save & share again "
                   "once they have.")


async def tell_unfinished(bot: BaseBot, svc: BuildService, user, title: str, error: BaseException) -> None:
    """DM the owner about a build the game won't save for lack of room (the account isn't
    taken out of use for this: it's the layout, not the emulator)."""
    who = f"<@{user.id}>" if getattr(user, "id", None) is not None else "someone"
    await tell_admins(bot, f"\N{WARNING SIGN} Couldn't save **{discord.utils.escape_markdown(title or 'a build')}** "
                           f"for {who} on account {discord.utils.escape_markdown(svc.key)}: {error}\nThe account is "
                           "still in use. Place what's left by hand, then they (or you) can press Save & share, "
                           "until the next build clears slot 3.")


def share_context(how: str, channel=None, user: discord.abc.User | None = None, message=None,
                  title: str = "") -> dict:
    """Where a share was asked for, for the record a failed share leaves (BuildService.flag_issue)."""
    ctx: dict = {"how": how}
    if title:
        ctx["layout"] = title
    if getattr(channel, "id", None) is not None:
        ctx["channel_id"] = channel.id
        ctx["channel"] = f"#{channel.name}" if getattr(channel, "name", None) else "a DM"
        guild = getattr(channel, "guild", None)
        if getattr(guild, "id", None) is not None:
            ctx["server"], ctx["server_id"] = getattr(guild, "name", ""), guild.id
            ctx["channel_url"] = f"https://discord.com/channels/{guild.id}/{channel.id}"
    if getattr(user, "id", None) is not None:
        ctx["member"], ctx["member_id"] = str(user), user.id
    if message is not None and getattr(message, "jump_url", None):
        ctx["message_url"] = message.jump_url
    return ctx


def asked_by(interaction, how: str, title: str = "") -> dict:
    """``extra=`` for a log line: who asked, where and for what, kept with the error (issuelog)."""
    return {"ctx": share_context(how, getattr(interaction, "channel", None), getattr(interaction, "user", None),
                                 getattr(interaction, "message", None), title)}


def build_details(svc: BuildService, status, user, title: str) -> dict:
    """``extra=`` for a log line about a build: whose, on which account, how far it got, and its folder."""
    ctx = share_context("a build", getattr(status, "channel", None), user, status, title)
    ctx["account"] = svc.key
    p = svc.current
    if p is not None and getattr(p, "total", 0):
        ctx["placed"] = f"{p.done} of {p.total}"
    run = svc.newest_run()
    if run:
        ctx["newest_run_folder"] = str(Path(svc.out_root) / run)
    return {"ctx": ctx}


def log_failed_save(svc: BuildService, error: BaseException, context: dict) -> None:
    """Every save or share that didn't work goes in the error log, whatever stopped it."""
    log.error("couldn't save or share on %s", svc.key, exc_info=error,
              extra={"ctx": {**context, "account": svc.key,
                             "screenshot": (svc.issue or {}).get("screenshot", "")}})


def issue_summary(issue: dict, limit: int = 120) -> str:
    """One line on what went wrong (for /accounts, /status)."""
    err = " ".join(str(issue.get("error") or "unknown error").split())
    when = str(issue.get("time", "")).replace("T", " ")[:16]
    text = f"{err[:limit - 1]}\N{HORIZONTAL ELLIPSIS}" if len(err) > limit else err
    return f"{text} ({when})" if when else text


def issue_dm(svc: BuildService) -> str:
    """The DM a failed share sends: what failed, on which emulator, in which channel, and where it's logged."""
    i = svc.issue or {}
    lines = [f"\N{WARNING SIGN} **Share failed on account {discord.utils.escape_markdown(svc.key)}** "
             f"(emulator `{i.get('emulator', svc.serial or '?')}`). It's out of use until you fix it and run "
             f"`/fixed account:{svc.key}`."]
    if "channel_id" in i:
        where = f"<#{i['channel_id']}> ({i.get('channel', '')}" + (f" in {i['server']}" if i.get("server") else "") + ")"
        lines.append(f"**Channel:** {where}" + (f"\n{i['channel_url']}" if i.get("channel_url") else ""))
    if "member_id" in i:
        lines.append(f"**Member:** <@{i['member_id']}> ({discord.utils.escape_markdown(str(i.get('member', '')))})")
    if i.get("layout"):
        lines.append(f"**Layout:** {discord.utils.escape_markdown(str(i['layout']))}")
    lines.append(f"**When:** {str(i.get('time', '')).replace('T', ' ')} · {i.get('how', '')} ({i.get('what', 'share')})")
    if i.get("message_url"):
        lines.append(f"**Message:** {i['message_url']}")
    err = str(i.get("error") or "unknown error")
    kind = f"{i['error_type']}: " if i.get("error_type") else ""
    lines.append(f"**What went wrong:** ```{(kind + err)[:700]}```")
    if svc.issues_dir is not None:
        lines.append(f"Logged in `{svc.issues_dir / 'log.jsonl'}` (with the traceback)"
                     + (" · screenshot attached" if i.get("screenshot") else ""))
    return "\n".join(lines)[:1990]


async def report_share_failure(bot: BaseBot, svc: BuildService) -> None:
    """DM the owner (STATUS_DM_DEFAULT, always) and STATUS_DM_IDS about the share that just
    failed on ``svc``, with the emulator's screenshot if one was taken."""
    if svc.issue is None:
        return
    kick(bot)  # anyone queued only for this account is told and given their token back (pump_queue)
    text = issue_dm(svc)
    shot = svc.issue.get("screenshot")
    for uid in sorted(set(STATUS_DM_DEFAULT) | set(getattr(bot, "status_dm_ids", None) or ())):
        try:
            user = bot.get_user(uid) or await bot.fetch_user(uid)
            files = [discord.File(shot)] if shot and Path(shot).exists() else []
            await user.send(text, files=files)
        except (discord.HTTPException, AttributeError, OSError):
            log.warning("couldn't send the failed-share DM to %s", uid)


def restore_tickets(bot: BaseBot) -> dict[str, Ticket]:
    """After a restart: paid scans that were never built still count, so their token covers the
    member's next /scan (or Build it on that scan), however long ago it was. Returns them by id."""
    tickets = {id_: Ticket(uid, id=id_) for id_, uid in build_ledger(bot).tickets.items()}
    for t in tickets.values():  # oldest first: the newest is the one that carries over
        bot.open_tickets[t.user] = t
    return tickets


def restore_scans(bot: BaseBot, tickets: dict[str, Ticket]) -> None:
    """After a restart: the buttons under earlier scans work again for what's left of their time,
    and those whose time ran out meanwhile are greyed out. ``tickets``: the ones still paid for; a
    scan whose ticket isn't among them needs a new token to build, as it did before."""
    for s in bot.scans.all():
        images = [CapturedImage(p.data, p.filename) if p.data is not None else UploadedImage(bot, p) for p in s.shots]
        saved = Saved(0, s.layout, s.link, s.title, None, 0) if s.link is not None else None
        # A scan and its rescans share one ticket.
        ticket = tickets.setdefault(s.ticket, Ticket(id=s.ticket))
        view = ScanView(bot, images, s.title, s.layout, s.owner, saved, ticket, s.id)
        view.message = bot.get_partial_messageable(s.channel).get_partial_message(s.message)
        if s.building:
            view.building()
        view.timeout = None  # Discord's library only takes views without one here: _retire_scan times it instead
        if s.used_at + BUTTON_SECONDS > time.time():
            bot.add_view(view, message_id=s.message)
        task = asyncio.create_task(_retire_scan(bot, view))
        bot._scan_timers.add(task)
        task.add_done_callback(bot._scan_timers.discard)


async def _retire_scan(bot: BaseBot, view: ScanView) -> None:
    """Grey out a restored scan's buttons once nobody has used them for BUTTON_SECONDS."""
    while (used := bot.scans.last_used(view.scan_id)) is not None and (left := used + BUTTON_SECONDS - time.time()) > 0:
        await asyncio.sleep(left)
    view.stop()
    await view.on_timeout()


async def recover_builds(bot: BaseBot) -> None:
    """After a restart (the queue, and any running build, are gone): give back the tokens of paid
    builds that never started and say so in their channels, end the progress cards of builds the
    restart stopped (``/resume`` carries on), and remember who started each account's newest build."""
    ledger = build_ledger(bot)
    accounts = pool(bot)
    if accounts is not None:
        for svc in accounts.services:
            uid = ledger.started_by.get(svc.key)
            if uid is not None:
                bot.started_by.setdefault(svc, uid)
    for p in ledger.take_pending():
        user, title = p.get("user"), str(p.get("title") or "")
        if user is None:
            continue
        bot.tokens.refund(int(user), "build lost in a restart")
        what = f"your build of **{discord.utils.escape_markdown(title)}**" if title else "your build"
        await _post_in(bot, p.get("channel"), f"<@{user}> The bot restarted before {what} could start. "
                                              f"{GAVE_BACK} Start it again when you're ready.")
    for account, r in ledger.take_running().items():
        if not (r.get("channel") and r.get("message")):
            continue
        embed = looks.stopped_embed(discord.utils.escape_markdown(str(r.get("title") or "")), (
            "The bot restarted during this build. Nothing was saved: `/resume` carries on from where it got to."),
            cancelled=False)
        try:
            channel = bot.get_channel(r["channel"]) or await bot.fetch_channel(r["channel"])
            await channel.get_partial_message(r["message"]).edit(embed=embed, view=None, attachments=[])
        except (discord.HTTPException, AttributeError):
            log.warning("couldn't end the progress card of %s's build after the restart", account)
        if r.get("user"):  # Discord tells nobody about an edited card
            await _post_in(bot, r["channel"], f"<@{r['user']}> The bot restarted during your build of **"
                                              f"{discord.utils.escape_markdown(str(r.get('title') or ''))}**. "
                                              "`/resume` carries on from where it got to.")


async def _post_in(bot: BaseBot, channel_id: int | None, text: str) -> None:
    if not channel_id:
        return
    try:
        channel = bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)
        await channel.send(text)
    except (discord.HTTPException, AttributeError):
        log.warning("couldn't post in channel %s: %s", channel_id, text)


def fixed_text(bot: BaseBot, user: discord.abc.User, account: str = "") -> str:
    """/fixed: put ``account`` (default: the only one out of use) back in use, and say so."""
    if not bot.is_admin(user):
        return "Only bot admins can put an account back in use."
    if bot.builder is None:
        return "Building isn't switched on for this bot."
    flagged = pool(bot).flagged
    if not flagged:
        return "No account is out of use."
    if account:
        svc = next((s for s in pool(bot).services if s.key == account or s.name == account), None)
        if svc is None:
            return f"No account called {account!r}. Out of use: {', '.join(s.key for s in flagged)}."
    elif len(flagged) == 1:
        svc = flagged[0]
    else:
        return f"Several are out of use: {', '.join(s.key for s in flagged)}. Pick one with `account`."
    was = svc.clear_issue(by=f"{user} ({user.id})")
    if was is None:
        return f"**{discord.utils.escape_markdown(svc.key)}** wasn't out of use."
    log.info("%s put %s back in use (flagged %s: %s)", user, svc.key, was.get("time"), was.get("error"))
    kick(bot)  # anyone queued for it can start now
    return (f"\N{WHITE HEAVY CHECK MARK} **{discord.utils.escape_markdown(svc.key)}** is back in use. "
            f"(It went wrong at {str(was.get('time', '?')).replace('T', ' ')}: {issue_summary(was, 200)})")


def out_of_use_message(bot: BaseBot, admin: bool, service: BuildService | None = None) -> str:
    """Every account this request could use is out of use after a failed share."""
    if not admin:
        return "The bot can't do that right now: it's being fixed. Try again later."
    names = ", ".join(f"**{discord.utils.escape_markdown(s.key)}**"
                      for s in ([service] if service is not None else pool(bot).flagged))
    return (f"Out of use after a failed share: {names}. Fix it, then `/fixed` puts it back "
            "(`/accounts` shows what went wrong).")


async def check_accounts(bot: BaseBot, services: list[BuildService] | None = None) -> dict:
    """{service: (state, reason)} from a quick look at each idle account's emulator (of
    ``services``, default all), all at once. Accounts in use are skipped: they're plainly up,
    and the look would only get in the way."""
    idle = [s for s in (services if services is not None else pool(bot).services) if not s.busy]
    results = await asyncio.gather(*(in_thread(s.probe, limit=PROBE_LIMIT) for s in idle), return_exceptions=True)
    return {s: (r if isinstance(r, tuple) else
                ("offline", "it stopped answering" if isinstance(r, Overdue) else "couldn't check it"))
            for s, r in zip(idle, results)}


def account_rows(bot: BaseBot, checks: dict | None = None) -> list[tuple[str, str, object]]:
    """(name, state, detail) for every account. State: building (detail: its progress), busy,
    free, or with ``checks`` (from check_accounts) offline / no_game / blocked (detail: why)."""
    rows = []
    for s in pool(bot).services:
        p = s.current
        name = s.name or "main"
        if p is not None and not p.finished:
            rows.append((name, "building", p))
        elif s.busy:
            rows.append((name, "busy", None))
        elif s.issue is not None:
            rows.append((name, "issue", issue_summary(s.issue)))
        elif checks and s in checks and checks[s][0] != "online":
            rows.append((name, checks[s][0], checks[s][1]))
        else:
            rows.append((name, "free", None))
    return rows


def help_embed(bot: BaseBot, user: discord.abc.User) -> discord.Embed:
    """What /help shows: what the bot does, and how to use each command. Short on
    purpose: one or two lines per command, the details are on the cards the bot posts."""
    building = bot.builder is not None
    e = discord.Embed(
        title="Mimikyu",
        colour=looks.BRAND,
        description="Turns a screenshot or replay of a Clash of Clans base into a **blueprint**"
        + (", builds it in the game and posts a **share link** anyone can copy." if building else "."),
    )
    e.add_field(name="\N{TRIANGULAR RULER} /scan `image` `[title]` `[image2–4]`", inline=False, value=(
        "A screenshot or short replay recording (up to 50 MB) of a **Town Hall 19** base, zoomed all the way out "
        "(the bot can't read or build other levels). Up to 3 "
        "extra close-ups help with buildings hidden behind tall ones.\n"
        "Something misread? **Rescan**, or fix the **layout.json** and use `/build`."
    ))
    if not building:
        e.set_footer(text="Building isn't switched on for this bot." + MORE_HELP)
        return e
    auto = getattr(bot, "auto_share", False)
    e.add_field(name="\N{HAMMER} Build it (under a scan) · /build `layout`", inline=False, value=(
        "Builds it in the game for you: about 15 min, progress posted as it goes. "
        + ("When it's done you're pinged with the result and its share link." if auto else
           "When it's done, check it, then press **Save & share** for the link.")
        + " `/build` takes a `layout.json` instead."
    ))
    e.add_field(name="\N{CLOCKWISE RIGHTWARDS AND LEFTWARDS OPEN CIRCLE ARROWS} Other commands", inline=False,
                value="\n".join([
                    "`/resume`: carry on with a build that stopped part way",
                    "`/share`: post your latest build's link again",
                    "`/status`: the queue and how long until your build starts",
                    "`/bases`: browse the saved bases and their layout links (free, even with no tokens)",
                    "`/generate`: a tweaked version of a saved base, to build",
                    "`/mybases`: every base built for you, with its link",
                    "`/townhall`: your Town Hall level, for `/bases` and new-base alerts",
                    "`/report`: tell the bot's owner about a problem",
                ] + (["`/refer`: who sent you here (they get a free token when you first buy)"]
                     if getattr(bot, "referral_tokens", 0) and getattr(bot, "shop", None) is not None else [])))
    if bot.is_admin(user):  # never shown to anyone else
        e.add_field(name="\N{CROWN} Bot admins", inline=False, value=(
            "`/tokens give` · `take` · `set` · `remove` · `list` · `balance member`: members' tokens\n"
            "`/whitelist add` · `remove` · `list`: who may build for free\n"
            "`/generate style:` · `/bases` · `/addbase` · `/removebase`\n"
            + ("`/accounts` · " if pool(bot).multi else "") + "`/issues` · `/fixed` · `/servers` · `/announce`"
            + (" · `/refund`" if getattr(bot, "shop", None) is not None else "")
            + "\n`/help admin` explains each one."
        ))
    e.add_field(name="\N{INFORMATION SOURCE} Good to know", inline=False, value=(
        "\N{BULLET} If the bot is busy, your build joins the queue and starts by itself (you're pinged).\n"
        "\N{BULLET} Pieces that missed their spot are listed on the result (traps and Hidden Teslas aren't)."
    ))
    if on_trial(bot, user) and getattr(bot, "shop", None) is not None:
        left = max(0, bot.free_scans - bot.members.free_used(user.id))
        e.add_field(name=f"\N{SPARKLES} Free scans: {left} left today", inline=False, value=(
            "`/scan` any screenshot to see its blueprint for free"
            + (f" (in <#{bot.try_channel_id}>)" if bot.try_channel_id else "")
            + f". Building it in the game takes a token: buy some {where_to_buy(bot)}."
            + (f"\n{spots_line(bot)}" if spots_line(bot) else "")))
    if pays(bot, user):
        n = bot.tokens.balance(user.id)
        e.add_field(name=f"\N{ADMISSION TICKETS} Tokens: you have {n} · /tokens balance", inline=False, value=(
            ("One token = one base built: screenshot scans are free, **Build it** takes the token. Rescans, "
             "`/resume` and sharing are free, and a build that fails gives the token back. " if free_mode(bot) else
             "One token = one `/scan` + one **Build it** of it. Rescans, `/resume` and sharing are free, and a scan "
             "or build that fails gives the token back. ")
            + (f"Buy more in <#{bot.shop.buy_channel_id}>." if bot.shop is not None
               else "Ask an admin for more.")))
        e.set_footer(text="You can cancel, resume, save and share your own builds." + MORE_HELP)
        return e
    e.set_footer(text=("You can start builds." if bot.may_build(user)
                       else "Building, saving and sharing are limited to the bot's owner.") + MORE_HELP)
    return e


MORE_HELP = " · /help command (e.g. /help share) for the details of one command"


def stats_roots(bot) -> list[Path]:
    """Where builds keep their run folders: every account's, or the default."""
    accounts = pool(bot)
    roots = {Path(s.out_root) for s in accounts.services} if accounts is not None else set()
    # one account per folder: their parent holds them all (stats reads one level of accounts)
    parents = {r.parent for r in roots if r.parent.name == "builds"}
    return sorted(parents or roots or {Path("out/builds")})


def stats_embed(st, days: int | None = None) -> discord.Embed:
    e = discord.Embed(title="\N{BAR CHART} Build stats" + (f": last {days} days" if days else ""),
                      colour=looks.SCAN)
    for name, value in stats.lines(st):
        e.add_field(name=name, value=value[:1024], inline=name not in ("Most missed", "By account",
                                                                       "Leftovers at save"))
    e.set_footer(text="From the run folders: trial runs and cancelled builds count too.")
    return e


async def show_dashboard(bot: BaseBot, interaction: discord.Interaction) -> None:
    """/dashboard: the last 30 days as a picture, privately, with the full page zipped under it."""
    if not bot.is_admin(interaction.user):
        await interaction.response.send_message("Only bot admins can see the dashboard.", ephemeral=True)
        return
    await interaction.response.defer(ephemeral=True, thinking=True)
    data = await asyncio.to_thread(dashboard.gather, stats_roots(bot), bot.members, bot.usage, len(bot.library))
    for uid in dashboard.nameless(data):  # shared before names were noted: ask Discord
        try:
            user = bot.get_user(uid) or await bot.fetch_user(uid)
        except discord.HTTPException:  # a deleted account: shown by the end of its ID
            continue
        data["names"][str(uid)] = user.display_name
    picture = await asyncio.to_thread(dashpic.png, data)
    page = await asyncio.to_thread(dashboard.zipped, data)
    e = discord.Embed(title="\N{BAR CHART} Usage and sharing: last 30 days", colour=looks.SCAN,
                      description="For other periods and the shared bases' links, download **dashboard.zip** and open "
                                  "the page inside in a browser. This has members' names in it, so keep it to yourself.")
    for name, value in dashboard.headline(data):
        e.add_field(name=name, value=value)
    if data["since"] is None:
        e.set_footer(text="Scans and commands are counted from now on.")
    e.set_image(url="attachment://dashboard.png")
    await interaction.followup.send(embed=e, ephemeral=True,
                                    files=[discord.File(io.BytesIO(picture), filename="dashboard.png"),
                                           discord.File(io.BytesIO(page), filename="dashboard.zip")])


# ---- /report (members) and /issues (bot admins) ------------------------------------

MAX_REPORT_PICTURE = 8 * 1024 * 1024  # small enough to pass on in a DM


async def report_problem(bot: BaseBot, interaction: discord.Interaction, text: str, screenshot=None) -> bool:
    """/report: keep what a member says went wrong, and DM it to STATUS_DM_IDS."""
    user, text = interaction.user, text.strip()
    if not text:
        await interaction.response.send_message("Say what went wrong in `problem`.", ephemeral=True)
        return False
    if bot.reports.too_many(user.id):
        await interaction.response.send_message("You've sent several reports already: thanks! Try again in an hour.",
                                                ephemeral=True)
        return False
    ext = Path(screenshot.filename).suffix.lower() if screenshot is not None else ""
    if screenshot is not None and (ext not in IMAGE_EXTS or screenshot.size > MAX_REPORT_PICTURE):
        await interaction.response.send_message(
            f"The screenshot has to be a picture of at most {MAX_REPORT_PICTURE // 1024 ** 2} MB. Your report "
            "wasn't sent: try again with another one, or without.", ephemeral=True)
        return False
    await interaction.response.defer(ephemeral=True, thinking=True)
    picture, lost = None, ""
    if screenshot is not None:
        try:
            picture = await screenshot.read()
        except discord.HTTPException as e:
            log.warning("couldn't fetch a report's screenshot: %s", e)
            lost = " The screenshot couldn't be read, so it went without."
    context = share_context("/report", getattr(interaction, "channel", None), user)
    context.update(last_build_of(bot, user.id))
    report = bot.reports.add(text, context, picture, ext)
    log.info("report #%d from %s", report["number"], user)
    await interaction.followup.send(f"\N{WHITE HEAVY CHECK MARK} Thanks! Your report (#{report['number']}) was sent to "
                                    f"the bot's owner.{lost}", ephemeral=True)
    for uid in sorted(getattr(bot, "status_dm_ids", None) or STATUS_DM_DEFAULT):
        try:
            to = bot.get_user(uid) or await bot.fetch_user(uid)
            files = [discord.File(io.BytesIO(picture), filename=f"report-{report['number']}{ext}")] if picture else []
            await to.send(report_dm(report), files=files)
        except (discord.HTTPException, AttributeError):
            log.warning("couldn't send report #%d to %s", report["number"], uid)
    return True


def last_build_of(bot: BaseBot, user_id: int) -> dict:
    """The account and run folder of the member's build, if they started one that's still an account's
    newest: usually what a report is about."""
    accounts = pool(bot)
    for svc in accounts.services if accounts is not None else ():
        if bot.started_by.get(svc) == user_id and (run := svc.newest_run()):
            return {"account": svc.key, "last_build": str(Path(svc.out_root) / run)}
    return {}


def report_dm(r: dict) -> str:
    esc = discord.utils.escape_markdown
    lines = [f"\N{MEMO} **Report #{r['number']}** from <@{r.get('member_id')}> ({esc(str(r.get('member', '')))})"]
    if "channel_id" in r:
        lines.append(f"**Channel:** <#{r['channel_id']}> ({r.get('channel', '')}"
                     + (f" in {esc(str(r['server']))}" if r.get("server") else "") + ")")
    if r.get("last_build"):
        lines.append(f"**Their last build:** `{r['last_build']}` (account {esc(r['account'])})")
    lines += [esc(r["text"])[:1500], f"`/issues done:{r['number']}` once it's sorted out."]
    head, tail = "\n".join(lines[:-1]), lines[-1]
    return f"{head[:1980 - len(tail)]}\n{tail}"


def issues_embed(problems: list, reports: list[dict], days: int) -> discord.Embed:
    """/issues: what members reported and what the bot logged, one line each."""
    def one_line(text, limit: int) -> str:
        text = " ".join(str(text).split())
        short = text if len(text) <= limit else text[:limit - 1] + "\N{HORIZONTAL ELLIPSIS}"
        return discord.utils.escape_markdown(short)

    def fit(lines: list[str]) -> str:
        out, size = [], 0
        for i, line in enumerate(lines):
            if size + len(line) + 1 > 980:
                out.append(f"\N{HORIZONTAL ELLIPSIS}and {len(lines) - i} more")
                break
            out.append(line)
            size += len(line) + 1
        return "\n".join(out) or "None."

    e = discord.Embed(title=f"\N{MEMO} Issues: last {days} day{'' if days == 1 else 's'}", colour=looks.SCAN)
    e.add_field(name=f"Open reports: {len(reports)}", inline=False, value=fit([
        f"**#{r['number']}** <@{r.get('member_id')}> <t:{int(r['time'])}:R>: {one_line(r['text'], 120)}"
        for r in reports]))
    for name, some in (("Errors", [p for p in problems if p.is_error]),
                       ("Warnings", [p for p in problems if not p.is_error])):
        e.add_field(name=f"{name}: {sum(p.count for p in some)}", inline=False, value=fit([
            f"**{p.count}×** <t:{int(p.last['time'])}:R> {one_line(p.last.get('what', ''), 100)}"
            + (f": {one_line(p.last['error'], 100)}" if p.last.get("error") else "") for p in some]))
    e.set_footer(text="issues.txt has them in full. /issues done:<number> closes a report.")
    return e


def issues_file(problems: list, reports: list[dict]) -> str:
    text = [f"=== REPORT #{r['number']}, {issuelog.when(r['time'])}\n" + "\n".join(
        f"{k}: {v}" for k, v in r.items() if k not in ("number", "time", "done")) for r in reports]
    return "\n\n".join(text + [issuelog.error_file(problems)]).strip() + "\n"


async def show_issues(bot: BaseBot, interaction: discord.Interaction, days: int = 7, done: int | None = None) -> None:
    if not bot.is_admin(interaction.user):
        await interaction.response.send_message("Only bot admins can see the issues.", ephemeral=True)
        return
    if done is not None:
        r = bot.reports.finish(done, by=f"{interaction.user} ({interaction.user.id})")
        await interaction.response.send_message(
            f"\N{WHITE HEAVY CHECK MARK} Report #{done} is closed." if r else f"There's no open report #{done}.",
            ephemeral=True)
        return
    await interaction.response.defer(ephemeral=True, thinking=True)
    problems = issuelog.group(await asyncio.to_thread(issuelog.read_errors, bot.logs_dir, days))
    reports = bot.reports.open()  # however old: they stay until someone closes them
    extra = {}
    if problems or reports:
        data = issues_file(problems, reports).encode()[:MAX_REPORT_PICTURE]
        extra["file"] = discord.File(io.BytesIO(data), filename="issues.txt")
    await interaction.followup.send(embed=issues_embed(problems, reports, days), ephemeral=True, **extra)


def servers_embed(guilds) -> discord.Embed:
    """The bot's servers, biggest first: name, member count and id. Lines that don't fit in
    one embed (4096 characters) are left out and counted at the end."""
    guilds = sorted(guilds, key=lambda g: (-(g.member_count or 0), g.name.lower()))
    lines, size = [], 0
    for i, g in enumerate(guilds):
        members = f"{g.member_count:,} members" if g.member_count is not None else "? members"
        line = f"**{discord.utils.escape_markdown(g.name)}** · {members} · `{g.id}`"
        if size + len(line) + 1 > 4000:
            lines.append(f"…and {len(guilds) - i} more")
            break
        lines.append(line)
        size += len(line) + 1
    count = len(guilds)
    return discord.Embed(title=f"Mimikyu is in {count} server{'' if count == 1 else 's'}",
                         description="\n".join(lines) or "No servers yet.")


def help_viewer(bot: BaseBot, user: discord.abc.User) -> helptext.Viewer:
    """What /help needs to know about the bot and the person asking."""
    building = bot.builder is not None
    shop = getattr(bot, "shop", None)
    return helptext.Viewer(
        building=building, may_build=building and bot.may_build(user), admin=bot.is_admin(user),
        pays=pays(bot, user), multi=building and pool(bot).multi, auto_share=getattr(bot, "auto_share", False),
        shop=shop is not None, season_pass=bool(shop is not None and getattr(shop, "sells_pass", False)),
        buy_channel_id=getattr(shop, "buy_channel_id", None), editor=editor_on(bot),
        editor_in_discord=getattr(bot, "editor_server", None) is not None,
        free_scans=getattr(bot, "free_scans", 0), try_channel_id=getattr(bot, "try_channel_id", None),
        referrals=getattr(bot, "referral_tokens", 0) if shop is not None else 0)


def _register_commands(bot: BaseBot) -> None:
    async def help_topics(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        v = help_viewer(bot, interaction.user)
        return [app_commands.Choice(name=f"{t.key}: {t.summary}"[:100], value=t.key)
                for t in helptext.topics_for(v) if current.lower().lstrip("/") in t.key][:25]

    @app_commands.describe(command="Optional: a command to explain in detail, e.g. share")
    @app_commands.autocomplete(command=help_topics)
    async def show_help(interaction: discord.Interaction, command: str = ""):
        if command.strip():
            embed = helptext.topic_embed(help_viewer(bot, interaction.user), command)
        else:
            embed = help_embed(bot, interaction.user)
        await interaction.response.send_message(embed=embed, ephemeral=True)

    bot.tree.command(name="help", description="What this bot does and how to use it")(show_help)

    @bot.tree.command(name="mybases", description="Every base the bot has built for you, with its link")
    async def mybases(interaction: discord.Interaction):
        await interaction.response.send_message(embed=mybases_embed(bot, interaction.user), ephemeral=True)

    @bot.tree.command(name="townhall", description="Your Town Hall level: /bases opens on it, and you can hear "
                                                   "about new bases for it")
    @app_commands.describe(level="Your Town Hall level (leave out to see what's set)",
                           alerts="DM me when a base for this level is added to the library",
                           clear="Forget my Town Hall level (and stop the alerts)")
    async def townhall(interaction: discord.Interaction,
                       level: app_commands.Range[int, TH_MIN, TH_MAX] | None = None,
                       alerts: bool | None = None, clear: bool = False):
        await interaction.response.send_message(townhall_text(bot, interaction.user.id, level, alerts, clear),
                                                ephemeral=True)

    @bot.tree.command(name="scan", description="Scan a Town Hall 19 base: attach a screenshot OR paste a replay link")
    @app_commands.describe(
        image="EITHER a screenshot of the base (zoomed out, whole base visible) or a replay recording",
        replay_link="OR a replay link from the game (battle log, share icon, Share link)",
        title="Optional title for the blueprint, e.g. the player's name and tag",
        image2="Optional: another screenshot of the same base, e.g. a close-up of a part that's hard to see",
        image3="Optional: another screenshot of the same base",
        image4="Optional: another screenshot of the same base",
    )
    async def scan(interaction: discord.Interaction, image: discord.Attachment | None = None,
                   replay_link: str = "", title: str = "",
                   image2: discord.Attachment | None = None, image3: discord.Attachment | None = None,
                   image4: discord.Attachment | None = None):
        await scan_command(bot, interaction, image, replay_link, title, image2, image3, image4)

    @bot.tree.command(name="build", description="Build a layout from the editor (code) or a layout.json")
    @app_commands.describe(code="The code (or link) from the editor's Copy code",
                           layout="Or: a layout.json from /scan or the editor",
                           title="Optional name for the build")
    async def build(interaction: discord.Interaction, code: str = "", layout: discord.Attachment | None = None,
                    title: str = ""):
        if code.strip():
            try:
                parsed = layoutcode.decode(code)
            except layoutcode.BadCode as e:
                await interaction.response.send_message(str(e), ephemeral=True)
                return
            fallback = "Edited base"
        elif layout is not None:
            try:
                parsed = await read_layout_file(layout)
            except ValueError as e:
                await interaction.response.send_message(str(e), ephemeral=True)
                return
            fallback = Path(layout.filename).stem
        else:
            await interaction.response.send_message(
                "Give a `code` from the editor (Copy code), or attach a `layout` (layout.json).", ephemeral=True)
            return
        if not parsed.buildings:
            await interaction.response.send_message("That layout has no buildings.", ephemeral=True)
            return
        name = " ".join(title.split()) or " ".join(parsed.title.split()) or fallback
        await start_build(bot, interaction, parsed, name[:80])


    async def account_names(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        if not bot.is_admin(interaction.user):  # members never pick one (or see their names)
            return []
        names = [s.name for s in usable(bot, interaction.user) if s.name]
        return [app_commands.Choice(name=n, value=n) for n in names if current.lower() in n.lower()][:25]

    @bot.tree.command(name="resume", description="Carry on with the last build (if it stopped part way or left pieces unbuilt)")
    @app_commands.describe(account="Bot admins only: which game account (default: the newest stopped build)")
    @app_commands.autocomplete(account=account_names)
    async def resume(interaction: discord.Interaction, account: str = ""):
        await resume_build(bot, interaction, account.strip())

    @bot.tree.command(name="share", description="Post the share link of your latest build again")
    @app_commands.describe(account="Bot admins only: which game account (default: the newest build)")
    @app_commands.autocomplete(account=account_names)
    async def share(interaction: discord.Interaction, account: str = ""):
        svc = await pick_account(bot, interaction, account.strip())
        if svc is not False:
            await share_layout(bot, interaction, save=False, service=svc)

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="accounts", description="The game accounts the bot builds on, and what each is doing "
                                                   "(bot admins only)")
    async def accounts(interaction: discord.Interaction):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can see the accounts.", ephemeral=True)
            return
        if bot.builder is None:
            await interaction.response.send_message("Building isn't switched on for this bot.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)  # the checks take a few seconds
        checks = await check_accounts(bot)
        await interaction.followup.send(embed=looks.accounts_embed(account_rows(bot, checks)), ephemeral=True)

    async def flagged_names(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        if not bot.is_admin(interaction.user) or bot.builder is None:
            return []
        return [app_commands.Choice(name=f"{s.key}: {issue_summary(s.issue, 60)}"[:100], value=s.key)
                for s in pool(bot).flagged if current.lower() in s.key.lower()][:25]

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="fixed", description="Put an account back in use after a failed share took it out "
                                                "(bot admins only)")
    @app_commands.describe(account="The account to put back (default: the only one out of use)")
    @app_commands.autocomplete(account=flagged_names)
    async def fixed(interaction: discord.Interaction, account: str = ""):
        await interaction.response.send_message(fixed_text(bot, interaction.user, account.strip()), ephemeral=True)

    @bot.tree.command(name="status", description="The build queue, and how long a new build would wait")
    async def status(interaction: discord.Interaction):
        if bot.builder is None:
            await interaction.response.send_message("Building isn't switched on for this bot.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)  # the checks take a few seconds
        checks = await check_accounts(bot)
        await interaction.followup.send(embed=status_embed(bot, interaction.user, checks), ephemeral=True)

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="stats", description="How builds have gone: times, accuracy, what's missed (bot admins only)")
    @app_commands.describe(days="Only the last this many days (default: all builds)")
    async def stats_cmd(interaction: discord.Interaction, days: app_commands.Range[int, 1, 3650] | None = None):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can see the build stats.", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        st = await asyncio.to_thread(stats.collect, stats_roots(bot), days)
        await interaction.followup.send(embed=stats_embed(st, days), ephemeral=True)

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="dashboard", description="Usage and sharing: scans, builds, shared bases, members "
                                                    "(bot admins only)")
    async def dashboard_cmd(interaction: discord.Interaction):
        await show_dashboard(bot, interaction)

    @bot.tree.command(name="report", description="Something wrong with the bot? Tell its owner")
    @app_commands.describe(problem="What went wrong, and what you were doing",
                           screenshot="Optional: a picture of it")
    async def report(interaction: discord.Interaction, problem: app_commands.Range[str, 1, issuelog.MAX_REPORT],
                     screenshot: discord.Attachment | None = None):
        await report_problem(bot, interaction, problem, screenshot)

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="issues", description="What members reported and what the bot logged (bot admins only)")
    @app_commands.describe(days="Errors from the last this many days (default: 7)",
                           done="Close the report with this number")
    async def issues(interaction: discord.Interaction, days: app_commands.Range[int, 1, 365] = 7,
                     done: app_commands.Range[int, 1] | None = None):
        await show_issues(bot, interaction, days, done)

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="servers", description="How many servers the bot is in, and which (bot admins only)")
    async def servers(interaction: discord.Interaction):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can see the bot's servers.", ephemeral=True)
            return
        await interaction.response.send_message(embed=servers_embed(bot.guilds), ephemeral=True)

    async def base_names(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        """Their own saved bases; every one for bot admins."""
        uid = None if bot.is_admin(interaction.user) else interaction.user.id
        names = await asyncio.to_thread(bot.library.names, uid)
        return [app_commands.Choice(name=label, value=str(id_)) for id_, title in names
                if current.lower() in (label := f"#{id_} {title or 'Untitled'}"[:100]).lower()][:25]

    @bot.tree.command(name="generate", description="Get a tweaked version of a saved Town Hall 19 base, and build it "
                                                   "(takes a token)")
    @app_commands.describe(base="One of your bases, or any saved base's number (leave out: the bot picks one)",
                           title="Optional name for the new base",
                           seed="Optional number: the same base and seed make the same tweak again",
                           style="Bot admins only: a completely new base instead of a tweak")
    @app_commands.choices(style=[app_commands.Choice(name="New, on a saved base's spots", value="saved"),
                                 app_commands.Choice(name="New, in rings", value="rings")])
    @app_commands.autocomplete(base=base_names)
    async def generate_cmd(interaction: discord.Interaction, base: str = "", title: str = "",
                           seed: app_commands.Range[int, 0, 999999] | None = None, style: str = ""):
        title = title.strip()[:80]
        if not style:
            await generate_tweak(bot, interaction, base.strip(), title, seed)
            return
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can use `style`. Leave it out to tweak a saved "
                                                    "base.", ephemeral=True)
            return
        await interaction.response.defer(thinking=True)  # takes a few seconds
        await send_generated(bot, interaction, seed, title, style)

    _register_whitelist(bot)
    _register_bases(bot)
    _register_tokens(bot)
    _register_updates(bot)


def register_shop(bot: BaseBot, shop) -> None:
    """Switch the Stripe shop on: /season, /refund, /spots and /waitlist, and /refer when
    referrals are on (``bot.referral_tokens``)."""
    from . import buy

    bot.shop = shop
    buy.register(bot)
    if getattr(bot, "referral_tokens", 0) > 0:
        @bot.tree.command(name="refer", description="Who told you about the bot? They get a free token when you "
                                                    "first buy")
        @app_commands.describe(member="The member who sent you here")
        async def refer(interaction: discord.Interaction, member: discord.User):
            await interaction.response.send_message(refer_text(bot, interaction.user, member), ephemeral=True)


def mybases_embed(bot: BaseBot, user: discord.abc.User, shown: int = 10) -> discord.Embed:
    """/mybases: the member's track record, and their newest builds with links."""
    built = bot.members.history(user.id)
    record = bot.members.record(user.id)
    e = discord.Embed(title="\N{GHOST} Your bases", colour=looks.BRAND)
    if not built:
        e.description = ("Nothing built for you yet. `/scan` a screenshot of any Town Hall 19 base, then **Build it**: "
                         "every base built for you is kept here with its link, even after your channel closes.")
    else:
        e.description = voice.track_record(record.bases, record.minutes, record.share)
        for b in built[:shown]:
            bits = [f"<t:{int(b.at)}:R>"]
            if b.minutes:
                bits.append(f"{round(b.minutes)} min")
            if b.share is not None:
                bits.append(f"{looks.percent(b.on_target, b.pieces)}% on target")
            link = f"[Open in Clash of Clans]({b.link})" if b.link.startswith(("http://", "https://")) else f"`{b.link}`"
            e.add_field(name=(discord.utils.escape_markdown(b.title) or "Untitled")[:256],
                        value=looks._clip(" · ".join(bits) + f"\n{link}"), inline=False)
        if len(built) > shown:
            e.set_footer(text=f"The newest {shown} of {len(built)}")
    extra = []
    th = bot.members.th(user.id)
    extra.append(f"\N{CROWN} Town Hall **{th}**" + (" · new-base alerts on" if bot.members.alerts(user.id) else "")
                 if th else "\N{CROWN} Set your Town Hall with `/townhall` to see bases for it first")
    if getattr(bot, "referral_tokens", 0) > 0 and getattr(bot, "shop", None) is not None:
        n = bot.members.referrals(user.id)
        extra.append(f"\N{WRAPPED PRESENT} Bring a friend: when they `/refer` you and buy, you get "
                     f"{plural(bot.referral_tokens, 'free token')}" + (f" (**{n}** so far)" if n else ""))
    e.add_field(name="\N{SPARKLES} You", value="\n".join(extra), inline=False)
    return e


def plural(n: int, what: str) -> str:
    return f"{n} {what}{'s' if n != 1 else ''}"


def townhall_text(bot: BaseBot, uid: int, level: int | None, alerts: bool | None, clear: bool) -> str:
    m = bot.members
    if clear:
        m.set_th(uid, None)
        return "Forgotten: `/bases` shows every level again, and there are no alerts."
    if level is None and alerts is None:
        th = m.th(uid)
        if th is None:
            return "No Town Hall level set. `/townhall level:16` (say) and `/bases` opens on TH16 bases."
        return f"\N{CROWN} Town Hall **{th}**, alerts **{'on' if m.alerts(uid) else 'off'}**."
    if level is None:
        level = m.th(uid)
        if level is None:
            return "Set your level first, e.g. `/townhall level:16 alerts:True`."
    m.set_th(uid, level, alerts)
    text = f"\N{CROWN} Town Hall **{level}** set: `/bases` opens on TH{level} bases."
    if m.alerts(uid):
        text += f" I'll DM you when a new TH{level} base is added (keep DMs from server members on)."
    elif alerts is None:
        text += " Add `alerts:True` to get a DM when a new one is added."
    return text


def refer_text(bot: BaseBot, user: discord.abc.User, member: discord.abc.User) -> str:
    """/refer: name who sent you, before your first purchase."""
    shop = getattr(bot, "shop", None)
    if shop is None or getattr(bot, "referral_tokens", 0) <= 0:
        return "Referrals aren't on."
    if member.id == user.id:
        return "You can't refer yourself!"
    if getattr(member, "bot", False):
        return "Pick the member who told you about Mimikyu, not a bot."
    if shop.store.bought(user.id):
        return "Referrals are for your first purchase, and you've bought before. Thanks for coming back!"
    if not shop.store.bought(member.id):
        return f"{member.mention} hasn't bought anything yet, so they can't get a referral reward."
    bot.members.set_referrer(user.id, member.id)
    return (f"\N{WRAPPED PRESENT} Got it: {member.mention} sent you. When you make your first purchase "
            f"{where_to_buy(bot)}, they get {plural(bot.referral_tokens, 'free token')}.")


def _server_label(bot, guild_id: int) -> str:
    g = bot.get_guild(guild_id) if hasattr(bot, "get_guild") else None
    return f"server **{discord.utils.escape_markdown(g.name)}** (`{guild_id}`)" if g else f"server `{guild_id}`"


def _grant_label(bot, g: Grant) -> str:
    if g.kind == "member":
        return f"<@{g.id}>"
    if g.kind == "role":
        return f"<@&{g.id}>" + (f" in {_server_label(bot, g.guild)}" if g.guild else "")
    return _server_label(bot, g.id)


async def whitelist_change(bot: BaseBot, interaction: discord.Interaction, add: bool,
                           member: discord.abc.User | None = None, role: discord.Role | None = None,
                           server: str = "", account: str = "") -> str:
    """Add or remove one grant (``/whitelist add|remove``); returns the reply."""
    if not bot.is_admin(interaction.user):
        return "Only whitelist admins can change the whitelist."
    accounts = pool(bot)
    if accounts is None:
        return "Building isn't switched on for this bot."
    server = server.strip()
    if sum(bool(x) for x in (member, role, server)) != 1:
        return "Pick exactly one of `member`, `role` or `server`."
    if member is not None:
        grant = Grant("member", member.id)
    elif role is not None:
        grant = Grant("role", role.id, guild=getattr(getattr(role, "guild", None), "id", None))
    elif server.lower() == "this":
        if interaction.guild_id is None:
            return "`this` only works in a server: give the server's ID instead."
        grant = Grant("server", interaction.guild_id)
    elif server.isdigit():
        grant = Grant("server", int(server))
    else:
        return f"{server!r} isn't a server ID (or `this`)."
    account = account.strip() or None
    if account is not None and accounts.multi:
        if accounts.get(account) is None:
            names = ", ".join(s.name for s in accounts.services if s.name)
            return f"No account called {account!r}. Accounts: {names}."
    else:
        account = None  # one account: there's nothing to choose
    grant = Grant(grant.kind, grant.id, account, grant.guild)
    who = _grant_label(bot, grant)
    where = f"account **{account}**" if account else ("any account" if accounts.multi else "the bot's account")
    if add:
        if not bot.whitelist.add(grant):
            return f"{who} can already build on {where}."
        everyone = " Everyone in it" if grant.kind == "server" else ""
        return f"\N{WHITE HEAVY CHECK MARK} {who} added.{everyone or ' They'} can now build on {where}."
    gone = bot.whitelist.remove(grant.kind, grant.id, account)
    if not gone:
        return f"{who} wasn't on the whitelist{f' for account {account}' if account else ''}."
    return f"\N{WASTEBASKET} Removed {who} ({gone} grant{'s' if gone != 1 else ''})."


def whitelist_text(bot: BaseBot) -> str:
    """What ``/whitelist list`` shows: who's allowed by .env, then the grants."""
    multi = (p := pool(bot)) is not None and p.multi
    env = ([f"<@{i}> (admin)" for i in sorted(bot.admin_ids)]
           + [f"<@{i}>" for i in sorted(bot.build_user_ids - bot.admin_ids)]
           + [f"<@&{i}>" for i in sorted(bot.build_role_ids)])
    lines = ["**Set in .env** (every account): " + (", ".join(env) or "nobody")]
    if not bot.whitelist.grants:
        lines.append("**Whitelist:** empty. Add someone with `/whitelist add`.")
    else:
        lines.append("**Whitelist:**")
        for g in sorted(bot.whitelist.grants, key=lambda g: (g.kind, g.id, g.account or "")):
            on = f" \N{RIGHTWARDS ARROW} {g.account or 'any account'}" if multi else ""
            lines.append(f"\N{BULLET} {g.kind}: {_grant_label(bot, g)}{on}")
    text = "\n".join(lines)
    return text if len(text) <= 1900 else text[:1880] + "\n…"


def _register_whitelist(bot: BaseBot) -> None:
    group = app_commands.Group(name="whitelist", default_permissions=ADMIN_ONLY, description="Choose which servers, members and roles may build "
                                                             "(whitelist admins only)")

    async def server_choices(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        if not bot.is_admin(interaction.user):
            return []
        out = [app_commands.Choice(name="This server", value="this")] if interaction.guild_id else []
        out += [app_commands.Choice(name=g.name[:100], value=str(g.id)) for g in bot.guilds]
        return [c for c in out if current.lower() in c.name.lower() or current in c.value][:25]

    async def account_choices(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        names = [s.name for s in pool(bot).services if s.name] if bot.builder else []
        return [app_commands.Choice(name=n, value=n) for n in names if current.lower() in n.lower()][:25]

    described = app_commands.describe(
        member="A member (counts in every server)", role="A role (counts in its own server)",
        server="A server: `this`, or pick one the bot is in, or paste its ID (everyone in it)",
        account="Which game account (leave empty for any)")
    choices = app_commands.autocomplete(server=server_choices, account=account_choices)

    @group.command(name="add", description="Let a member, role or server build")
    @described
    @choices
    async def add(interaction: discord.Interaction, member: discord.User | None = None,
                  role: discord.Role | None = None, server: str = "", account: str = ""):
        text = await whitelist_change(bot, interaction, True, member, role, server, account)
        await interaction.response.send_message(text, ephemeral=True)

    @group.command(name="remove", description="Stop a member, role or server building")
    @described
    @choices
    async def remove(interaction: discord.Interaction, member: discord.User | None = None,
                     role: discord.Role | None = None, server: str = "", account: str = ""):
        text = await whitelist_change(bot, interaction, False, member, role, server, account)
        await interaction.response.send_message(text, ephemeral=True)

    @group.command(name="list", description="Who may build, and on which accounts")
    async def list_(interaction: discord.Interaction):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only whitelist admins can see the whitelist.", ephemeral=True)
            return
        await interaction.response.send_message(whitelist_text(bot), ephemeral=True)

    bot.tree.add_command(group)


async def tokens_change(bot: BaseBot, interaction: discord.Interaction, how: str,
                        member: discord.abc.User, amount: int = 0) -> str:
    """``/tokens give|take|set|remove``; returns the reply."""
    if not bot.is_admin(interaction.user):
        return "Only bot admins can hand out tokens."
    if getattr(member, "bot", False):
        return "Bots can't have tokens."
    who = f"<@{member.id}>"
    if how == "remove":
        if not bot.tokens.remove(member.id, interaction.user.id):
            return f"{who} has no tokens to remove."
        if getattr(bot, "shop", None) is not None:
            bot.shop.sweep_due = 0.0  # their channel, if they have one, starts its countdown
        return f"\N{WASTEBASKET} Removed {who}: no tokens, and no more scanning or building through tokens."
    if amount < 0:
        return "The amount can't be negative."
    if how == "set":
        left = bot.tokens.set(member.id, amount, interaction.user.id)
    else:
        if amount == 0:
            return "Give or take at least 1."
        if how == "take" and not bot.tokens.known(member.id):
            return f"{who} has no tokens."
        left = bot.tokens.give(member.id, amount if how == "give" else -amount, interaction.user.id)
    note = ""
    if unlimited(bot, member):
        note = "\n(They're on the whitelist or in .env, so they never spend tokens anyway.)"
    elif bot.builder is None:
        note = "\n(Building isn't switched on, so tokens only pay for scans.)"
    if left and how != "take" and getattr(bot, "shop", None) is not None and not unlimited(bot, member):
        note += await _open_their_channel(bot, member.id)
    return f"\N{ADMISSION TICKETS} {who} now has **{left}** token{'s' if left != 1 else ''}.{note}"


async def _open_their_channel(bot: BaseBot, user_id: int) -> str:
    """After an admin gave them tokens: their own channel in the shop's server, if they have none
    (that's where they /scan and top up). Returns a note for the admin ("" if nothing changed)."""
    if bot.shop.channel_of(user_id) is not None:
        await bot.shop.ensure_channel(user_id)  # it stays: stops a countdown to closing it
        return ""
    try:
        ch = await bot.shop.ensure_channel(user_id)
    except Exception:  # noqa: BLE001 - they have their tokens either way
        log.exception("couldn't open %s's channel", user_id)
        return "\n(Their channel couldn't be opened: the bot's log says why.)"
    return f"\nOpened {ch.mention} for them." if ch is not None else "\n(They aren't in the shop's server: no channel.)"


def tokens_text(bot: BaseBot) -> str:
    """What ``/tokens list`` shows: everyone who has (or had) tokens, most first."""
    if not bot.tokens.balances:
        return "Nobody has tokens. Give some with `/tokens give`."
    rows = sorted(bot.tokens.balances.items(), key=lambda kv: (-kv[1], kv[0]))
    lines = [f"**Tokens** ({len(rows)} member{'s' if len(rows) != 1 else ''}, one token = one scan + build):"]
    lines += [f"\N{BULLET} <@{u}>: **{n}**" for u, n in rows]
    text = "\n".join(lines)
    return text if len(text) <= 1900 else text[:1880] + "\n…"


def balance_text(bot: BaseBot, user: discord.abc.User, asker: discord.abc.User) -> str:
    """What ``/tokens balance`` says about ``user`` (``asker``: who wants to know)."""
    you = user.id == asker.id
    who, has = ("You", "have") if you else (f"<@{user.id}>", "has")
    if unlimited(bot, user):
        return f"{who} don't need tokens: unlimited scans and builds." if you else \
            f"{who} doesn't need tokens: unlimited scans and builds."
    if bot.tokens.has_pass(user.id):
        end = int(bot.tokens.passes[user.id].timestamp())
        return f"\N{WHITE MEDIUM STAR} {who} {has} a season pass: unlimited scans and builds until <t:{end}:f>."
    get_more = (f"Buy some in <#{bot.shop.buy_channel_id}>" if bot.shop is not None
                else "Ask an admin for some")
    if not bot.tokens.known(user.id):
        return f"{who} {has} no tokens. {get_more}: {token_meaning(bot)}." if you else \
            f"{who} {has} no tokens."
    n = bot.tokens.balance(user.id)
    if free_mode(bot):
        how = ("One token builds one base. Screenshot scans and rescans are free; a replay link scan takes the "
               "token (and covers its build). `/resume` and Save & share are free.")
    else:
        how = ("One token is one `/scan` and one build of it (rescans are free until it builds; an unbuilt scan's "
               "token carries over to your next `/scan`). `/build` from a layout.json costs one too; "
               "`/resume` and Save & share are free.")
    text = f"\N{ADMISSION TICKETS} {who} {has} **{n}** token{'s' if n != 1 else ''}. {how}"
    record = bot.members.record(user.id)
    if you and record.bases:
        text += "\n\n" + voice.track_record(record.bases, record.minutes, record.share) + " · `/mybases` lists them"
    return text


def token_meaning(bot) -> str:
    """What one token buys, in a few words."""
    return ("one token builds one base (screenshot scans are free)" if free_mode(bot)
            else "one token is one scan + build")


BASES_PER_PAGE = 6  # bases on one page of /bases (a 3 x 2 picture grid)


def town_hall_level(layout: Layout) -> int | None:
    return next((b.level for b in layout.buildings if b.type == "town_hall" and b.level), None)


def _expires(s: Saved) -> int:
    return int(s.saved_at + KEEP_SECONDS)


def _base_name(s: Saved) -> str:
    return discord.utils.escape_markdown(s.title) or f"Base #{s.id}"


def _base_line(s: Saved) -> str:
    """One saved base in a few words, for the list pages."""
    walls = sum(b.type == "wall" for b in s.layout.buildings)
    th = town_hall_level(s.layout)
    bits = [f"TH{th}"] if th else []
    bits.append(f"{len(s.layout.buildings) - walls} buildings, {walls} walls")
    link = f" · [Open in game]({s.link})" if s.link.startswith(("http://", "https://")) else ""
    return (" · ".join(bits) + f"\nSaved <t:{int(s.saved_at)}:R> · expires <t:{_expires(s)}:d>{link}")


def library_summary(saved: list[Saved], total: int, now: float | None = None) -> str:
    """The numbers at the top of every /bases page."""
    now = time.time() if now is None else now
    week = sum(s.saved_at >= now - 7 * 86400 for s in saved)
    soon = sum(_expires(s) <= now + 30 * 86400 for s in saved)
    shown = f"**{len(saved)}** of **{total}** match" if len(saved) != total else f"**{total}** saved"
    savers = len({s.saved_by for s in saved if s.saved_by})
    lines = [f"{shown} · **{week}** this week · **{soon}** expire within 30 days · "
             f"saved by **{savers}** member{'s' if savers != 1 else ''}"]
    if saved:
        lines.append(f"Newest <t:{int(max(s.saved_at for s in saved))}:R> · "
                     f"bases are kept {KEEP_SECONDS // 86400} days after their last save")
    return "\n".join(lines)


async def _picture(bot: BaseBot, s: Saved) -> tuple[bytes, bool]:
    """(PNG, is it the in-game screenshot) for saved base ``s``: the blueprint if no screenshot was kept."""
    shot = await asyncio.to_thread(bot.library.screenshot, s.id)
    if shot is not None:
        return shot, True
    return await asyncio.to_thread(render_png_bytes, s.layout), False


async def library_page(bot: BaseBot, saved: list[Saved], page: int, total: int) -> dict:
    """Message contents for list page ``page`` of /bases: the summary, a numbered picture grid
    and a line about each base on it."""
    pages = max(1, -(-len(saved) // BASES_PER_PAGE))
    chunk = saved[page * BASES_PER_PAGE:(page + 1) * BASES_PER_PAGE]
    pictures = [(await _picture(bot, s))[0] for s in chunk]
    sheet = await asyncio.to_thread(contact_sheet, pictures)
    e = discord.Embed(title="\N{CLASSICAL BUILDING} Base library", colour=looks.SCAN,
                      description=library_summary(saved, total))
    first = page * BASES_PER_PAGE
    for n, s in enumerate(chunk):
        e.add_field(name=f"{n + 1}. {_base_name(s)} · #{s.id}"[:256], value=_base_line(s)[:1024], inline=False)
    e.set_image(url="attachment://bases.png")
    e.set_footer(text=f"Page {page + 1} of {pages} · bases {first + 1}-{first + len(chunk)} of {len(saved)} · "
                      "pick one below to see it full size")
    return {"embed": e, "attachments": [discord.File(io.BytesIO(sheet), filename="bases.png")]}


async def base_page(bot: BaseBot, saved: list[Saved], i: int) -> dict:
    """Message contents (embed, picture) for saved base ``i`` of ``saved``, full size."""
    s = saved[i]
    shot, real = await _picture(bot, s)
    name = "base.png" if real else "blueprint.png"
    e = discord.Embed(title=looks.fit(f"\N{CLASSICAL BUILDING} {_base_name(s)}"), colour=looks.SCAN,
                      description=f"[Open the layout in Clash of Clans]({s.link})\n`{s.link}`")
    th = town_hall_level(s.layout)
    if th:
        e.add_field(name="\N{CROWN} Town Hall", value=f"Level **{th}**")
    counts = Counter(get_type(b.type).category for b in s.layout.buildings)
    for label, cats in looks.GROUPS:
        if label.endswith("Town Hall"):
            continue
        if n := sum(counts.get(c, 0) for c in cats):
            e.add_field(name=label, value=f"**{n}**")
    e.add_field(name="Saved", value=f"<t:{int(s.saved_at)}:R>")
    e.add_field(name="Expires", value=f"<t:{_expires(s)}:D>")
    e.set_image(url=f"attachment://{name}")
    e.set_footer(text=f"Base {i + 1} of {len(saved)} · #{s.id}" + ("" if real else " · no screenshot kept, "
                                                                                    "showing the blueprint"))
    return {"embed": e, "attachments": [discord.File(io.BytesIO(shot), filename=name)]}


class BasesView(discord.ui.View):
    """/bases: list pages (summary, picture grid, a line a base) and, picked from the menu, one
    base full size with its link; Previous / Next turn pages or bases."""

    def __init__(self, bot: BaseBot, saved: list[Saved], owner: int, total: int | None = None):
        super().__init__(timeout=15 * 60)
        self.bot, self.saved, self.owner = bot, saved, owner
        self.total = len(saved) if total is None else total
        self.page, self.i = 0, None  # i: the base shown full size, None on the list
        self.refresh()

    @property
    def pages(self) -> int:
        return max(1, -(-len(self.saved) // BASES_PER_PAGE))

    def refresh(self) -> None:
        self.clear_items()
        prev = discord.ui.Button(label="Previous", emoji="\N{BLACK LEFT-POINTING TRIANGLE}",
                                 style=discord.ButtonStyle.secondary, row=0)
        nxt = discord.ui.Button(label="Next", emoji="\N{BLACK RIGHT-POINTING TRIANGLE}",
                                style=discord.ButtonStyle.secondary, row=0)
        if self.i is None:
            prev.disabled, nxt.disabled = self.page == 0, self.page >= self.pages - 1
        else:
            prev.disabled, nxt.disabled = self.i == 0, self.i >= len(self.saved) - 1
        prev.callback = lambda it: self.turn(it, -1)
        nxt.callback = lambda it: self.turn(it, 1)
        self.add_item(prev)
        self.add_item(nxt)
        if self.i is not None:
            back = discord.ui.Button(label="Back to list", emoji="\N{SPIRAL NOTE PAD}",
                                     style=discord.ButtonStyle.primary, row=0)
            back.callback = self.to_list
            self.add_item(back)
            link = self.saved[self.i].link
            if link.startswith(("http://", "https://")):
                self.add_item(discord.ui.Button(label="Open in Clash of Clans", emoji="\N{CROSSED SWORDS}",
                                                url=link, row=0))
        first = self.page * BASES_PER_PAGE
        chunk = self.saved[first:first + BASES_PER_PAGE]
        pick = discord.ui.Select(placeholder="See a base full size", row=1, options=[
            discord.SelectOption(label=f"{n + 1}. {s.title or f'Base #{s.id}'}"[:100], value=str(first + n),
                                 default=first + n == self.i,
                                 description=f"{len(s.layout.buildings)} pieces"
                                             + (f" · TH{th}" if (th := town_hall_level(s.layout)) else ""))
            for n, s in enumerate(chunk)])
        pick.callback = lambda it: self.show(it, int(pick.values[0]))
        self.add_item(pick)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return interaction.user.id == self.owner

    async def _redraw(self, interaction: discord.Interaction) -> None:
        self.refresh()
        await interaction.response.defer()
        content = (await library_page(self.bot, self.saved, self.page, self.total) if self.i is None
                   else await base_page(self.bot, self.saved, self.i))
        await interaction.edit_original_response(**content, view=self)

    async def turn(self, interaction: discord.Interaction, step: int) -> None:
        if self.i is None:
            self.page = max(0, min(self.pages - 1, self.page + step))
        else:
            self.i = max(0, min(len(self.saved) - 1, self.i + step))
            self.page = self.i // BASES_PER_PAGE  # the list opens where this base is
        await self._redraw(interaction)

    async def show(self, interaction: discord.Interaction, i: int) -> None:
        self.i = i
        await self._redraw(interaction)

    async def to_list(self, interaction: discord.Interaction) -> None:
        self.i = None
        await self._redraw(interaction)


def placeholder_base_name(link: str, layout: Layout, now: float | None = None) -> str:
    """A name for a base added without one: its Town Hall level (from the link, else the scan)
    and the day it was added, e.g. "TH16 base · 14 Dec 2026"."""
    th = link_th(link) or town_hall_level(layout)
    day = time.strftime("%d %b %Y", time.gmtime(time.time() if now is None else now)).lstrip("0")
    return f"{f'TH{th} base' if th else 'Base'} · {day}"


def link_th(link: str) -> int | None:
    """The Town Hall level a layout link is for (``id=TH16:...``), if it says."""
    import re
    from urllib.parse import unquote

    m = re.search(r"[?&]id=TH(\d+)", unquote(link))
    return int(m.group(1)) if m else None


def base_th(s: Saved) -> int | None:
    """A saved base's Town Hall level: from its link, else what the scan read, else its name."""
    import re

    th = link_th(s.link) or town_hall_level(s.layout)
    if th:
        return th
    m = re.search(r"\bTH ?(\d{1,2})\b", s.title or "", re.I)
    return int(m.group(1)) if m else None


async def alert_new_bases(bot: BaseBot, added: list[Saved]) -> int:
    """DM the members who asked (``/townhall alerts``) about bases just added at their Town Hall
    level: one message each, however many were added. Returns how many DMs went out."""
    by_th: dict[int, list[Saved]] = {}
    for s in added:
        if th := base_th(s):
            by_th.setdefault(th, []).append(s)
    sent = 0
    for th, bases in by_th.items():
        lines = [f"\N{BULLET} **{_base_name(s)}**" + (f" · [Open in Clash of Clans]({s.link})"
                                                     if s.link.startswith(("http://", "https://")) else "")
                 for s in bases[:10]]
        text = (f"\N{GHOST} New TH{th} base{'s' if len(bases) != 1 else ''} in the library:\n" + "\n".join(lines)
                + "\n\n`/bases` shows them with pictures. `/townhall alerts:False` stops these.")
        for uid in bot.members.watching(th):
            try:
                user = bot.get_user(uid) or await bot.fetch_user(uid)
                await user.send(looks._clip(text, 2000))
                sent += 1
            except discord.HTTPException as e:
                log.info("couldn't DM %s about new TH%s bases (%s)", uid, th, e)
    return sent


def alert_later(bot: BaseBot, added: list[Saved]) -> None:
    """``alert_new_bases`` in the background (the admin's reply doesn't wait for the DMs)."""
    if not added:
        return

    async def go() -> None:
        try:
            await alert_new_bases(bot, added)
        except Exception:  # noqa: BLE001 - only alerts
            log.exception("new-base alerts failed")

    tasks = getattr(bot, "reminders", None)
    if tasks is None:
        tasks = bot.reminders = set()
    task = asyncio.create_task(go())
    tasks.add(task)
    task.add_done_callback(tasks.discard)


def _as_png(data: bytes) -> bytes:
    """``data`` (any image Pillow reads) as PNG; ValueError if it isn't a picture."""
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError as e:  # far more pixels than any screenshot
        raise ValueError("That picture is far too big: send a normal screenshot of the base.") from e
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("That file isn't a picture Discord can show.") from e
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


MAX_LINKS = 20  # layout links /addbase takes at once (about 30 s each on the emulator)


async def _keep_base(bot: BaseBot, link: str, png: bytes, name: str, user_id: int) -> tuple[Saved, Saved | None, Layout]:
    """Scan ``png`` and keep it in the library with ``link``: (the saved base, the same base it
    replaced if any, what the scan read; empty if it couldn't read it)."""
    layout = Layout()
    try:
        layout = (await scan_attachment(bot.scanner, CapturedImage(png, "base.png"), name)).layout
    except Exception as e:  # noqa: BLE001 - kept anyway, it just won't match later scans
        log.info("couldn't read the base added to the library: %s", e)
    name = name or placeholder_base_name(link, layout)
    old = await asyncio.to_thread(bot.library.find, layout) if layout.buildings else None
    saved = await asyncio.to_thread(bot.library.save, layout, link, name, user_id, screenshot=png)
    return saved, old, layout


def _kept_line(saved: Saved, old: Saved | None, layout: Layout) -> str:
    line = f"**{_base_name(saved)}** (#{saved.id})"
    if not layout.buildings:
        return line + ": \N{WARNING SIGN} couldn't read the base, so later scans of it won't show the link"
    line += f": read {len(layout.buildings)} pieces"
    return line + (f", replaced **{_base_name(old)}** (the same base)" if old else "")


async def add_base(bot: BaseBot, interaction: discord.Interaction, links: str,
                   screenshot: discord.Attachment | None = None, name: str = "", account: str = "") -> None:
    """/addbase: keep layout links in the library with a screenshot of each base. With
    ``screenshot`` (one link only) that's the picture; without one the bot opens each link in
    the game on a free account and takes its own (basebot/layout_link.py). Each screenshot is
    scanned too, so a later /scan of the same base shows the link, as for a base the bot built."""
    from .layout_link import layout_links

    if not bot.is_admin(interaction.user):
        await interaction.response.send_message("Only bot admins can add bases to the library.", ephemeral=True)
        return
    found = layout_links(links)
    if not found:
        await interaction.response.send_message(
            "That isn't a Clash of Clans layout link. Copy it in the game (Layout Editor, **Share**): it looks "
            "like `https://link.clashofclans.com/en?action=OpenLayout&id=TH16%3AWB%3A...`. Paste several "
            "separated by spaces to add them all.", ephemeral=True)
        return
    if len(found) > MAX_LINKS:
        await interaction.response.send_message(f"That's {len(found)} links: add at most {MAX_LINKS} at a time.",
                                                ephemeral=True)
        return
    if screenshot is not None:
        if len(found) > 1:
            await interaction.response.send_message(
                "A screenshot only goes with one link. Leave it out to have the bot screenshot every link "
                "itself.", ephemeral=True)
            return
        if Path(screenshot.filename).suffix.lower() not in IMAGE_EXTS or screenshot.size > MAX_UPLOAD:
            await interaction.response.send_message("Attach a screenshot of the base (a picture, at most 50 MB).",
                                                    ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            png = await asyncio.to_thread(_as_png, await screenshot.read())
        except ValueError as e:
            await interaction.followup.send(str(e), ephemeral=True)
            return
        saved, old, layout = await _keep_base(bot, found[0], png, name, interaction.user.id)
        if old is None:
            alert_later(bot, [saved])
        page = await base_page(bot, [saved], 0)
        await interaction.followup.send(f"\N{WHITE HEAVY CHECK MARK} Added {_kept_line(saved, old, layout)}.",
                                        embed=page["embed"], files=page["attachments"], ephemeral=True)
        return
    await add_linked_bases(bot, interaction, found, name, account)


async def add_linked_bases(bot: BaseBot, interaction: discord.Interaction, links: list[str], name: str = "",
                           account: str = "") -> None:
    """``add_base`` without a screenshot: one free account opens each link in turn, screenshots
    the base and puts the game back on the village; the account is held until they're all done."""
    if bot.builder is None:
        await interaction.response.send_message(
            "Screenshotting links needs the bot's emulator, which isn't set up. Attach a screenshot instead.",
            ephemeral=True)
        return
    svc = await pick_account(bot, interaction, account)
    if svc is False:
        return
    if svc is None:
        svc = next((s for s in pool(bot).services if s.reserve()), None)
        if svc is None:
            await interaction.response.send_message(
                f"{busy_message(bot, None, list(pool(bot).services))} Try again when it's done.", ephemeral=True)
            return
    elif not svc.reserve():
        await interaction.response.send_message(f"{busy_message(bot, svc)} Try again when it's done.", ephemeral=True)
        return
    import cv2

    lines: list[str] = []
    last: Saved | None = None
    added = 0
    new: list[Saved] = []  # not the same base as one already kept: worth an alert
    try:
        await interaction.response.defer(ephemeral=True, thinking=True)
        where = on_account(svc, bot)
        status = await interaction.followup.send(
            f"\N{CAMERA} Opening {len(links)} layout link{'s' if len(links) != 1 else ''} in the game{where}, "
            f"about {len(links) * 30 // 60 + 1} min. Leave that emulator alone until it's done.",
            ephemeral=True, wait=True)
        for i, link in enumerate(links, 1):
            label = f"{i}. " if len(links) > 1 else ""
            have = await asyncio.to_thread(bot.library.by_link, link)
            if have is not None:
                lines.append(f"{label}already in the library: **{_base_name(have)}** (#{have.id})")
            else:
                try:
                    frame = await asyncio.to_thread(svc.capture_layout, link)
                except Exception as e:  # noqa: BLE001 - e.g. a frozen emulator's adb timing out
                    expected = isinstance(e, BuildNotReady)
                    if not isinstance(e, (BuildNotReady, RuntimeError)):
                        log.exception("opening a layout link failed")
                    lines.append(f"{label}\N{CROSS MARK} couldn't open it: "
                                 f"{e if expected else f'`{type(e).__name__}`: {e}'}")
                    # the account itself is stuck (anything but the link not opening): stop
                    if not expected or "emulator" in str(e) or "village" in str(e):
                        lines += [f"{n}. not tried" for n in range(i + 1, len(links) + 1)]
                        break
                else:
                    ok, png = cv2.imencode(".png", frame)
                    each = f"{name} {i}" if name and len(links) > 1 else name
                    last, old, layout = await _keep_base(bot, link, png.tobytes(), each, interaction.user.id)
                    added += 1
                    if old is None:
                        new.append(last)
                    lines.append(f"{label}\N{WHITE HEAVY CHECK MARK} {_kept_line(last, old, layout)}")
            if i < len(links):
                try:
                    await status.edit(content=f"\N{CAMERA} {i} of {len(links)} done{where}\n" + "\n".join(lines))
                except discord.HTTPException:
                    pass
    finally:
        free_account(bot, svc)
    alert_later(bot, new)
    text = (f"Added **{added}** of {len(links)} base{'s' if len(links) != 1 else ''} to the library"
            f"{on_account(svc, bot)}:\n" + "\n".join(lines))
    kw = {}
    if len(links) == 1 and last is not None:
        page = await base_page(bot, [last], 0)
        kw = {"embed": page["embed"], "files": page["attachments"]}
    try:
        await interaction.followup.send(looks._clip(text, 2000), ephemeral=True, **kw)
    except discord.HTTPException as e:  # 20 slow links can outlast the interaction (15 minutes): a DM instead
        log.warning("/addbase: couldn't reply (%s), sending the result by DM", e)
        try:
            await interaction.user.send(looks._clip(text, 2000))
        except discord.HTTPException:
            log.warning("/addbase: couldn't DM the result either:\n%s", text)


async def remove_base(bot: BaseBot, interaction: discord.Interaction, number: int) -> None:
    """/removebase: take base #``number`` (as /bases shows it) out of the library."""
    if not bot.is_admin(interaction.user):
        await interaction.response.send_message("Only bot admins can remove bases.", ephemeral=True)
        return
    s = await asyncio.to_thread(bot.library.get, number)
    if s is None or not await asyncio.to_thread(bot.library.remove, number):
        await interaction.response.send_message(f"There's no base #{number} in the library.", ephemeral=True)
        return
    await interaction.response.send_message(f"\N{WASTEBASKET} Removed **{_base_name(s)}** (#{number}) from the "
                                            "library.", ephemeral=True)


def bases_for(bot: BaseBot, uid: int, everything: list[Saved], th: int | None = None,
              every: bool = False) -> tuple[list[Saved], str]:
    """The bases /bases shows (and a line saying which): Town Hall ``th``, else the member's own
    (``/townhall``) when there are bases at it, else all of them."""
    if every or (th is None and bot.members.th(uid) is None):
        return everything, ""
    level = th or bot.members.th(uid)
    at = [s for s in everything if base_th(s) == level]
    if at:
        how = "" if th else " (yours: `every:True` for all)"
        return at, f"\N{CROWN} **TH{level}** bases{how}"
    if th:
        return [], f"No TH{th} bases saved yet. `/bases` on its own shows them all."
    return everything, f"No TH{level} bases yet, so here's every level."


def may_see_bases(bot: BaseBot, interaction: discord.Interaction) -> bool:
    """/bases: everyone in BASES_GUILD_IDS, bot admins anywhere."""
    return bot.is_admin(interaction.user) or interaction.guild_id in getattr(bot, "bases_guild_ids", ())


def _register_bases(bot: BaseBot) -> None:
    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="addbase", description="Add bases to the library from layout links; the bot screenshots "
                                                  "them itself (bot admins only)")
    @app_commands.describe(links="One or more layout links from the game (Layout Editor, Share), separated by "
                                 f"spaces: up to {MAX_LINKS}",
                           screenshot="Optional, one link only: your own zoomed-out screenshot of the whole base "
                                      "(default: the bot opens the link in the game and takes one)",
                           name="Optional name, e.g. the player or the base style (default: its Town Hall "
                                "level and today's date; numbered when there are several links)",
                           account="Optional: which game account opens the links (default: the first free one)")
    async def addbase(interaction: discord.Interaction, links: str, screenshot: discord.Attachment | None = None,
                      name: app_commands.Range[str, 0, 80] = "", account: str = ""):
        await add_base(bot, interaction, links, screenshot, name.strip(), account.strip())

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="removebase", description="Take a base out of the library (bot admins only)")
    @app_commands.describe(number="The base's number: the # at the bottom of its page in /bases")
    async def removebase(interaction: discord.Interaction, number: app_commands.Range[int, 1]):
        await remove_base(bot, interaction, number)

    @app_commands.guild_only()
    @bot.tree.command(name="bases", description="Browse the saved bases: pictures and layout links")
    @app_commands.describe(th="Only this Town Hall level (default: yours, from /townhall)",
                           every="Show every Town Hall level")
    async def bases(interaction: discord.Interaction, th: app_commands.Range[int, TH_MIN, TH_MAX] | None = None,
                    every: bool = False):
        if not may_see_bases(bot, interaction):
            await interaction.response.send_message("`/bases` isn't available in this server.", ephemeral=True)
            return
        everything = await asyncio.to_thread(bot.library.all)
        if not everything:
            await interaction.response.send_message("No bases saved yet. They're kept when someone presses "
                                                    "**Save & share** under a finished build, or added with "
                                                    "`/addbase`.", ephemeral=True)
            return
        shown, note = bases_for(bot, interaction.user.id, everything, th, every)
        shop = getattr(bot, "shop", None)
        if shop is not None and not shop.has_spot(interaction.user.id) and shop.spots_line():
            note = "\n".join(x for x in (note, shop.spots_line()) if x)
        if not shown:
            await interaction.response.send_message(note, ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        page = await library_page(bot, shown, 0, len(everything))
        if note:
            page["embed"].description = f"{note}\n{page['embed'].description}"
        await interaction.followup.send(embed=page["embed"], files=page["attachments"],
                                        view=BasesView(bot, shown, interaction.user.id, len(everything)),
                                        ephemeral=True)


def _register_tokens(bot: BaseBot) -> None:
    group = app_commands.Group(name="tokens", description="Scan + build tokens (one token = one scan and its build)")

    @group.command(name="give", description="Give a member tokens (bot admins only)")
    @app_commands.describe(member="Who gets them", amount="How many (one = one scan + build)")
    async def give(interaction: discord.Interaction, member: discord.User,
                   amount: app_commands.Range[int, 1, 10000] = 1):
        await interaction.response.defer(ephemeral=True, thinking=True)  # it may open their channel first
        await interaction.followup.send(await tokens_change(bot, interaction, "give", member, amount),
                                        ephemeral=True)

    @group.command(name="take", description="Take tokens away from a member (bot admins only)")
    @app_commands.describe(member="From whom", amount="How many")
    async def take(interaction: discord.Interaction, member: discord.User,
                   amount: app_commands.Range[int, 1, 10000] = 1):
        await interaction.response.send_message(await tokens_change(bot, interaction, "take", member, amount),
                                                ephemeral=True)

    @group.command(name="set", description="Set how many tokens a member has (bot admins only)")
    @app_commands.describe(member="Whose", amount="Their new number of tokens")
    async def set_(interaction: discord.Interaction, member: discord.User,
                   amount: app_commands.Range[int, 0, 10000]):
        await interaction.response.defer(ephemeral=True, thinking=True)
        await interaction.followup.send(await tokens_change(bot, interaction, "set", member, amount),
                                        ephemeral=True)

    @group.command(name="remove", description="Take all a member's tokens and their access through them "
                                              "(bot admins only)")
    @app_commands.describe(member="Who")
    async def remove(interaction: discord.Interaction, member: discord.User):
        await interaction.response.send_message(await tokens_change(bot, interaction, "remove", member),
                                                ephemeral=True)

    @group.command(name="list", description="Everyone's tokens (bot admins only)")
    async def list_(interaction: discord.Interaction):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can see everyone's tokens.", ephemeral=True)
            return
        await interaction.response.send_message(tokens_text(bot), ephemeral=True)

    @group.command(name="balance", description="How many tokens you (or, for admins, someone else) have")
    @app_commands.describe(member="Whose (bot admins only; default: yours)")
    async def balance(interaction: discord.Interaction, member: discord.User | None = None):
        if member is not None and member.id != interaction.user.id and not bot.is_admin(interaction.user):
            await interaction.response.send_message("You can only see your own tokens.", ephemeral=True)
            return
        await interaction.response.send_message(balance_text(bot, member or interaction.user, interaction.user),
                                                ephemeral=True)

    bot.tree.add_command(group)


async def pick_account(bot: BaseBot, interaction: discord.Interaction, name: str):
    """The account called ``name`` (None when no name was given), or False after replying that
    there's no such account."""
    if not name or bot.builder is None:
        return None
    svc = pool(bot).get(name)
    if svc is None:
        names = ", ".join(s.name for s in pool(bot).services if s.name) or "none"
        await interaction.response.send_message(
            f"No account called {name!r}. Accounts: {names}." if bot.is_admin(interaction.user)
            else "Leave `account` empty: it's only for bot admins.", ephemeral=True)
        return False
    if bot.may_build(interaction.user) and svc not in mine(bot, interaction.user):
        await interaction.response.send_message(not_yours(svc), ephemeral=True)
        return False
    return svc


async def resume_build(bot: BaseBot, interaction: discord.Interaction, account: str = "") -> bool:
    svc = await pick_account(bot, interaction, account)
    if svc is False:
        return False
    say = interaction.response.send_message
    if pool(bot) is None:
        await say("Building isn't switched on for this bot.", ephemeral=True)
        return False
    if not usable(bot, interaction.user):
        await say_no_access(bot, interaction, "build")
        return False
    allowed = mine(bot, interaction.user)
    ours = BuildPool(allowed) if allowed else None  # only the accounts this person may carry on with
    if svc is None and ours is None:
        await say("You don't have a build to carry on with: `/resume` carries on with a build you started.",
                  ephemeral=True)
        return False
    if svc is not None and svc.issue is not None:
        await say(out_of_use_message(bot, bot.is_admin(interaction.user), svc), ephemeral=True)
        return False
    # Busy: its own build still running (nothing has stopped), or something else using the account
    # (which may clear slot 3). Never queue a resume behind it: it would build the same pieces again.
    busy = [s for s in ([svc] if svc is not None else ours.services) if s.busy]
    if busy:
        await say(f"{busy_message(bot, busy[0])} `/resume` is for a build that stopped: try again once it's done.",
                  ephemeral=True)
        return False
    if svc is not None:
        found = (svc, r) if (r := svc.last_stopped()) is not None else None
    else:
        found = ours.last_stopped()
    if found is None:
        await say("Nothing to carry on with: the last build finished and placed everything it could.", ephemeral=True)
        return False
    svc, stopped = found
    if stopped.gone:  # slot 3 was cleared or disturbed since: its pieces aren't there to carry on from
        await say(stopped.gone, ephemeral=True)
        return False
    title = stopped.layout.title or f"build {stopped.run_dir.name}"
    return await start_build(bot, interaction, stopped.layout, title, resume=stopped, service=svc)


def update_targets(bot: BaseBot) -> tuple[list[tuple[object, object, str]], list[tuple[object, str]]]:
    """Where an announcement would go: ([(server, channel, how chosen)], [(server, why skipped)])."""
    go, skip = [], []
    for g in sorted(bot.guilds, key=lambda g: g.name.lower()):
        ch, why = pick_channel(g, bot.updates.get(g.id), bot.channels_in(g.id))
        if ch is None:
            skip.append((g, why))
        else:
            go.append((g, ch, why))
    return go, skip


async def send_announcement(bot: BaseBot, embed: discord.Embed) -> str:
    """Post ``embed`` in every server's update channel; returns a report of where it went."""
    go, skip = update_targets(bot)
    sent, failed = [], []
    for g, ch, _ in go:
        try:
            await ch.send(embed=embed)
            sent.append(g)
        except discord.HTTPException as e:  # permissions changed, channel gone, Discord hiccup
            failed.append((g, getattr(e, "text", "") or str(e)))
    lines = [f"\N{WHITE HEAVY CHECK MARK} Sent to **{len(sent)}** server{'s' if len(sent) != 1 else ''}."]
    if skip:
        lines.append("Skipped: " + "; ".join(f"{discord.utils.escape_markdown(g.name)} ({why})" for g, why in skip))
    if failed:
        lines.append("\N{CROSS MARK} Failed: " + "; ".join(
            f"{discord.utils.escape_markdown(g.name)} ({why})" for g, why in failed))
    return looks._clip("\n".join(lines), 1900)


class AnnounceModal(discord.ui.Modal, title="Announce an update"):
    """``/announce``: write the update, then check a preview before it goes to every server."""

    def __init__(self, bot: BaseBot):
        super().__init__(timeout=30 * 60)
        self.bot = bot
        self.heading = discord.ui.TextInput(label="Title", max_length=200, placeholder="Builds are faster")
        self.body = discord.ui.TextInput(label="What's new", style=discord.TextStyle.paragraph, max_length=3800,
                                         placeholder="Traps now go down in half the time…")
        self.add_item(self.heading)
        self.add_item(self.body)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        embed = looks.announcement_embed(self.heading.value.strip(), self.body.value.strip())
        go, skip = update_targets(self.bot)
        where = "\n".join(f"\N{BULLET} {discord.utils.escape_markdown(g.name)} \N{RIGHTWARDS ARROW} {ch.mention}"
                          f" ({why})" for g, ch, why in go) or "nowhere: no server has a channel the bot can post in"
        if skip:
            where += "\nSkipped: " + "; ".join(f"{discord.utils.escape_markdown(g.name)} ({why})" for g, why in skip)
        await interaction.response.send_message(
            looks._clip(f"**Preview.** This will go to {len(go)} server{'s' if len(go) != 1 else ''}:\n{where}", 1900),
            embed=embed, view=AnnounceView(self.bot, embed, len(go)), ephemeral=True)


class AnnounceView(discord.ui.View):
    """Send / Cancel under an announcement's preview."""

    def __init__(self, bot: BaseBot, embed: discord.Embed, servers: int):
        super().__init__(timeout=30 * 60)
        self.bot, self.embed = bot, embed
        self.send_it.label = f"Send to {servers} server{'s' if servers != 1 else ''}"
        self.send_it.disabled = servers == 0

    @discord.ui.button(label="Send", emoji="\N{CHEERING MEGAPHONE}", style=discord.ButtonStyle.primary)
    async def send_it(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not self.bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can send announcements.", ephemeral=True)
            return
        self.stop()
        await interaction.response.edit_message(content="Sending…", view=None)
        report = await send_announcement(self.bot, self.embed)
        await interaction.edit_original_response(content=report)

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.stop()
        await interaction.response.edit_message(content="Cancelled: nothing was sent.", embed=None, view=None)


def may_set_updates(bot: BaseBot, interaction: discord.Interaction) -> bool:
    """Server admins (Manage Server) choose where their server gets updates; bot admins too."""
    perms = getattr(interaction.user, "guild_permissions", None)
    return bot.is_admin(interaction.user) or bool(perms and perms.manage_guild)


def updates_status(bot: BaseBot, guild) -> str:
    choice = bot.updates.get(guild.id)
    ch, why = pick_channel(guild, choice, bot.channels_in(guild.id))
    if choice == OFF:
        return "Update posts are **off** in this server. `/updates channel` turns them back on."
    if ch is None:
        return (f"Update posts can't go anywhere here right now ({why}). Pick a channel the bot can send "
                "messages and embed links in with `/updates channel`.")
    how = {"chosen": "the channel picked for them", "bot channel": "the bot's channel (the default)",
           "system channel": "the server's system channel (the default)"}[why]
    return f"Update posts go to {ch.mention}: {how}. Change it with `/updates channel`, or `/updates off`."


def _register_updates(bot: BaseBot) -> None:
    group = app_commands.Group(name="updates", description="Where this server gets news about the bot",
                               guild_only=True, default_permissions=discord.Permissions(manage_guild=True))

    async def refuse(interaction: discord.Interaction) -> bool:
        if may_set_updates(bot, interaction):
            return False
        await interaction.response.send_message("Only server admins (Manage Server) can change this.", ephemeral=True)
        return True

    @group.command(name="channel", description="Post the bot's update news in this channel")
    @app_commands.describe(channel="Where to post (default: this channel)")
    async def channel(interaction: discord.Interaction, channel: discord.TextChannel | None = None):
        if await refuse(interaction):
            return
        ch = channel or interaction.channel
        if not hasattr(ch, "permissions_for") or getattr(ch, "guild", None) is None:
            await interaction.response.send_message("Pick a text channel in this server.", ephemeral=True)
            return
        from .updates import can_post
        bot.updates.set(interaction.guild_id, ch.id)
        note = "" if can_post(ch, interaction.guild.me) else (
            "\n\N{WARNING SIGN} The bot can't post there yet: give it **Send Messages** and **Embed Links** "
            "in that channel.")
        await interaction.response.send_message(f"Update news will go to {ch.mention}.{note}", ephemeral=True)

    @group.command(name="off", description="Stop the bot's update news in this server")
    async def off(interaction: discord.Interaction):
        if await refuse(interaction):
            return
        bot.updates.turn_off(interaction.guild_id)
        await interaction.response.send_message("Update news is off here. `/updates channel` turns it back on.",
                                                ephemeral=True)

    @group.command(name="status", description="Where this server gets the bot's update news")
    async def status(interaction: discord.Interaction):
        await interaction.response.send_message(updates_status(bot, interaction.guild), ephemeral=True)

    bot.tree.add_command(group)

    @app_commands.default_permissions(administrator=True)  # hidden from members
    @bot.tree.command(name="announce", description="Send an update to every server the bot is in (bot admins only)")
    async def announce(interaction: discord.Interaction):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can send announcements.", ephemeral=True)
            return
        await interaction.response.send_modal(AnnounceModal(bot))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    issuelog.start(secrets=(cfg.discord_token, cfg.stripe_key, cfg.discord_client_secret, cfg.coc_api_token))
    if not cfg.discord_token:
        raise SystemExit("Set DISCORD_TOKEN in .env (see .env.example)")
    discord.VoiceClient.warn_nacl = False  # no voice features; silence PyNaCl/davey warnings
    discord.VoiceClient.warn_dave = False
    scanner = Scanner.default(cfg.detector_model, cfg.corner_model)
    builder = None
    whitelist = Whitelist()
    tokens = Tokens()
    shop_on = bool(cfg.stripe_key and cfg.buy_channel_id and cfg.stripe_prices)
    if cfg.stripe_key and not shop_on:
        log.warning("STRIPE_KEY is set but BUY_CHANNEL_ID or STRIPE_PRICES isn't: the shop is off")
    if (cfg.build_user_ids or cfg.build_role_ids or cfg.whitelist_admins or whitelist.grants or tokens.balances
            or shop_on):
        accounts = cfg.build_accounts or ((("", cfg.adb_serial),) if cfg.adb_serial else ())
        builder = BuildPool.from_accounts(accounts, adb=cfg.adb_path, min_free_gb=cfg.min_free_gb)
        import threading
        threading.Thread(target=builder.install_helpers, args=(log.info,), daemon=True).start()
        if cfg.detector_model:  # each finished base is scanned again, to check it (recheck.py)
            for svc in builder.services:
                svc.see = scanner.boxes
        if builder.multi:
            builder.adopt_reference()
            log.info("building on %d accounts: %s", len(builder.services),
                     ", ".join(f"{n} ({s})" for n, s in accounts))
            from .device import mumu_instances
            if running := mumu_instances():
                log.info("running MuMu instances: %s",
                         ", ".join(f"mumu:{i} = {a}" for i, a in sorted(running.items())))
        log.info("auto-building on for %d user(s), %d role(s), %d whitelist admin(s) and %d whitelist grant(s)",
                 len(cfg.build_user_ids), len(cfg.build_role_ids), len(cfg.whitelist_admins), len(whitelist.grants))
    bot = BaseBot(scanner, cfg.dev_guild_id, builder, cfg.build_user_ids, cfg.build_role_ids,
                  cfg.whitelist_admins, whitelist, cfg.allowed_channel_ids, UpdateChannels(), LayoutLibrary(),
                  tokens, Members(), cfg.members_intent)
    bot.keep_debug_days = cfg.keep_debug_days
    bot.free_scans = cfg.free_scans_per_day
    bot.try_channel_id = cfg.try_channel_id
    bot.share_url = cfg.share_url
    bot.referral_tokens = cfg.referral_tokens if shop_on else 0
    log.info("%d saved layout(s) with links", len(bot.library))
    if bot.free_scans:
        log.info("screenshot scans are free (Build it takes the token); %d free scan(s) a day without tokens%s",
                 bot.free_scans, f", in channel {bot.try_channel_id}" if bot.try_channel_id else "")
    if tokens.balances:
        log.info("%d member(s) with tokens, %d token(s) in all", len(tokens.balances), sum(tokens.balances.values()))
    if shop_on:
        from .buy import Shop
        from .shop import ShopStore, StripeAPI, parse_prices

        if cfg.stripe_key.startswith(("sk_live", "rk_live")):
            log.warning("STRIPE_KEY is a LIVE key: purchases take real money")
        shop = Shop(bot, StripeAPI(cfg.stripe_key), ShopStore(), parse_prices(cfg.stripe_prices),
                    cfg.buy_channel_id, cfg.shop_category, cfg.support_user_id, cfg.coc_api_token,
                    support_role_id=cfg.support_role_id, waitlist_role_id=cfg.waitlist_role_id)
        shop.image = cfg.shop_image
        if shop.image and not shop.image.startswith(("http://", "https://")) and not Path(shop.image).is_file():
            log.warning("SHOP_IMAGE %s isn't a link or an existing file; the shop message has no picture", shop.image)
        register_shop(bot, shop)
        log.info("shop on: shop message in channel %s", cfg.buy_channel_id)
    bot.build_gif = cfg.build_gif
    bot.auto_share = cfg.auto_share
    bot.reports = issuelog.Reports(issuelog.REPORTS_DIR)
    bot.build_state = BuildLedger(Path("data/build_state.json"))  # paid builds a restart would lose, etc.
    bot.scans = ScanStore()  # so the buttons under scans work after a restart
    bot.editor_url = cfg.editor_url
    bot.activity_port = cfg.activity_port
    bot.client_secret = cfg.discord_client_secret
    bot.status_dm_ids = cfg.status_dm_ids
    bot.bases_guild_ids = cfg.bases_guild_ids
    bot.usage = usage.UsageLog()
    if cfg.activity_port and not cfg.discord_client_secret:
        log.error("ACTIVITY_PORT is set but DISCORD_CLIENT_SECRET isn't: the editor Activity is off")
    if cfg.build_gif and not cfg.build_gif.startswith(("http://", "https://")) and not Path(cfg.build_gif).is_file():
        log.warning("BUILD_GIF %s isn't a link or an existing file; builds will show no GIF", cfg.build_gif)
        bot.build_gif = None
    bot.run(cfg.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
