"""The Stripe shop in Discord: the shop message, each customer's private channel, and the admin commands
/season and /refund. The bookkeeping is in basebot/shop.py.

  shop message          the bot keeps one message in BUY_CHANNEL_ID with a button per pack (no
                        command needed): pick one, pay on
                        Stripe's page, and the bot adds the tokens (or season pass), opens the
                        buyer's own channel in SHOP_CATEGORY (only once the payment is confirmed) with a welcome message, and turns
                        their pay message into a link to it, usually within seconds
  /season status|end|auto
                        when the season, and every season pass, ends: the Clash of Clans
                        ranked season, from the API (COC_API_TOKEN; basebot/coc.py), or a date
                        an admin sets for the current season with /season end
  /spots limit|notify|status
                        (WHITELIST_ADMINS, except status) caps how many members can have
                        tokens at once; when it's full the shop message swaps its buy buttons
                        for "Join Waitlist", and when a spot opens the waitlist is told all at
                        once (a ping of WAITLIST_ROLE_ID in the buy channel, or a DM each):
                        the first to buy gets it
  /waitlist join|leave  the same waitlist as the shop message's button
  /refund member        (WHITELIST_ADMINS) refunds the unused part of their latest purchase
                        through Stripe, after a preview, and takes those tokens away

The bot checks Stripe itself (when the buyer presses "I've paid", and every minute), so it
needs no webhook and no public address; a payment made while it's off is picked up when it
starts. Refunds made in Stripe's dashboard and chargebacks take the unused tokens (or the
pass) away too.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone

import discord
from discord import app_commands

from pathlib import Path

from . import looks, stats, voice
from .coc import CocError, ranked_season_end
from .shop import EXPIRY_SLACK, Pack, ShopStore, StripeAPI, now_ts, pack_from

log = logging.getLogger("basebot.shop")
POLL_SECONDS = 60  # everything: completed checkouts, expired ones, refunds, chargebacks
FAST_SECONDS = 8  # open checkouts, so a payment shows up within seconds
CLOSE_AFTER = 6 * 3600  # out of tokens, last build done: their channel is deleted this long after
SWEEP_EVERY = 10 * 60  # how often to look for channels whose owner has nothing left
LEFT_EVERY = 3600  # how often to check that customers (and the waitlist) are still in the server
SEASON_CHECK = (
    6 * 3600
)  # how often to ask the CoC API when the season ends (and when one does)
SEASON_RETRY = 15 * 60  # after the API failed
CHECKOUT_MINUTES = 31  # Stripe's shortest checkout life is 30 minutes
PROOF_EVERY = 3600  # seconds between re-counting the builds the shop message boasts about
PROOF_MIN = 10  # builds before the shop message shows the numbers (a handful looks thin)
SHOP_IMAGE = "shop.png"  # the shop message's picture, when it's a file
# The line that answers the first worry: the bot never logs in to the buyer's account.
SAFE = ("\N{SHIELD} **Your account is never touched.** Mimikyu builds on its own game accounts and "
        "sends you a link: tap it in Clash of Clans and the base is copied into your layouts.")

CUSTOMER = discord.PermissionOverwrite(
    view_channel=True,
    send_messages=True,
    attach_files=True,
    embed_links=True,
    read_message_history=True,
    use_application_commands=True,
)
STAFF = CUSTOMER
BOT = discord.PermissionOverwrite(
    view_channel=True,
    send_messages=True,
    attach_files=True,
    embed_links=True,
    read_message_history=True,
    manage_channels=True,
)
HIDDEN = discord.PermissionOverwrite(view_channel=False)
# What the bot itself needs to make customer channels: Discord only lets it hand out (in a new
# channel's permissions) what it has, and Manage Roles to set a channel's permissions at all.
NEEDED = (
    "view_channel",
    "manage_channels",
    "manage_roles",
    "send_messages",
    "embed_links",
    "attach_files",
    "read_message_history",
    "use_application_commands",
)
NICE = {
    "view_channel": "View Channels",
    "manage_channels": "Manage Channels",
    "manage_roles": "Manage Roles",
    "send_messages": "Send Messages",
    "embed_links": "Embed Links",
    "attach_files": "Attach Files",
    "read_message_history": "Read Message History",
    "use_application_commands": "Use Application Commands",
}
SETUP_PROBLEM = (
    "The shop can't open your channel right now (a setup problem on our side; the admins can see "
    "what in the bot's log). You haven't been charged. Please try again later."
)


def missing_permissions(where, me) -> list[str]:
    """The permissions in NEEDED the bot (``me``) lacks in ``where`` (a server or category)."""
    perms = me.guild_permissions if where is None else where.permissions_for(me)
    if getattr(perms, "administrator", False):
        return []
    return [NICE[n] for n in NEEDED if not getattr(perms, n, False)]


class ShopError(Exception):
    """Why a checkout can't be made: said to the buyer as it is."""


class ShopFull(ShopError):
    """Every spot is taken: the buyer is offered the waitlist."""


def stamp(when: datetime, style: str = "f") -> str:
    """A Discord timestamp: shown in each reader's own time zone."""
    return f"<t:{int(when.timestamp())}:{style}>"


def support_mention(shop: "Shop") -> str:
    """Who the shop's messages say to ping for help: the support role (SUPPORT_ROLE_ID) if
    set, else the support member (SUPPORT_USER_ID); "" if neither."""
    role = getattr(shop, "support_role_id", None)
    if role:
        return f"<@&{role}>"
    return f"<@{shop.support_id}>" if shop.support_id else ""


def free_scans(shop: "Shop") -> int:
    return getattr(shop.bot, "free_scans", 0)


def welcome_embed(shop: "Shop", member, pack: Pack | None, pick=None) -> discord.Embed:
    """The first message in a buyer's new channel: what they got, and three steps to a copied base.
    A member who's had bases built before is welcomed back, with their track record. ``pack``
    None: they didn't just buy (an admin gave them tokens, or their channel had gone)."""
    who = support_mention(shop)
    members = getattr(shop.bot, "members", None)
    record = members.record(member.id) if members is not None else None
    back = bool(record and record.bases)
    name = getattr(member, "display_name", None) or member.name
    if pack is not None:
        got = f"Thanks for your purchase, {name}! You got **{pack.gives}**."
    elif shop.bot.tokens.has_pass(member.id):
        got = f"This is your own channel, {name}! Your season pass runs until {stamp(shop.bot.tokens.passes[member.id])}."
    else:
        n = shop.bot.tokens.balance(member.id)
        got = f"This is your own channel, {name}! You have **{n} token{'s' if n != 1 else ''}**."
    e = discord.Embed(
        title=f"Welcome {'back ' if back else ''}to Mimikyu \N{GHOST}",
        colour=looks.GOOD,
        description=f"*{voice.welcome(back, pick)}*\n\n"
        + got
        + (f"\n\N{TROPHY} So far: {voice.track_record(record.bases, record.minutes, record.share)}" if back else "")
        + f"\n\n{SAFE}",
    )
    e.add_field(
        name="How it works (right here, in this channel)",
        inline=False,
        value=(
            "**1. `/scan`** a screenshot of a **Town Hall 19** base (zoomed all the way out) **or** paste a replay "
            "link. Other levels can't be built.\n"
            "**2. Check the blueprint.** Something wrong? **Rescan** is free.\n"
            "**3. Press Build it.** About 15 min later you're pinged with a link: tap it in Clash of Clans "
            "to copy the base."
        ),
    )
    tokens = ("1 token = 1 base built. Screenshot scans and rescans are free; a replay link scan takes the token "
              "(and covers its build). If a build fails, you get the token back." if free_scans(shop) else
              "1 token = 1 scan + its build. If it fails, you get the token back.")
    e.add_field(
        name="Tokens",
        inline=False,
        value=(
            tokens
            + (" A **season pass** gives unlimited scans and builds until the season ends." if shop.sells_pass
               else "")
            + "\nI'll remind you here when you're down to your last one. "
            "`/tokens balance` to check · **Top up** below for more · `/mybases` for every base built for you · "
            "`/help` for everything else"
        ),
    )
    if who:
        e.add_field(name="Need a hand?", value=f"Ping {who} here.", inline=False)
    e.set_footer(text="Only you and the admins can see this channel.")
    return e


class Shop:
    def __init__(
        self,
        bot,
        api: StripeAPI,
        store: ShopStore,
        packs: dict[str, Pack],
        buy_channel_id: int,
        category: str = "Mimikyu",
        support_id: int | None = None,
        coc_token: str | None = None,
        support_role_id: int | None = None,
        waitlist_role_id: int | None = None,
    ):
        self.bot, self.api, self.store = bot, api, store
        self.coc_token = coc_token  # sets the season end from the ranked season
        self.season_due = 0.0  # time.monotonic() when to ask the CoC API again
        self.packs = packs
        self.buy_channel_id, self.category, self.support_id = (
            buy_channel_id,
            category or "Mimikyu",
            support_id,
        )
        self.support_role_id = support_role_id  # pinged for help instead of support_id, when set
        self.waitlist_role_id = waitlist_role_id  # given to the waitlist, pinged when a spot opens
        self.lock = (
            asyncio.Lock()
        )  # one change to purchases at a time (button, poll, /refund)
        self.ready = False  # prices read from Stripe
        self.running = False
        self.waiting: dict[str, discord.Interaction] = (
            {}
        )  # checkout -> the buyer's private pay message
        self.unknown: set[str] = set()  # paid checkouts for an unknown price the admins were told about
        self.front_state = None  # what the shop message last showed
        self.image = ""  # SHOP_IMAGE: the shop message's picture (a link or a file); "" for none
        self.proof: stats.Stats | None = None  # every build so far, for the shop message's numbers
        self.proof_at = float("-inf")  # time.monotonic() of the last count
        self.library_size = 0  # bases in /bases, also on the shop message
        self.sweep_due = self.left_due = 0.0  # time.monotonic() of the next sweep and membership check
        self.channel_lock = asyncio.Lock()  # one channel made at a time, so nobody gets two

    # --- setup --------------------------------------------------------------------------
    async def load_packs(self) -> None:
        """Names and prices from Stripe (the .env only says what each price gives)."""
        loaded = {}
        for pid, pack in self.packs.items():
            p = await asyncio.to_thread(self.api.price, pid)
            if not p.get("active") or p.get("type") != "one_time":
                raise RuntimeError(f"Stripe price {pid} must be active and one-time")
            product = p.get("product") or {}
            loaded[pid] = Pack(
                pid,
                pack.tokens,
                pack.season,
                product.get("name") or pack.gives,
                int(p["unit_amount"]),
                p["currency"],
            )
        self.packs = loaded
        self.ready = True
        log.info(
            "shop: %s",
            ", ".join(f"{p.name} ({p.cost}: {p.gives})" for p in self.packs.values()),
        )

    def start(self) -> None:
        if not self.running:
            self.running = True
            asyncio.create_task(self.poll_forever())

    async def poll_forever(self) -> None:
        last_full = float("-inf")
        while True:
            try:
                await self.refresh_season()
            except Exception:  # noqa: BLE001
                log.exception("shop: checking the ranked season failed")
            try:
                if not self.ready:
                    await self.load_packs()
                    for full in (False, True):  # its buttons work again after a restart
                        self.bot.add_view(ShopFront(self, full=full))
                    self.bot.add_view(TopUpView(self, every=True))  # the customer channels' Top up buttons
                if time.monotonic() - last_full >= POLL_SECONDS:
                    last_full = time.monotonic()
                    await self.poll()
                elif self.store.pending:
                    await self.poll_pending()
            except (
                Exception
            ):  # noqa: BLE001 - Stripe or Discord hiccup: try again shortly
                log.exception("shop: checking Stripe failed")
            try:
                await self.update_front()
            except Exception:  # noqa: BLE001
                log.exception("shop: updating the shop message failed")
            try:
                await self.check_spots()
            except Exception:  # noqa: BLE001
                log.exception("shop: telling the waitlist failed")
            try:
                await self.close_due()
            except Exception:  # noqa: BLE001
                log.exception("shop: closing out-of-token channels failed")
            try:
                await self.sweep()
            except Exception:  # noqa: BLE001
                log.exception("shop: looking for channels to close failed")
            await asyncio.sleep(
                FAST_SECONDS if self.store.pending else POLL_SECONDS / 4
            )

    async def poll_pending(self) -> None:
        """Just the open checkouts: a payment comes through within seconds, no button needed."""
        async with self.lock:
            for sid in list(self.store.pending):
                await self._check_pending(sid)

    async def _check_pending(self, sid: str) -> None:
        """One open checkout: fulfilled if it's paid, forgotten once it can't be paid any more
        (expired, or Stripe doesn't know it). A problem with it never holds up the others."""
        try:
            s = await asyncio.to_thread(self.api.checkout, sid)
            if s.get("status") == "complete" and s.get("payment_status") == "paid":
                await self._fulfill(s)
            elif s.get("status") in ("expired", "missing"):
                if s["status"] == "missing":  # if it was paid after all, completed_checkouts finds it
                    log.warning("shop: Stripe doesn't know checkout %s (was STRIPE_KEY changed?); forgetting it", sid)
                await self._delete_channel(self.store.drop_pending(sid))
        except Exception:  # noqa: BLE001 - tried again on the next check
            log.exception("shop: checking checkout %s failed", sid)

    @property
    def sells_pass(self) -> bool:
        """A season pass is on sale (a "season" price in STRIPE_PRICES). Without one, everything
        about seasons is hidden, and the ranked season isn't checked."""
        return any(p.season for p in self.packs.values())

    async def update_front(self, force: bool = False) -> None:
        """Post the shop message in the buy channel, or edit it when what it shows changed."""
        if not self.ready:
            return
        await asyncio.to_thread(self.load_proof)
        running = self.sells_pass and self.store.season_running()
        st = self.proof
        state = (tuple(self.packs), running, self.store.season_end if running else None,
                 self.store.spot_limit, self.spots_free(), self.library_size,
                 (st.builds, round(st.on_target_share or 0, 3), round(st.typical_minutes() or 0)) if st else None)
        if state == self.front_state and not force:
            return
        ch = self.bot.get_channel(self.buy_channel_id)
        if ch is None:
            return
        embed, view = front_embed(self), ShopFront(self, full=self.full)
        msg = None
        if self.store.shop_message:
            try:
                msg = await ch.fetch_message(self.store.shop_message)
                extra = {}
                if self.has_image_file() and not any(a.filename == SHOP_IMAGE for a in msg.attachments):
                    extra["attachments"] = [self.image_file()]  # a message from before it had one
                await msg.edit(embed=embed, view=view, **extra)
            except discord.NotFound:  # deleted: post a new one
                msg = None
        if msg is None:
            picture = self.image_file()
            msg = await ch.send(embed=embed, view=view, **({"file": picture} if picture is not None else {}))
            self.store.shop_message = msg.id
            self.store.save()
            try:
                await msg.pin(reason="Mimikyu shop")
            except (
                discord.HTTPException
            ):  # can't pin there: fine, it's still the message
                pass
        self.front_state = state

    async def refresh_season(self, force: bool = False) -> bool:
        """Set the season end from the ranked season (every SEASON_CHECK, and as soon as the
        season ends). An admin's /season end date wins until it passes. True if it changed.
        """
        st = self.store
        if not self.sells_pass or not self.coc_token or (st.season_manual and st.season_running()):
            return False
        if not force and time.monotonic() < self.season_due and st.season_running():
            return False
        try:
            end = await asyncio.to_thread(ranked_season_end, self.coc_token)
        except CocError as e:
            self.season_due = time.monotonic() + SEASON_RETRY
            log.warning(
                "shop: can't get the ranked season's end (%s); keeping %s",
                e,
                (
                    st.season_end.isoformat()
                    if st.season_end
                    else "none (season passes not on sale)"
                ),
            )
            return False
        self.season_due = time.monotonic() + SEASON_CHECK
        if end == st.season_end and not st.season_manual:
            return False
        moved = change_season(self.bot, end, manual=False)
        log.info(
            "shop: ranked season ends %s%s",
            end.isoformat(),
            f" ({moved} passes moved)" if moved else "",
        )
        return True

    def guild(self):
        ch = self.bot.get_channel(self.buy_channel_id)
        return getattr(ch, "guild", None)

    # --- spots and the waitlist -----------------------------------------------------------
    def holders(self) -> set[int]:
        """Members holding a spot: tokens left, or a season pass running, and still in the server."""
        t = self.bot.tokens
        have = {u for u, n in t.balances.items() if n > 0} | {u for u in t.passes if t.has_pass(u)}
        return have - set(self.store.left)

    def reserving(self) -> set[int]:
        """Members without a spot whose open checkout holds one for them."""
        return {int(p["user"]) for p in self.store.open_checkouts()} - self.holders()

    def spots_taken(self) -> int:
        return len(self.holders()) + len(self.reserving())

    def spots_free(self) -> int | None:
        """None: no limit."""
        limit = self.store.spot_limit
        return None if limit is None else max(0, limit - self.spots_taken())

    @property
    def full(self) -> bool:
        return self.spots_free() == 0

    def has_spot(self, user_id: int) -> bool:
        return user_id in self.holders() or user_id in self.reserving()

    def full_for(self, user_id: int) -> bool:
        """They can't buy: every spot is taken and none is theirs (they can still top up)."""
        return self.full and not self.has_spot(user_id)

    def notify_text(self) -> str:
        """How the waitlist hears a spot opened."""
        if self.store.notify == "dm":
            return "everyone on the waitlist gets a DM from me (keep DMs from server members on)"
        who = f"<@&{self.waitlist_role_id}>" if self.waitlist_role_id else "the waitlist"
        return f"{who} gets pinged in <#{self.buy_channel_id}>"

    def spots_line(self) -> str:
        """How many spots are left, for messages people see before they buy; "" with no limit."""
        free, limit = self.spots_free(), self.store.spot_limit
        if free is None:
            return ""
        if free == 0:
            return f"\N{NO ENTRY SIGN} All {limit} spots are taken: `/waitlist join` to hear when one opens."
        return f"\N{HOURGLASS WITH FLOWING SAND} Only **{free}** of {limit} spots left."

    def load_proof(self, force: bool = False) -> None:
        """Count the builds so far (hourly): the shop message's numbers."""
        if not force and time.monotonic() - self.proof_at < PROOF_EVERY:
            return
        from .bot import stats_roots

        self.proof_at = time.monotonic()
        try:
            self.proof = stats.collect(stats_roots(self.bot))
        except Exception:  # noqa: BLE001 - only the numbers on the shop message
            log.exception("shop: counting builds failed")
        library = getattr(self.bot, "library", None)
        try:
            self.library_size = len(library) if library is not None else 0
        except Exception:  # noqa: BLE001
            self.library_size = 0

    def has_image_file(self) -> bool:
        """SHOP_IMAGE is a file that exists (not a link)."""
        return bool(self.image) and not self.image.startswith(("http://", "https://")) and Path(self.image).is_file()

    def image_file(self) -> discord.File | None:
        """The shop message's picture as an upload, when SHOP_IMAGE is a file that exists."""
        return discord.File(Path(self.image), filename=SHOP_IMAGE) if self.has_image_file() else None

    async def _member(self, user_id: int):
        guild = self.guild()
        if guild is None:
            return None
        try:
            return guild.get_member(user_id) or await guild.fetch_member(user_id)
        except discord.HTTPException:
            return None

    async def _set_role(self, user_id: int, give: bool) -> bool:
        """Give (or take) the waitlist role; True if it was changed."""
        guild = self.guild()
        role = guild.get_role(self.waitlist_role_id) if guild and self.waitlist_role_id else None
        member = await self._member(user_id) if role else None
        if member is None or (role in getattr(member, "roles", [])) == give:
            return False
        try:
            if give:
                await member.add_roles(role, reason="Mimikyu waitlist")
            else:
                await member.remove_roles(role, reason="Mimikyu waitlist")
            return True
        except discord.HTTPException as e:
            log.warning("shop: couldn't %s the waitlist role %s %s (%s): the bot's role must be above it "
                        "and have Manage Roles", "give" if give else "take", "to" if give else "from", user_id, e)
            return False

    async def join_waitlist(self, user) -> tuple[bool, str]:
        """(on the waitlist now, what to tell them)."""
        st = self.store
        if st.spot_limit is None:
            return False, f"There's no waitlist: tokens are on sale. Pick a pack in <#{self.buy_channel_id}>."
        if self.has_spot(user.id):
            if user.id in self.holders():
                try:
                    await self.ensure_channel(user.id)  # the one this sends them to
                except Exception:  # noqa: BLE001 - they have their spot either way
                    log.exception("shop: couldn't open %s's channel", user.id)
            return False, "You already have a spot. Top up any time with the **Top up** buttons in your channel."
        if not self.full:
            return False, (f"A spot is free right now! Grab it before someone else does: pick a pack in "
                           f"<#{self.buy_channel_id}>.")
        how = f"When a spot opens, {self.notify_text()}, and the first to buy gets it."
        if user.id in st.waitlist:
            return True, f"You're already on the waitlist. {how}"
        given = await self._set_role(user.id, True)
        st.join_waitlist(user.id, given)
        log.info("shop: %s joined the waitlist (%d on it)", user.id, len(st.waitlist))
        return True, f"\N{WHITE HEAVY CHECK MARK} You're on the waitlist. {how}"

    async def leave_waitlist(self, user_id: int) -> bool:
        """Off the waitlist (and the role off them, if the bot gave it). False if they weren't on it."""
        w = self.store.leave_waitlist(user_id)
        if w is None:
            return False
        if w.get("role"):
            await self._set_role(user_id, False)
        return True

    async def check_spots(self) -> None:
        """Tell the waitlist when spots open (once per opening; again if more open). With no
        limit any more, tell them the shop's open and empty the waitlist."""
        st = self.store
        free = self.spots_free()
        if free is None:
            st.announced_free = 0
            if st.waitlist:
                await self.announce(None)
                for uid in list(st.waitlist):
                    await self.leave_waitlist(uid)
            return
        if free < st.announced_free:
            st.announced_free = free
            st.save()
        elif free > st.announced_free and st.waitlist:
            st.announced_free = free
            st.save()
            await self.announce(free)

    def _shop_link(self) -> str:
        guild = self.guild()
        gid = getattr(guild, "id", "@me")
        tail = f"/{self.store.shop_message}" if self.store.shop_message else ""
        return f"https://discord.com/channels/{gid}/{self.buy_channel_id}{tail}"

    async def announce(self, free: int | None) -> None:
        """A spot (or ``free`` of them; None: the limit's gone) is open: ping the role in the buy
        channel, or DM everyone on the waitlist, as /spots notify says."""
        if free is None:
            what = "The shop is open again: anyone can buy tokens."
        else:
            what = (f"**{'A spot' if free == 1 else f'{free} spots'} just opened!** "
                    "The first to buy gets it, so be quick.")
        view = discord.ui.View()
        view.add_item(discord.ui.Button(label="Go to the shop", emoji="\N{SHOPPING TROLLEY}", url=self._shop_link()))
        st = self.store
        log.info("shop: telling the waitlist (%d, by %s): %s free", len(st.waitlist), st.notify, free)
        if st.notify == "dm":
            for uid in list(st.waitlist):
                try:
                    user = self.bot.get_user(uid) or await self.bot.fetch_user(uid)
                    await user.send(f"\N{BELL} {what}", view=view)
                except discord.HTTPException as e:
                    log.warning("shop: couldn't DM %s about a free spot (%s)", uid, e)
            return
        ch = self.bot.get_channel(self.buy_channel_id)
        if ch is None:
            return
        ping = f"<@&{self.waitlist_role_id}> " if self.waitlist_role_id else ""
        try:
            await ch.send(f"{ping}\N{BELL} {what}", view=view,
                          allowed_mentions=discord.AllowedMentions(roles=True, users=False, everyone=False))
        except discord.HTTPException as e:
            log.warning("shop: couldn't ping the waitlist in %s (%s)", self.buy_channel_id, e)

    # --- checking Stripe ------------------------------------------------------------------
    async def poll(self) -> None:
        """Paid checkouts, expired ones (their unused channels go), refunds and chargebacks."""
        async with self.lock:
            now = now_ts()
            for sid, p in list(self.store.pending.items()):
                if now > int(p["expires"]) + EXPIRY_SLACK:
                    await self._check_pending(sid)
            for s in await asyncio.to_thread(
                self.api.completed_checkouts, now - 3 * 24 * 3600
            ):
                if (
                    s["id"] not in self.store.purchases
                    and s.get("payment_status") == "paid"
                ):
                    try:
                        await self._fulfill(s)
                    except Exception:  # noqa: BLE001 - tried again on the next poll
                        log.exception("shop: fulfilling checkout %s failed", s["id"])
            failed = None  # when the first event that failed happened: asked for again next time
            for e in await asyncio.to_thread(self.api.events, self.store.events_since):
                if self.store.seen(e["id"]):
                    continue
                created = int(e["created"])
                try:
                    await self._on_event(e)
                except Exception:  # noqa: BLE001 - the other refunds and chargebacks still count
                    log.exception("shop: handling Stripe event %s failed", e["id"])
                    failed = created if failed is None else min(failed, created)
                    continue
                self.store.mark_seen(e["id"], created if failed is None else min(failed, created))

    async def check(self, session_id: str) -> str:
        """For "I've paid": "done", "unpaid", "expired", or "unknown" (paid, but the bot can't
        tell what for: the admins have been told)."""
        async with self.lock:
            if session_id in self.store.purchases:
                return "done"
            s = await asyncio.to_thread(self.api.checkout, session_id)
            if s.get("status") == "complete" and s.get("payment_status") == "paid":
                await self._fulfill(s)
                return "done" if session_id in self.store.purchases else "unknown"
            return "expired" if s.get("status") in ("expired", "missing") else "unpaid"

    async def _unknown_price(self, s: dict, uid: int, price: str) -> None:
        """Paid, but for a price that isn't in STRIPE_PRICES any more, on a checkout that doesn't
        say what it sold: the admins sort it out (or put the price back: it's then given by itself)."""
        self.store.drop_pending(s["id"])  # it holds no spot and isn't checked every few seconds
        if s["id"] in self.unknown:  # the poll keeps finding it for three days: said once
            return
        self.unknown.add(s["id"])
        log.error("shop: checkout %s bought price %s, which isn't in STRIPE_PRICES; nothing given", s["id"], price)
        from .bot import tell_admins  # here, as bot.py imports this module

        await tell_admins(self.bot, f"\N{WARNING SIGN} <@{uid}> paid for a pack that isn't in STRIPE_PRICES any more "
                                    f"(`{price}`, checkout `{s['id']}`), so they got nothing. Give them their tokens "
                                    "with `/tokens give`, or refund it in Stripe.")

    async def _fulfill(self, s: dict) -> None:
        """Give what a paid checkout bought (once), and open the buyer's channel."""
        meta = s.get("metadata") or {}
        try:
            uid = int(meta["discord_user"])
        except (KeyError, ValueError):
            log.error("shop: checkout %s has no Discord user", s.get("id"))
            return
        # a price taken off sale since: the checkout says what it sold
        pack = self.packs.get(meta.get("price", "")) or pack_from(meta)
        if pack is None:
            await self._unknown_price(s, uid, meta.get("price", ""))
            return
        until = None
        if pack.season:
            until = (
                datetime.fromisoformat(meta["season_end"])
                if meta.get("season_end")
                else self.store.season_end
            )
            until = until or datetime.now(timezone.utc) + timedelta(days=30)
        pi = s.get("payment_intent")
        pi = pi.get("id") if isinstance(pi, dict) else pi
        if not self.store.record(
            s["id"],
            uid,
            pack,
            int(s.get("amount_total") or pack.amount),
            s.get("currency") or pack.currency,
            pi,
            until,
        ):
            return
        if pack.season:
            self.bot.tokens.give_pass(uid, until)
        else:
            self.bot.tokens.give(uid, pack.tokens)
        log.info("shop: %s bought %s (%s)", uid, pack.name, pack.gives)
        try:
            await self.reward_referral(uid, s["id"])
        except Exception:  # noqa: BLE001 - what they bought is theirs either way
            log.exception("shop: the referral reward for %s's purchase failed", uid)
        try:
            await self.leave_waitlist(uid)
        except Exception:  # noqa: BLE001 - only the role; what they bought is theirs
            log.exception("shop: taking %s off the waitlist failed", uid)
        ch = None
        try:
            async with self.channel_lock:
                ch = await self._open_channel(uid, meta.get("channel"), pack)
        except (
            Exception
        ):  # noqa: BLE001 - what they bought is theirs already; the channel can be fixed by hand
            log.exception("shop: couldn't open %s's channel", uid)
        await self._tell_buyer(s["id"], pack, ch)

    async def reward_referral(self, uid: int, session: str = "") -> int | None:
        """``uid`` just bought (``session``): on their first purchase, whoever they named with
        /refer gets REFERRAL_TOKENS tokens (once) and a ping in their channel (or a DM). Noted on
        the purchase, so a refund of it takes them back. Returns who got them."""
        n = getattr(self.bot, "referral_tokens", 0)
        members = getattr(self.bot, "members", None)
        if n <= 0 or members is None or len(self.store.bought(uid)) != 1:
            return None
        by = members.pay_referral(uid)
        if by is None:
            return None
        self.bot.tokens.give(by, n)
        if session in self.store.purchases:
            self.store.purchases[session]["referral"] = [by, n]
            self.store.save()
        log.info("shop: %s referred %s: +%d token(s)", by, uid, n)
        text = (f"\N{WRAPPED PRESENT} <@{uid}> bought their first tokens and said you sent them: here's "
                f"**{n}** free token{'s' if n != 1 else ''}. Thank you! You have **{self.bot.tokens.balance(by)}** now.")
        try:  # their channel closed when they ran out: open it again
            await self.ensure_channel(by, welcome=False)
        except Exception:  # noqa: BLE001 - the tokens are theirs; the channel can be fixed by hand
            log.exception("shop: couldn't reopen %s's channel for their referral tokens", by)
        if self.channel_of(by) is not None:
            await self._tell(by, text)
        else:
            try:
                user = self.bot.get_user(by) or await self.bot.fetch_user(by)
                await user.send(text)
            except discord.HTTPException as e:
                log.info("shop: couldn't tell %s about their referral tokens (%s)", by, e)
        return by

    def channel_of(self, uid: int):
        """Their channel, if they have one and it still exists."""
        guild, cid = self.guild(), self.store.channels.get(uid)
        return guild.get_channel(cid) if guild and cid else None

    async def ensure_channel(self, uid: int, welcome: bool = True):
        """Their private channel, made (with a welcome message, unless not ``welcome``) if they
        have none: they never bought, or theirs has gone. None if they aren't in the shop's server."""
        guild = self.guild()
        if guild is None:
            return None
        async with self.channel_lock:
            ch = self.channel_of(uid)
            if ch is None:
                try:
                    member = await guild.fetch_member(uid)
                except discord.NotFound:
                    return None
                ch = await self.make_channel(guild, member)
                await ch.set_permissions(member, overwrite=CUSTOMER, reason="Mimikyu customer")
                self.store.channels[uid] = ch.id
                if welcome:
                    await ch.send(member.mention, embed=welcome_embed(self, member, None), view=TopUpView(self))
        self.store.closing.pop(uid, None)
        self.store.save()
        return ch

    async def _tell_buyer(self, session: str, pack: Pack, ch) -> None:
        """Turn the buyer's private pay message into "you're in", with a button to their channel
        (Discord lets the bot edit it for 15 minutes; after that the channel ping does the job).
        """
        interaction = self.waiting.pop(session, None)
        if interaction is None:
            return
        where = (
            f"Your channel is {ch.mention}: send it a base screenshot with `/scan`."
            if ch is not None
            else "Your channel is on its way: an admin will sort it out shortly."
        )
        e = discord.Embed(
            title="\N{PARTY POPPER} Payment received, you're in!",
            colour=looks.GOOD,
            description=f"**{pack.name}**: {pack.gives}.\n\n{where}",
        )
        view = discord.ui.View()
        if ch is not None:
            view.add_item(
                discord.ui.Button(
                    label="Go to my channel",
                    emoji="\N{BLACK RIGHTWARDS ARROW}",
                    url=f"https://discord.com/channels/{ch.guild.id}/{ch.id}",
                )
            )
        try:
            await interaction.edit_original_response(embed=e, view=view)
        except discord.HTTPException:
            pass

    async def _open_channel(self, uid: int, channel_id, pack: Pack) -> None:
        guild = self.guild()
        if guild is None:
            raise RuntimeError("can't see the BUY_CHANNEL_ID channel's server")
        member = guild.get_member(uid) or await guild.fetch_member(uid)
        ch = guild.get_channel(int(channel_id)) if channel_id else None
        if ch is None and uid in self.store.channels:
            ch = guild.get_channel(self.store.channels[uid])
        if ch is None:
            ch = await self.make_channel(guild, member)
        await ch.set_permissions(member, overwrite=CUSTOMER, reason="Mimikyu purchase")
        first = self.store.channels.get(uid) != ch.id
        self.store.channels[uid] = ch.id
        self.store.closing.pop(uid, None)  # bought again: the channel stays
        self.store.save()
        if first:
            await ch.send(member.mention, embed=welcome_embed(self, member, pack), view=TopUpView(self))
        else:
            what = (
                f"Your season pass runs until {stamp(self.bot.tokens.passes[uid])}."
                if pack.season
                else f"You now have **{self.bot.tokens.balance(uid)}** tokens."
            )
            members = getattr(self.bot, "members", None)
            record = members.record(uid) if members is not None else None
            if record and record.bases:
                what += f"\n\N{TROPHY} So far: {voice.track_record(record.bases, record.minutes, record.share)}"
            await ch.send(
                f"{member.mention} \N{ADMISSION TICKETS} Thanks! **{pack.name}** added. {what}",
                view=TopUpView(self),
            )
        return ch

    def check_setup(self, guild):
        """Raise ShopError if the bot couldn't make a customer channel in ``guild`` (checked
        before taking a payment); returns the shop category, if it exists yet."""
        if lacking := missing_permissions(None, guild.me):
            log.error(
                "shop: can't make customer channels: give the bot's role %s (Server Settings > Roles)",
                ", ".join(lacking),
            )
            raise ShopError(SETUP_PROBLEM)
        cat = discord.utils.get(guild.categories, name=self.category)
        if cat is not None and (lacking := missing_permissions(cat, guild.me)):
            log.error(
                "shop: the %r category blocks the bot (missing %s there): edit the category's permissions "
                "to allow the bot's role those, or delete the category and the bot will make its own",
                self.category,
                ", ".join(lacking),
            )
            raise ShopError(SETUP_PROBLEM)
        return cat

    async def make_channel(self, guild, member):
        """A new customer channel for a buyer who has paid, hidden from everyone but the bot
        and admins (``_open_channel`` lets the buyer in)."""
        cat = self.check_setup(guild)
        if cat is None:
            cat = await guild.create_category(
                self.category,
                overwrites={guild.default_role: HIDDEN, guild.me: BOT},
                reason="Mimikyu customer channels",
            )
        overwrites = {guild.default_role: HIDDEN, guild.me: BOT}
        for aid in sorted(self.bot.admin_ids):
            try:
                overwrites[guild.get_member(aid) or await guild.fetch_member(aid)] = (
                    STAFF
                )
            except discord.HTTPException:  # not in this server
                pass
        name = f"{member.name}-scan"[:100]
        try:
            return await guild.create_text_channel(
                name,
                category=cat,
                overwrites=overwrites,
                topic=f"Mimikyu scans and builds for {member.name}",
                reason="Mimikyu purchase",
            )
        except discord.Forbidden as e:
            log.error(
                "shop: Discord refused to make %s's channel (%s). Give the bot's role Manage Channels, Manage "
                "Roles and the permissions it hands out (%s), or Administrator; and check the %r category "
                "doesn't deny it any",
                member.name,
                e.text or e,
                ", ".join(NICE.values()),
                self.category,
            )
            raise ShopError(SETUP_PROBLEM) from e

    async def _delete_channel(self, channel_id: int | None, reason: str = "Mimikyu checkout expired unpaid") -> None:
        guild = self.guild()
        ch = guild.get_channel(channel_id) if guild and channel_id else None
        if ch is not None:
            try:
                await ch.delete(reason=reason)
            except discord.HTTPException:
                log.warning("shop: couldn't delete channel %s (%s)", channel_id, reason)

    async def _on_event(self, e: dict) -> None:
        """A refund made in Stripe's dashboard, or a chargeback: take away what wasn't used."""
        obj = (e.get("data") or {}).get("object") or {}
        pi = obj.get("payment_intent")
        found = self.store.by_payment(pi) if pi else None
        if found is None or found[1]["status"] == "disputed":  # not ours, or everything's gone already
            return
        sid, p = found
        settled = p["status"] != "paid"  # /refund (or a full refund) took what was left already
        kind = "refunded" if e["type"] == "charge.refunded" else "disputed"
        money, part = 0, None
        if kind == "refunded":
            total = int(obj.get("amount_refunded") or 0)  # every refund of it so far, this one included
            money = total - p["refunded"]
            if money <= 0:  # /refund made it, or it's an older event than the last one
                return
            paid = int(obj.get("amount") or p["amount"])
            if total < paid:
                part = self.store.owed_tokens(sid, total, paid)
        if settled:
            self.store.settle(sid, kind, money, 0)
            await self._undo_referral(sid)
            return
        took = self.take_back(sid, kind, money, part)
        log.warning(
            "shop: purchase %s by %s %s in Stripe; took back %s",
            sid,
            p["user"],
            kind if part is None else "partly refunded",
            took,
        )
        await self._tell(
            p["user"], f"Your purchase **{self._pack_name(p)}** was {kind if part is None else 'partly refunded'}: {took}."
        )
        await self._undo_referral(sid)

    def take_back(self, session: str, kind: str, money: int, part: int | None = None) -> str:
        """Remove what's left of a purchase (its unused tokens, or the pass) and settle it. For a
        refund of only part of it, at most ``part`` tokens go and the rest stays theirs (a later
        refund or chargeback takes more); a season pass keeps running."""
        p = self.store.purchases[session]
        uid = p["user"]
        _, tokens = self.store.refund_quote(session, self.bot.tokens.balance(uid))
        if part is not None:
            kind, tokens = "paid", min(tokens, part)
        if p["season"]:
            if part is None:
                self.bot.tokens.end_pass(uid, why=kind)
            took = "the season pass has ended" if part is None else "your season pass keeps running"
        else:
            if tokens:
                self.bot.tokens.give(uid, -tokens)
            took = f"{tokens} unused token{'s' if tokens != 1 else ''} removed"
        self.store.settle(session, kind, money, tokens)
        return took

    async def _undo_referral(self, session: str) -> None:
        """The purchase that earned a referral reward was fully refunded or charged back: the
        referrer's free tokens go again (as many as they still have)."""
        p = self.store.purchases[session]
        if not p.get("referral") or (p["status"] != "disputed" and p["refunded"] < p["amount"]):
            return
        by, n = p.pop("referral")
        self.store.save()
        took = min(int(n), self.bot.tokens.balance(by))
        self.bot.members.undo_referral(by)
        if took:
            self.bot.tokens.give(by, -took)
        log.info("shop: %s's purchase was undone; took %d referral token(s) back from %s", p["user"], took, by)
        if took:
            await self._tell(by, f"<@{p['user']}>'s first purchase was refunded, so the {took} free "
                                 f"token{'s' if took != 1 else ''} you got for sending them {'were' if took != 1 else 'was'} "
                                 f"taken back. You have **{self.bot.tokens.balance(by)}** now.")

    def _pack_name(self, p: dict) -> str:
        pack = self.packs.get(p["price"])
        return (
            pack.name
            if pack and pack.name
            else (f"{p['tokens']} tokens" if not p["season"] else "season pass")
        )

    async def remind_low(self, uid: int) -> bool:
        """They're down to their last token: say so in their channel, with Top up buttons, so they
        can buy more before they run out (and, with a spot limit, before their spot goes). True
        if the reminder went out."""
        t = self.bot.tokens
        guild = self.guild()
        ch = guild.get_channel(self.store.channels.get(uid, 0)) if guild else None
        if ch is None or t.balance(uid) != 1 or t.has_pass(uid):
            return False
        e = discord.Embed(
            title="\N{WARNING SIGN} 1 token left",
            colour=looks.CHECK,
            description="You've got **one** scan + build left. Top up now so you don't run out mid-way."
            + ("\n\nOnly so many members can have tokens at once: once yours run out, your spot goes to "
               "the waitlist, so top up to keep it." if self.store.spot_limit is not None else ""),
        )
        try:
            await ch.send(f"<@{uid}>", embed=e, view=TopUpView(self))
        except discord.HTTPException as err:
            log.warning("shop: couldn't remind %s about their last token (%s)", uid, err)
            return False
        return True

    def out_text(self, closes: int | None = None, uid: int | None = None) -> str:
        """The DM a member gets once their last token is used (``closes``: when their channel goes)."""
        if self.store.spot_limit is None:
            again = f"You can buy more any time in <#{self.buy_channel_id}>."
        else:
            again = (f"Your spot has gone to the next person, but you can buy again in <#{self.buy_channel_id}> "
                     "as soon as a spot is free. `/waitlist` there tells you when one opens.")
        channel = (f"Your channel stays open until <t:{closes}:f> (<t:{closes}:R>); buying again before then "
                   "keeps it. Your links don't go with it: `/mybases` keeps every base built for you.\n\n"
                   if closes else "")
        members = getattr(self.bot, "members", None)
        record = members.record(uid) if members is not None and uid is not None else None
        so_far = (f"\N{TROPHY} {voice.track_record(record.bases, record.minutes, record.share)}\n\n"
                  if record and record.bases else "")
        return (f"\N{SPARKLING HEART} **Thanks for using Mimikyu!** {voice.goodbye()} You've used your last "
                f"token.\n\n{so_far}"
                f"{again}\n\n{channel}"
                "`/bases` and `/mybases` are still yours to use, no tokens needed.")

    def out_of_tokens(self, uid: int) -> bool:
        """Was a customer, and has nothing left: no tokens and no season pass."""
        return self.bot.tokens.known(uid) and self.nothing_left(uid)

    def nothing_left(self, uid: int) -> bool:
        """No tokens and no season pass (they may also have been taken away: /tokens remove)."""
        t = self.bot.tokens
        return t.balance(uid) == 0 and not t.has_pass(uid)

    def busy_channel(self, uid: int) -> bool:
        """Not to be deleted yet: a build of theirs, or anyone's in their channel, is running,
        starting or queued, or they're at the checkout for more tokens."""
        from .bot import building

        return (building(self.bot, uid, self.store.channels.get(uid))
                or any(int(p["user"]) == uid for p in self.store.open_checkouts()))

    async def _unlimited(self, uid: int) -> bool:
        """Uses the bot without tokens (.env or the whitelist), so having none left means nothing."""
        from .bot import unlimited

        member = await self._member(uid)
        return member is not None and unlimited(self.bot, member)

    async def sweep(self) -> None:
        """Now and then: customers who left the server (and came back), and channels whose owner
        has nothing left without a build having ended (/tokens remove, a refund, a season pass
        that ran out): those get the same countdown."""
        clock = time.monotonic()
        if clock >= self.left_due:
            self.left_due = clock + LEFT_EVERY
            await self.check_members()
        if clock >= self.sweep_due:
            self.sweep_due = clock + SWEEP_EVERY
            for uid in list(self.store.channels):
                if (uid in self.store.closing or uid in self.store.left or not self.nothing_left(uid)
                        or self.busy_channel(uid) or await self._unlimited(uid)):
                    continue
                why = "removed" if not self.bot.tokens.known(uid) else "pass" if uid in self.bot.tokens.passes else ""
                await self.wind_down(uid, why=why or "empty")

    async def check_members(self) -> None:
        """Ask Discord whether customers and the waitlist are still in the server: it only tells
        the bot by itself with MEMBERS_INTENT on (``member_left`` / ``member_back``)."""
        guild = self.guild()
        if guild is None:
            return
        st = self.store
        for uid in sorted(set(st.channels) | set(st.waitlist) | set(st.left)):
            try:
                await guild.fetch_member(uid)
            except discord.NotFound:
                await self.member_left(uid)
            except discord.HTTPException as e:
                log.info("shop: couldn't check whether %s is still in the server (%s)", uid, e)
            else:
                await self.member_back(uid)

    async def member_left(self, uid: int, now: int | None = None) -> bool:
        """They left the shop's server: their spot is free at once, and their channel goes after
        the usual countdown (never while a build in it runs). Their tokens stay theirs, for if
        they come back. False if they weren't a customer (or it's known already)."""
        st = self.store
        await self.leave_waitlist(uid)
        now = now_ts() if now is None else now
        if uid in st.left:
            if uid in st.channels and uid not in st.closing:  # e.g. a payment came through after they left
                st.closing[uid] = now + CLOSE_AFTER
                st.save()
            return False
        if not (uid in st.channels or uid in self.holders() or uid in self.reserving()):
            return False
        st.left[uid] = now
        if uid in st.channels:
            st.closing.setdefault(uid, now + CLOSE_AFTER)
        st.save()
        log.info("shop: %s left the server; their spot is free, and their channel (if any) closes", uid)
        return True

    async def member_back(self, uid: int) -> bool:
        """They're in the server again: with tokens or a pass left, they get their channel back."""
        if self.store.left.pop(uid, None) is None:
            return False
        self.store.save()
        log.info("shop: %s is back in the server", uid)
        if not self.nothing_left(uid):
            await self.ensure_channel(uid)
        return True

    async def thank_out(self, uid: int, closes: int | None = None) -> bool:
        """DM them a thank you, how to buy again, and that /bases still works. True if it went out."""
        view = discord.ui.View()
        view.add_item(discord.ui.Button(label="Go to the shop", emoji="\N{SHOPPING TROLLEY}", url=self._shop_link()))
        try:
            user = self.bot.get_user(uid) or await self.bot.fetch_user(uid)
            await user.send(self.out_text(closes, uid), view=view)
        except discord.HTTPException as err:
            log.warning("shop: couldn't DM %s about running out of tokens (%s)", uid, err)
            return False
        return True

    async def wind_down(self, uid: int, now: int | None = None, why: str = "") -> bool:
        """After one of their builds: if that was the last of their tokens (and they've no paid
        scan still to build), ping them in their channel that it's deleted in ``CLOSE_AFTER``,
        and DM a thank you (once). A later build (a /resume) restarts the countdown. True if
        the countdown started (or restarted). ``why``: from the ``sweep`` instead of a build:
        "pass" (their season pass ended), "removed" (/tokens remove) or "empty"; no DM then."""
        from .bot import has_build_left  # here, as bot.py imports this module

        if not (self.nothing_left(uid) if why else self.out_of_tokens(uid)) or has_build_left(self.bot, uid):
            return False
        guild = self.guild()
        cid = self.store.channels.get(uid)
        ch = guild.get_channel(cid) if guild and cid else None
        when = (now_ts() if now is None else now) + CLOSE_AFTER
        again = uid in self.store.closing
        if ch is not None:
            self.store.closing[uid] = when
            self.store.save()
        if not again and not why:
            await self.thank_out(uid, when if ch is not None else None)
            log.info("shop: %s used their last token; thanked them, channel %s closes at %s", uid, cid, when)
        if ch is None:
            return False
        over = {"": "That was your last token, thanks for using Mimikyu!",
                "pass": "Your season pass has ended, thanks for using Mimikyu!",
                "removed": "You don't have access to building any more.",
                "empty": "You have no tokens left, thanks for using Mimikyu!"}[why]
        # Out of tokens, they hold no spot any more: with a limit, topping up only works if one's free.
        keep = ("Top up below to keep it." if self.store.spot_limit is None else
                "To keep it, top up below while a spot is free. If they're all taken by then, `/waitlist join` "
                "tells you when one opens.")
        e = discord.Embed(
            title="\N{HOURGLASS WITH FLOWING SAND} This channel closes soon",
            colour=looks.CHECK,
            description=(f"{over} This channel is deleted "
                         f"<t:{when}:R> (<t:{when}:f>), so save your build's pictures and link above before then.\n\n"
                         f"{keep} `/bases` still works without tokens."),
        )
        try:
            await ch.send(f"<@{uid}>", embed=e, view=TopUpView(self))
        except discord.HTTPException as err:
            log.warning("shop: couldn't warn %s their channel closes (%s)", uid, err)
        return True

    async def close_due(self, now: int | None = None) -> list[int]:
        """Delete the channels whose countdown is over (members who bought again keep theirs, and
        nobody loses one while a build in it runs or they're paying for more). Returns who lost
        their channel."""
        from .bot import has_build_left

        now = now_ts() if now is None else now
        closed = []
        for uid, when in list(self.store.closing.items()):
            gone = uid in self.store.left
            if not gone and not self.nothing_left(uid):  # bought again: no countdown
                del self.store.closing[uid]
                self.store.save()
            elif when <= now and not self.busy_channel(uid) and (gone or not has_build_left(self.bot, uid)):
                why = "left the server" if gone else "out of tokens"
                cid = self.store.channels.pop(uid, None)
                del self.store.closing[uid]
                self.store.save()
                await self._delete_channel(cid, f"Mimikyu: {why}")
                log.info("shop: %s's channel %s deleted: %s", uid, cid, why)
                closed.append(uid)
        return closed

    async def _tell(self, uid: int, text: str) -> None:
        guild = self.guild()
        ch = guild.get_channel(self.store.channels.get(uid, 0)) if guild else None
        if ch is not None:
            try:
                await ch.send(f"<@{uid}> {text}")
            except discord.HTTPException:
                pass

    # --- buying ---------------------------------------------------------------------------
    async def checkout(self, interaction: discord.Interaction, pack: Pack) -> dict:
        """A Stripe checkout for ``pack``. A buyer with no channel yet gets one only once the
        payment is confirmed (``_fulfill``), never for a checkout they might not pay. Raises
        ShopError with what to tell them."""
        user, guild = interaction.user, interaction.guild
        if pack.season:
            if not self.store.season_running():
                raise ShopError(
                    "No season is running right now, so season passes aren't on sale. Try again soon."
                )
            if (
                self.bot.tokens.has_pass(user.id)
                and self.bot.tokens.passes[user.id] >= self.store.season_end
            ):
                raise ShopError(
                    f"You already have a season pass until {stamp(self.bot.tokens.passes[user.id])}."
                )
        async with self.lock:
            if self.full_for(user.id):
                raise ShopFull(full_text(self))
            cid = self.store.channels.get(user.id)  # a channel they've already paid for
            ch = guild.get_channel(cid) if cid else None
            if ch is None:
                self.check_setup(guild)  # so a setup problem stops them before they pay
            meta = {
                "app": StripeAPI.APP,
                "discord_user": str(user.id),
                "discord_name": user.name[:100],
                "price": pack.price,
                **pack.sold,
            }
            if ch is not None:
                meta["channel"] = str(ch.id)
            # no channel yet: Stripe sends them back to the buy channel, where their pay
            # message has turned into a link to the channel made on payment
            back = ch.id if ch is not None else self.buy_channel_id
            if pack.season:
                meta["season_end"] = self.store.season_end.isoformat()
            s = await asyncio.to_thread(
                self.api.create_checkout,
                mode="payment",
                line_items=[{"price": pack.price, "quantity": 1}],
                allow_promotion_codes=True,  # codes are made in the Stripe Dashboard (Coupons)
                client_reference_id=str(user.id),
                metadata=meta,
                payment_intent_data={"metadata": meta},
                success_url=f"https://discord.com/channels/{guild.id}/{back}",
                cancel_url=f"https://discord.com/channels/{guild.id}/{self.buy_channel_id}",
                expires_at=now_ts() + CHECKOUT_MINUTES * 60,
            )
            self.store.add_pending(
                s["id"], user.id, pack.price, ch.id if ch else None, int(s.get("expires_at") or 0)
            )
            return s


class PayView(discord.ui.View):
    """Under a checkout link: pay on Stripe, then "I've paid" (the bot also checks by itself)."""

    def __init__(self, shop: Shop, session: dict, pack: Pack):
        super().__init__(timeout=CHECKOUT_MINUTES * 60 + 600)
        self.shop, self.session_id = shop, session["id"]
        self.add_item(
            discord.ui.Button(
                label=f"Pay {pack.cost}", url=session["url"], emoji="\N{CREDIT CARD}"
            )
        )
        check = discord.ui.Button(
            label="I've paid",
            emoji="\N{WHITE HEAVY CHECK MARK}",
            style=discord.ButtonStyle.secondary,
        )  # rarely needed: the bot notices by itself
        check.callback = self.paid
        self.add_item(check)

    async def paid(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            state = await self.shop.check(self.session_id)
        except Exception:  # noqa: BLE001
            log.exception("shop: checking checkout %s failed", self.session_id)
            await interaction.followup.send(
                "Couldn't reach Stripe just now. If you've paid, it'll come through "
                "within a minute or two by itself.",
                ephemeral=True,
            )
            return
        if state == "done":
            self.shop.waiting.pop(self.session_id, None)
            ch = self.shop.store.channels.get(interaction.user.id)
            where = f" Head to <#{ch}>." if ch else ""
            await interaction.followup.send(
                f"\N{PARTY POPPER} Payment received, you're all set.{where}",
                ephemeral=True,
            )
            self.stop()
        elif state == "unknown":
            await interaction.followup.send(
                "Your payment went through, but that pack isn't on sale any more, so I couldn't add it by "
                "myself. An admin has been told and will sort it out.",
                ephemeral=True,
            )
        elif state == "expired":
            await interaction.followup.send(
                f"That checkout expired without a payment. Pick a pack again in <#{self.shop.buy_channel_id}>.",
                ephemeral=True,
            )
        else:
            await interaction.followup.send(
                "Stripe hasn't seen the payment yet. Finish paying on the Stripe page, "
                "then press this again (it also comes through by itself within a "
                "minute).",
                ephemeral=True,
            )


async def start_purchase(
    shop: Shop, interaction: discord.Interaction, pack: Pack
) -> None:
    """A pack's button: a private message with the buyer's own Stripe link. The bot watches for
    the payment and turns this message into a link to their channel when it lands."""
    if interaction.guild_id is None or interaction.guild_id != getattr(
        shop.guild(), "id", None
    ):
        await interaction.response.send_message(
            f"Buy in <#{shop.buy_channel_id}>.", ephemeral=True
        )
        return
    await interaction.response.defer(ephemeral=True, thinking=True)
    try:
        s = await shop.checkout(interaction, pack)
    except ShopFull as e:
        await interaction.followup.send(str(e), view=WaitlistButton(shop, join=True), ephemeral=True)
        return
    except ShopError as e:
        await interaction.followup.send(str(e), ephemeral=True)
        return
    except Exception:  # noqa: BLE001
        log.exception("shop: making a checkout failed")
        await interaction.followup.send(
            "Couldn't start the payment just now. Try again in a minute.",
            ephemeral=True,
        )
        return
    shop.waiting[s["id"]] = interaction
    embed = discord.Embed(
        title=f"{pack.name} · {pack.cost}",
        colour=looks.BRAND,
        description=(
            f"Gives you **{pack.gives}**.\n\n**Press Pay** to pay with Stripe. "
            "Once it goes through, this message links to your own channel."
        ),
    )
    embed.set_footer(text=f"This payment link is just for you and lasts {CHECKOUT_MINUTES - 1} minutes.")
    await interaction.followup.send(
        embed=embed, view=PayView(shop, s, pack), ephemeral=True
    )


class ShopFront(discord.ui.View):
    """The buttons on the shop message: one per pack, and "My tokens". Persistent (fixed ids,
    no timeout), so they keep working after the bot restarts."""

    def __init__(self, shop: Shop, full: bool = False):
        super().__init__(timeout=None)
        self.shop = shop
        season_on = shop.store.season_running()
        if full:  # every spot taken: the waitlist instead of the packs
            w = discord.ui.Button(label="Join Waitlist", emoji="\N{BELL}", style=discord.ButtonStyle.success,
                                  custom_id="shop:waitlist")
            w.callback = self._waitlist
            self.add_item(w)
        for pack in ([] if full else shop.packs.values()):
            b = discord.ui.Button(
                label=(
                    f"{pack.name} · {pack.cost}"
                    if season_on or not pack.season
                    else f"{pack.name} · no season running"
                )[:80],
                style=(
                    discord.ButtonStyle.success
                    if pack.season
                    else discord.ButtonStyle.primary
                ),
                emoji=(
                    "\N{WHITE MEDIUM STAR}" if pack.season else "\N{ADMISSION TICKETS}"
                ),
                custom_id=f"shop:buy:{pack.price}",
                disabled=pack.season and not season_on,
            )
            b.callback = self._buyer(pack.price)
            self.add_item(b)
        me = discord.ui.Button(
            label="My tokens",
            emoji="\N{BUSTS IN SILHOUETTE}",
            style=discord.ButtonStyle.secondary,
            custom_id="shop:me",
        )
        me.callback = self._mine
        self.add_item(me)

    def _buyer(self, price: str):
        async def buy(interaction: discord.Interaction):
            pack = self.shop.packs.get(price)
            if pack is None:  # an old message from before a price was taken off sale
                await interaction.response.send_message(
                    "That pack isn't on sale any more.", ephemeral=True
                )
                return
            await start_purchase(self.shop, interaction, pack)

        return buy

    async def _waitlist(self, interaction: discord.Interaction):
        await join_from_button(self.shop, interaction)

    async def _mine(self, interaction: discord.Interaction):
        from .bot import balance_text  # here, as bot.py imports this module

        bot = self.shop.bot
        text = balance_text(bot, interaction.user, interaction.user)
        view = discord.ui.View()
        ch = self.shop.store.channels.get(interaction.user.id)
        if ch:
            view.add_item(
                discord.ui.Button(
                    label="Go to my channel",
                    emoji="\N{BLACK RIGHTWARDS ARROW}",
                    url=f"https://discord.com/channels/{interaction.guild_id}/{ch}",
                )
            )
        await interaction.response.send_message(text, view=view, ephemeral=True)


async def join_from_button(shop: Shop, interaction: discord.Interaction) -> None:
    await interaction.response.defer(ephemeral=True, thinking=True)
    on, text = await shop.join_waitlist(interaction.user)
    await interaction.followup.send(text, view=WaitlistButton(shop, join=False) if on else discord.utils.MISSING,
                                    ephemeral=True)


class WaitlistButton(discord.ui.View):
    """Under a private reply: "Join Waitlist", or "Leave waitlist" once they're on it."""

    def __init__(self, shop: Shop, join: bool):
        super().__init__(timeout=15 * 60)
        self.shop = shop
        b = discord.ui.Button(label="Join Waitlist" if join else "Leave waitlist", emoji="\N{BELL}" if join else None,
                              style=discord.ButtonStyle.success if join else discord.ButtonStyle.secondary)
        b.callback = self._join if join else self._leave
        self.add_item(b)

    async def _join(self, interaction: discord.Interaction):
        await join_from_button(self.shop, interaction)

    async def _leave(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True, thinking=True)
        gone = await self.shop.leave_waitlist(interaction.user.id)
        await interaction.followup.send("You've left the waitlist." if gone else "You weren't on the waitlist.",
                                        ephemeral=True)


def full_text(shop: Shop) -> str:
    """For a newcomer when every spot is taken."""
    return (f"\N{NO ENTRY SIGN} All **{shop.store.spot_limit}** spots are taken right now. Join the waitlist: "
            f"when a spot opens, {shop.notify_text()}, and the first to buy gets it.")


class TopUpView(discord.ui.View):
    """Top up buttons for a customer's own channel: one per pack, as in the shop. Persistent
    (fixed ids, no timeout), so they keep working after the bot restarts; ``every``: all packs,
    for registering those ids, even a season pass while no season runs."""

    def __init__(self, shop: Shop, every: bool = False):
        super().__init__(timeout=None)
        self.shop = shop
        season_on = shop.sells_pass and shop.store.season_running()
        for pack in shop.packs.values():
            if pack.season and not (season_on or every):
                continue
            b = discord.ui.Button(
                label=f"Top up: {pack.name} · {pack.cost}"[:80],
                style=discord.ButtonStyle.success if pack.season else discord.ButtonStyle.primary,
                emoji="\N{WHITE MEDIUM STAR}" if pack.season else "\N{ADMISSION TICKETS}",
                custom_id=f"shop:topup:{pack.price}",
            )
            b.callback = self._buyer(pack.price)
            self.add_item(b)

    def _buyer(self, price: str):
        async def buy(interaction: discord.Interaction):
            pack = self.shop.packs.get(price)
            if pack is None:  # taken off sale since this message went up
                await interaction.response.send_message("That pack isn't on sale any more: pick another one.",
                                                        ephemeral=True)
                return
            await start_purchase(self.shop, interaction, pack)

        return buy


def proof_line(shop: Shop) -> str:
    """The numbers that sell it: builds so far, accuracy, time; "" until there are enough."""
    st = shop.proof
    if st is None or st.builds < PROOF_MIN:
        return ""
    bits = [f"**{st.builds:,}** bases built"]
    if st.on_target_share is not None:
        bits.append(f"**{st.on_target_share * 100:.0f}%** of pieces on target")
    typical = st.typical_minutes()
    if typical is not None:
        bits.append(f"about **{round(typical)} min** a base")
    return " · ".join(bits)


def front_embed(shop: Shop) -> discord.Embed:
    """The shop message everyone sees in the buy channel: what it does, proof that it works, how
    to try it, and the packs."""
    who = support_mention(shop)
    bot = shop.bot
    e = discord.Embed(
        title="\N{GHOST} Mimikyu: copy any Clash of Clans base",
        colour=looks.BRAND,
        description="Seen a base you love? Send Mimikyu a screenshot. It builds that base, wall for wall, and "
        "gives you a link that copies it straight into your game. No dragging 300 walls about.\n\n"
        "\N{EUROPEAN CASTLE} **Town Hall 19 bases only** for now.\n\n" + SAFE,
    )
    proof = proof_line(shop)
    if proof:
        e.add_field(name="\N{TROPHY} So far", value=proof, inline=False)
    try_ = getattr(bot, "try_channel_id", None)
    if free_scans(shop) and try_:
        e.add_field(
            name="\N{SPARKLES} Try it free",
            inline=False,
            value=f"`/scan` a screenshot in <#{try_}> and see the blueprint before you pay "
            f"({free_scans(shop)} free scan{'s' if free_scans(shop) != 1 else ''} a day). You only pay to build it.",
        )
    e.add_field(
        name="How it works",
        inline=False,
        value=(
            "**1.** Pick a pack below and pay.\n"
            "**2.** Get your own private channel.\n"
            "**3.** `/scan` a screenshot or replay link, press **Build it**, get your link."
        ),
    )
    tokens = ("1 token = 1 base built. Scanning screenshots is free, and so are rescans. If a build fails, you "
              "get the token back." if free_scans(shop) else
              "1 token = 1 base. Rescans are free. If a scan fails, you get the token back.")
    extra = []
    if shop.library_size:
        extra.append(f"`/bases`: **{shop.library_size}** ready-made bases with links, free to browse.")
    if getattr(bot, "referral_tokens", 0) > 0:
        n = bot.referral_tokens
        extra.append(f"A friend sent you? `/refer` them before you buy and they get {n} free token{'s' if n != 1 else ''}.")
    if who:
        extra.append(f"Questions? Ping {who}.")
    e.add_field(name="Tokens", inline=False, value=tokens + ("\n" + "\n".join(extra) if extra else ""))
    free, limit = shop.spots_free(), shop.store.spot_limit
    if free == 0:
        e.add_field(
            name="\N{NO ENTRY SIGN} Sold out",
            inline=False,
            value=f"All **{limit}** spots are taken. Press **Join Waitlist**: when a spot opens, "
            f"{shop.notify_text()}, and the first to buy gets it.\nAlready have tokens? Top up in your own channel.",
        )
    elif free is not None:
        e.add_field(name="Spots left", value=f"Only **{free}** of {limit}: once they're gone, there's a waitlist.",
                    inline=False)
    for p in shop.packs.values():
        value = p.gives[0].upper() + p.gives[1:]
        if p.tokens > 1:
            value += f"\n{Pack('', amount=round(p.amount / p.tokens), currency=p.currency).cost} a base"
        e.add_field(name=f"{p.name} · {p.cost}", value=value, inline=True)
    if shop.sells_pass and shop.store.season_running():
        e.add_field(
            name="This season ends",
            value=f"{stamp(shop.store.season_end)} ({stamp(shop.store.season_end, 'R')})",
            inline=False,
        )
    if shop.image.startswith(("http://", "https://")):
        e.set_image(url=shop.image)
    elif shop.has_image_file():
        e.set_image(url=f"attachment://{SHOP_IMAGE}")
    e.set_footer(text="Secure payment by Stripe (card, Apple Pay, Google Pay) · My tokens shows what you have")
    return e


def parse_day(text: str) -> datetime:
    """``2027-01-31`` -> the end of that day, UTC."""
    day = datetime.strptime(text.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return day + timedelta(days=1)


def register(bot) -> None:
    """/refund (only when the bot has a shop), and /season when a season pass is on sale."""

    season = app_commands.Group(
        name="season", description="When the season (and every season pass) ends"
    )

    @season.command(
        name="end",
        description="Set when this season ends, instead of the ranked season "
        "(bot admins only)",
    )
    @app_commands.describe(
        date="The season's last day, YYYY-MM-DD (it ends at midnight UTC after it)"
    )
    async def end(interaction: discord.Interaction, date: str):
        await interaction.response.send_message(
            set_season(bot, interaction.user, date), ephemeral=True
        )

    @season.command(
        name="auto",
        description="Follow the Clash of Clans ranked season again (bot admins only)",
    )
    async def auto(interaction: discord.Interaction):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message(
                "Only bot admins can change the season.", ephemeral=True
            )
            return
        if not bot.shop.coc_token:
            await interaction.response.send_message(
                "Set COC_API_TOKEN in .env first: that's where the ranked "
                "season comes from.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        bot.shop.store.season_manual = False
        bot.shop.store.save()
        await bot.shop.refresh_season(force=True)
        await interaction.followup.send(
            season_text(bot.shop, interaction.user.id), ephemeral=True
        )

    @season.command(name="status", description="When the season ends")
    async def status(interaction: discord.Interaction):
        await interaction.response.send_message(
            season_text(bot.shop, interaction.user.id), ephemeral=True
        )

    if bot.shop.sells_pass:
        bot.tree.add_command(season)

    spots = app_commands.Group(
        name="spots", description="How many members can have tokens at once, and the waitlist"
    )

    @spots.command(
        name="limit",
        description="How many members can have tokens at once; 0 = no limit (bot admins only)",
    )
    @app_commands.describe(number="Most members with tokens (or a season pass) at once; 0 = no limit")
    async def limit(interaction: discord.Interaction, number: app_commands.Range[int, 0, 100000]):
        await interaction.response.send_message(
            set_spot_limit(bot, interaction.user, number), ephemeral=True
        )
        await refresh_spots(bot.shop)

    @spots.command(
        name="notify",
        description="How the waitlist hears a spot opened: ping the role, or DM each (bot admins only)",
    )
    @app_commands.describe(how="Ping the waitlist role in the shop channel, or DM everyone on the waitlist")
    @app_commands.choices(how=[
        app_commands.Choice(name="Ping the waitlist role in the shop channel", value="role"),
        app_commands.Choice(name="DM everyone on the waitlist", value="dm"),
    ])
    async def notify(interaction: discord.Interaction, how: app_commands.Choice[str]):
        await interaction.response.send_message(
            set_notify(bot, interaction.user, how.value), ephemeral=True
        )
        await refresh_spots(bot.shop)

    @spots.command(name="status", description="How many spots are taken, and who's waiting")
    async def spots_status(interaction: discord.Interaction):
        await interaction.response.send_message(
            spots_text(bot.shop, interaction.user), ephemeral=True,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    bot.tree.add_command(spots)

    waitlist = app_commands.Group(
        name="waitlist", description="Be told when a spot opens to buy tokens"
    )

    @waitlist.command(name="join", description="Be told when a spot opens to buy tokens")
    async def join(interaction: discord.Interaction):
        await join_from_button(bot.shop, interaction)

    @waitlist.command(name="leave", description="Stop being told when a spot opens")
    async def leave(interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True, thinking=True)
        gone = await bot.shop.leave_waitlist(interaction.user.id)
        await interaction.followup.send(
            "You've left the waitlist." if gone else "You aren't on the waitlist.", ephemeral=True
        )

    bot.tree.add_command(waitlist)

    @bot.tree.command(
        name="refund",
        description="Refund the unused part of a member's latest purchase "
        "(bot admins only)",
    )
    @app_commands.describe(member="Who to refund")
    async def refund(interaction: discord.Interaction, member: discord.User):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message(
                "Only bot admins can refund.", ephemeral=True
            )
            return
        quote = refund_quote(bot.shop, member.id)
        if quote is None:
            await interaction.response.send_message(
                f"<@{member.id}> has nothing left to refund: no paid purchase "
                "with anything unused.",
                ephemeral=True,
            )
            return
        sid, money, text = quote
        await interaction.response.send_message(
            text, view=RefundView(bot.shop, sid, member.id, money), ephemeral=True
        )


async def refresh_spots(shop: Shop) -> None:
    """After a /spots change: the shop message, and the waitlist if spots opened."""
    try:
        await shop.update_front()
        await shop.check_spots()
    except Exception:  # noqa: BLE001 - the poll tries again within seconds
        log.exception("shop: updating after a /spots change failed")


def set_spot_limit(bot, user, number: int) -> str:
    """``/spots limit``; returns the reply."""
    if not bot.is_admin(user):
        return "Only bot admins can set the limit."
    shop = bot.shop
    shop.store.spot_limit = number or None
    shop.store.save()
    taken = shop.spots_taken()
    if not number:
        return ("No limit now: anyone can buy tokens."
                + (" The waitlist is being told." if shop.store.waitlist else ""))
    text = (f"Up to **{number}** member{'s' if number != 1 else ''} can have tokens at once. "
            f"{taken} {'has' if taken == 1 else 'have'} a spot now")
    if taken >= number:
        text += (", so the shop is full: newcomers get **Join Waitlist** instead."
                 + (" Nobody loses tokens; spots open as members run out." if taken > number else ""))
    else:
        text += f": {number - taken} free."
    return text


def set_notify(bot, user, how: str) -> str:
    """``/spots notify``; returns the reply."""
    if not bot.is_admin(user):
        return "Only bot admins can change how the waitlist is told."
    shop = bot.shop
    shop.store.notify = how
    shop.store.save()
    text = f"When a spot opens, {shop.notify_text()}."
    if how == "role" and not shop.waitlist_role_id:
        text += " (No WAITLIST_ROLE_ID is set, so the message goes out without a ping.)"
    return text


def spots_text(shop: Shop, user) -> str:
    """``/spots status``: everyone sees the count and where they stand; admins also who's waiting."""
    st = shop.store
    if st.spot_limit is None:
        text = "No limit: anyone can buy tokens."
    else:
        free = shop.spots_free()
        text = (f"**{st.spot_limit - free} of {st.spot_limit}** spots taken"
                + (" (full)" if free == 0 else f", {free} free")
                + f" \N{MIDDLE DOT} **{len(st.waitlist)}** on the waitlist.")
        if shop.has_spot(user.id):
            text += "\nYou have a spot."
        elif user.id in st.waitlist:
            text += f"\nYou're on the waitlist: when a spot opens, {shop.notify_text()}."
    if shop.bot.is_admin(user):
        text += f"\n\nWaitlist told by: **{'DM' if st.notify == 'dm' else 'role ping'}** (`/spots notify`)."
        if st.waitlist:
            order = sorted(st.waitlist.items(), key=lambda kv: kv[1].get("at", 0))
            text += "\nWaiting: " + ", ".join(f"<@{u}>" for u, _ in order)
    return text[:1990]


def change_season(bot, new: datetime, manual: bool) -> int:
    """Set the season end. Passes that ended with the old end move along only while that season
    is still running (a correction); a season that's over keeps its passes ended. Returns how
    many moved."""
    st = bot.shop.store
    old = st.season_end
    st.season_end, st.season_manual = new, manual
    st.save()
    if old is None or old == new or old <= datetime.now(timezone.utc):
        return 0
    return bot.tokens.move_passes(old, new)


def season_text(shop: Shop, uid: int) -> str:
    """``/season status``: when it ends, and where that date comes from."""
    st = shop.store
    if st.season_running():
        source = (
            "set by an admin with `/season end` (`/season auto` follows the ranked season again)"
            if st.season_manual
            else (
                "the Clash of Clans ranked season"
                if shop.coc_token
                else "set by an admin"
            )
        )
        text = f"The season ends {stamp(st.season_end)} ({stamp(st.season_end, 'R')}): {source}."
    else:
        text = "No season is running: season passes aren't on sale. " + (
            "The ranked season's end couldn't be read from the Clash of Clans API; admins can use "
            "`/season end`."
            if shop.coc_token
            else "Admins: `/season end`."
        )
    if shop.bot.tokens.has_pass(uid):
        text += f"\nYour season pass runs until {stamp(shop.bot.tokens.passes[uid])}."
    return text


def set_season(bot, user, date: str) -> str:
    """``/season end``; returns the reply."""
    if not bot.is_admin(user):
        return "Only bot admins can set the season."
    try:
        new = parse_day(date)
    except ValueError:
        return f"{date!r} isn't a date like 2027-01-31."
    if new <= datetime.now(timezone.utc):
        return "That day is already over."
    moved = change_season(bot, new, manual=True)
    extra = (
        f" {moved} season pass{'es' if moved != 1 else ''} moved to end then too."
        if moved
        else ""
    )
    return f"The season now ends {stamp(new)} ({stamp(new, 'R')}).{extra}"


def refund_quote(shop: Shop, uid: int) -> tuple[str, int, str] | None:
    """(checkout id, pence back, preview text) for their newest purchase with something unused."""
    balance = shop.bot.tokens.balance(uid)
    for sid, p in shop.store.bought(uid):
        money, tokens = shop.store.refund_quote(sid, balance)
        if money <= 0:
            continue
        paid = Pack(p["price"], amount=p["amount"], currency=p["currency"]).cost
        back = Pack(p["price"], amount=money, currency=p["currency"]).cost
        when = stamp(datetime.fromtimestamp(p["at"], timezone.utc), "d")
        why = (
            "the part of the season still to run; their pass ends now"
            if p["season"]
            else f"{tokens} of {p['tokens']} tokens unused; those {tokens} are taken away"
        )
        return (
            sid,
            money,
            (
                f"Refund **{back}** of the {paid} <@{uid}> paid for **{shop._pack_name(p)}** on {when}?"
                f"\nThat's {why}. Stripe sends it back to their card."
            ),
        )
    return None


class RefundView(discord.ui.View):
    def __init__(self, shop: Shop, session: str, uid: int, money: int):
        super().__init__(timeout=10 * 60)
        self.shop, self.session, self.uid, self.money = shop, session, uid, money

    @discord.ui.button(
        label="Refund",
        emoji="\N{LEFTWARDS ARROW WITH HOOK}",
        style=discord.ButtonStyle.danger,
    )
    async def go(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not self.shop.bot.is_admin(interaction.user):
            await interaction.response.send_message(
                "Only bot admins can refund.", ephemeral=True
            )
            return
        self.stop()
        await interaction.response.edit_message(content="Refunding…", view=None)
        shop = self.shop
        async with shop.lock:
            p = shop.store.purchases[self.session]
            money, _ = shop.store.refund_quote(
                self.session, shop.bot.tokens.balance(self.uid)
            )
            if p["status"] != "paid" or money != self.money:
                await interaction.edit_original_response(
                    content="Their purchase changed since the preview (tokens "
                    "used, or already refunded). Run `/refund` again."
                )
                return
            try:
                await asyncio.to_thread(
                    shop.api.refund,
                    p["payment_intent"],
                    money,
                    {"discord_user": str(self.uid), "by": str(interaction.user.id)},
                )
            except Exception as e:  # noqa: BLE001
                log.exception("shop: refund failed")
                await interaction.edit_original_response(
                    content=f"Stripe refused the refund: {e}"
                )
                return
            took = shop.take_back(self.session, "refunded", money)
            await shop._undo_referral(self.session)
        cost = Pack("", amount=money, currency=p["currency"]).cost
        await interaction.edit_original_response(
            content=f"\N{WHITE HEAVY CHECK MARK} Refunded {cost} to <@{self.uid}>;"
            f" {took}."
        )
        await shop._tell(
            self.uid,
            f"You've been refunded {cost} for **{shop._pack_name(p)}**: {took}.",
        )

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.stop()
        await interaction.response.edit_message(
            content="Cancelled: nothing refunded.", view=None
        )
