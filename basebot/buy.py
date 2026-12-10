"""The Stripe shop in Discord: /buy, each customer's private channel, and the admin commands
/season and /refund. The bookkeeping is in basebot/shop.py.

  /buy                  (in BUY_CHANNEL_ID only) pick a pack; pay on Stripe's page; the bot
                        adds the tokens (or season pass) and opens the buyer's own channel in
                        the SHOP_CATEGORY category, with a welcome message
  /season end|status    (WHITELIST_ADMINS) when the season, and every season pass, ends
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
from datetime import datetime, timedelta, timezone

import discord
from discord import app_commands

from . import looks
from .shop import Pack, ShopStore, StripeAPI, now_ts

log = logging.getLogger("basebot.shop")
POLL_SECONDS = 60
CHECKOUT_MINUTES = 31  # Stripe's shortest checkout life is 30 minutes

CUSTOMER = discord.PermissionOverwrite(view_channel=True, send_messages=True, attach_files=True, embed_links=True,
                                       read_message_history=True, use_application_commands=True)
STAFF = CUSTOMER
BOT = discord.PermissionOverwrite(view_channel=True, send_messages=True, attach_files=True, embed_links=True,
                                  read_message_history=True, manage_channels=True)
HIDDEN = discord.PermissionOverwrite(view_channel=False)
# What the bot itself needs to make customer channels: Discord only lets it hand out (in a new
# channel's permissions) what it has, and Manage Roles to set a channel's permissions at all.
NEEDED = ("view_channel", "manage_channels", "manage_roles", "send_messages", "embed_links", "attach_files",
          "read_message_history", "use_application_commands")
NICE = {"view_channel": "View Channels", "manage_channels": "Manage Channels", "manage_roles": "Manage Roles",
        "send_messages": "Send Messages", "embed_links": "Embed Links", "attach_files": "Attach Files",
        "read_message_history": "Read Message History", "use_application_commands": "Use Application Commands"}
SETUP_PROBLEM = ("The shop can't open your channel right now (a setup problem on our side; the admins can see "
                 "what in the bot's log). You haven't been charged. Please try again later.")


def missing_permissions(where, me) -> list[str]:
    """The permissions in NEEDED the bot (``me``) lacks in ``where`` (a server or category)."""
    perms = me.guild_permissions if where is None else where.permissions_for(me)
    if getattr(perms, "administrator", False):
        return []
    return [NICE[n] for n in NEEDED if not getattr(perms, n, False)]


class ShopError(Exception):
    """Why a checkout can't be made: said to the buyer as it is."""


def stamp(when: datetime, style: str = "f") -> str:
    """A Discord timestamp: shown in each reader's own time zone."""
    return f"<t:{int(when.timestamp())}:{style}>"


def welcome_embed(shop: "Shop", member, pack: Pack) -> discord.Embed:
    help_line = f"\n\n**Need a hand?** Ping <@{shop.support_id}> here." if shop.support_id else ""
    e = discord.Embed(
        title="Welcome to Mimikyu \N{GHOST}",
        colour=looks.GOOD,
        description=(
            "**Mimikyu** copies Clash of Clans bases for you. Show it any base and it reads every building "
            "and wall, draws you a blueprint, then **builds the base for real** on one of our game accounts and "
            "gives you a share link that opens it straight in your game, ready to copy." + help_line),
    )
    e.add_field(name="How to use it (right here, in this channel)", inline=False, value=(
        "**1.** `/scan` with a screenshot of the base: zoomed all the way out, the whole base on screen. "
        "Up to 3 more close-ups (`image2`–`image4`) help with buildings hidden behind tall ones. A screen "
        "recording of a replay works too.\n"
        "**2.** Check the blueprint. If something's off, press **Rescan** with a clearer screenshot (free).\n"
        "**3.** Press **Build it**. A full base takes about 30–60 minutes; progress is posted here.\n"
        "**4.** When it's done, check the result picture, then press **Save & share** for the link. Tap it "
        "in Clash of Clans to copy the base."))
    e.add_field(name="Tokens", inline=False, value=(
        "One token is one `/scan` and one build of it (also for a base we've already built: you get its "
        "link straight away). A scan that can't read the base, or a build that can't start, gives the token "
        "back. A **season pass** means unlimited scans and builds until the season ends. "
        "`/tokens balance` shows what you have; `/buy` for more."))
    e.add_field(name="You just got", value=pack.gives, inline=False)
    e.set_footer(text="Only you and the admins can see this channel. /help shows every command.")
    return e


class Shop:
    def __init__(self, bot, api: StripeAPI, store: ShopStore, packs: dict[str, Pack], buy_channel_id: int,
                 category: str = "Mimikyu", support_id: int | None = None):
        self.bot, self.api, self.store = bot, api, store
        self.packs = packs
        self.buy_channel_id, self.category, self.support_id = buy_channel_id, category or "Mimikyu", support_id
        self.lock = asyncio.Lock()  # one change to purchases at a time (button, poll, /refund)
        self.ready = False  # prices read from Stripe
        self.running = False

    # --- setup --------------------------------------------------------------------------
    async def load_packs(self) -> None:
        """Names and prices from Stripe (the .env only says what each price gives)."""
        loaded = {}
        for pid, pack in self.packs.items():
            p = await asyncio.to_thread(self.api.price, pid)
            if not p.get("active") or p.get("type") != "one_time":
                raise RuntimeError(f"Stripe price {pid} must be active and one-time")
            product = p.get("product") or {}
            loaded[pid] = Pack(pid, pack.tokens, pack.season, product.get("name") or pack.gives,
                               int(p["unit_amount"]), p["currency"])
        self.packs = loaded
        self.ready = True
        log.info("shop: %s", ", ".join(f"{p.name} ({p.cost}: {p.gives})" for p in self.packs.values()))

    def start(self) -> None:
        if not self.running:
            self.running = True
            asyncio.create_task(self.poll_forever())

    async def poll_forever(self) -> None:
        while True:
            try:
                if not self.ready:
                    await self.load_packs()
                await self.poll()
            except Exception:  # noqa: BLE001 - Stripe or Discord hiccup: try again next minute
                log.exception("shop: checking Stripe failed")
            await asyncio.sleep(POLL_SECONDS)

    def guild(self):
        ch = self.bot.get_channel(self.buy_channel_id)
        return getattr(ch, "guild", None)

    # --- checking Stripe ------------------------------------------------------------------
    async def poll(self) -> None:
        """Paid checkouts, expired ones (their unused channels go), refunds and chargebacks."""
        async with self.lock:
            now = now_ts()
            for sid, p in list(self.store.pending.items()):
                if now > int(p["expires"]) + 120:
                    s = await asyncio.to_thread(self.api.checkout, sid)
                    if s.get("status") == "complete" and s.get("payment_status") == "paid":
                        await self._fulfill(s)
                    else:
                        await self._delete_channel(self.store.drop_pending(sid))
            for s in await asyncio.to_thread(self.api.completed_checkouts, now - 3 * 24 * 3600):
                if s["id"] not in self.store.purchases and s.get("payment_status") == "paid":
                    await self._fulfill(s)
            for e in await asyncio.to_thread(self.api.events, self.store.events_since):
                if not self.store.seen(e["id"]):
                    await self._on_event(e)
                    self.store.mark_seen(e["id"], int(e["created"]))

    async def check(self, session_id: str) -> str:
        """For "I've paid": "done", "unpaid" or "expired"."""
        async with self.lock:
            if session_id in self.store.purchases:
                return "done"
            s = await asyncio.to_thread(self.api.checkout, session_id)
            if s.get("status") == "complete" and s.get("payment_status") == "paid":
                await self._fulfill(s)
                return "done"
            return "expired" if s.get("status") == "expired" else "unpaid"

    async def _fulfill(self, s: dict) -> None:
        """Give what a paid checkout bought (once), and open the buyer's channel."""
        meta = s.get("metadata") or {}
        try:
            uid = int(meta["discord_user"])
        except (KeyError, ValueError):
            log.error("shop: checkout %s has no Discord user", s.get("id"))
            return
        pack = self.packs.get(meta.get("price", ""))
        if pack is None:
            log.error("shop: checkout %s bought price %s, which isn't in STRIPE_PRICES; nothing given",
                      s.get("id"), meta.get("price"))
            return
        until = None
        if pack.season:
            until = datetime.fromisoformat(meta["season_end"]) if meta.get("season_end") else self.store.season_end
            until = until or datetime.now(timezone.utc) + timedelta(days=30)
        pi = s.get("payment_intent")
        pi = pi.get("id") if isinstance(pi, dict) else pi
        if not self.store.record(s["id"], uid, pack, int(s.get("amount_total") or pack.amount),
                                 s.get("currency") or pack.currency, pi, until):
            return
        if pack.season:
            self.bot.tokens.give_pass(uid, until)
        else:
            self.bot.tokens.give(uid, pack.tokens)
        log.info("shop: %s bought %s (%s)", uid, pack.name, pack.gives)
        try:
            await self._open_channel(uid, meta.get("channel"), pack)
        except Exception:  # noqa: BLE001 - what they bought is theirs already; the channel can be fixed by hand
            log.exception("shop: couldn't open %s's channel", uid)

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
        self.store.save()
        if first:
            await ch.send(member.mention, embed=welcome_embed(self, member, pack))
        else:
            what = (f"Your season pass runs until {stamp(self.bot.tokens.passes[uid])}." if pack.season
                    else f"You now have **{self.bot.tokens.balance(uid)}** tokens.")
            await ch.send(f"{member.mention} \N{ADMISSION TICKETS} Thanks! **{pack.name}** added. {what}")

    async def make_channel(self, guild, member):
        """A new customer channel, hidden from everyone but the bot and admins (the buyer is
        let in once they've paid)."""
        if lacking := missing_permissions(None, guild.me):
            log.error("shop: can't make customer channels: give the bot's role %s (Server Settings > Roles)",
                      ", ".join(lacking))
            raise ShopError(SETUP_PROBLEM)
        cat = discord.utils.get(guild.categories, name=self.category)
        if cat is not None and (lacking := missing_permissions(cat, guild.me)):
            log.error("shop: the %r category blocks the bot (missing %s there): edit the category's permissions "
                      "to allow the bot's role those, or delete the category and the bot will make its own",
                      self.category, ", ".join(lacking))
            raise ShopError(SETUP_PROBLEM)
        if cat is None:
            cat = await guild.create_category(self.category, overwrites={guild.default_role: HIDDEN, guild.me: BOT},
                                              reason="Mimikyu customer channels")
        overwrites = {guild.default_role: HIDDEN, guild.me: BOT}
        for aid in sorted(self.bot.admin_ids):
            try:
                overwrites[guild.get_member(aid) or await guild.fetch_member(aid)] = STAFF
            except discord.HTTPException:  # not in this server
                pass
        name = f"{member.name}-scan"[:100]
        try:
            return await guild.create_text_channel(name, category=cat, overwrites=overwrites,
                                                   topic=f"Mimikyu scans and builds for {member.name}",
                                                   reason="Mimikyu purchase")
        except discord.Forbidden as e:
            log.error("shop: Discord refused to make %s's channel (%s). Give the bot's role Manage Channels, Manage "
                      "Roles and the permissions it hands out (%s), or Administrator; and check the %r category "
                      "doesn't deny it any", member.name, e.text or e, ", ".join(NICE.values()), self.category)
            raise ShopError(SETUP_PROBLEM) from e

    async def _delete_channel(self, channel_id: int | None) -> None:
        guild = self.guild()
        ch = guild.get_channel(channel_id) if guild and channel_id else None
        if ch is not None:
            try:
                await ch.delete(reason="Mimikyu checkout expired unpaid")
            except discord.HTTPException:
                log.warning("shop: couldn't delete unused channel %s", channel_id)

    async def _on_event(self, e: dict) -> None:
        """A refund made in Stripe's dashboard, or a chargeback: take away what wasn't used."""
        obj = (e.get("data") or {}).get("object") or {}
        pi = obj.get("payment_intent")
        found = self.store.by_payment(pi) if pi else None
        if found is None or found[1]["status"] != "paid":  # not ours, or /refund already settled it
            return
        sid, p = found
        kind = "refunded" if e["type"] == "charge.refunded" else "disputed"
        money = int(obj.get("amount_refunded") or 0) if kind == "refunded" else 0
        took = self.take_back(sid, kind, money)
        log.warning("shop: purchase %s by %s %s in Stripe; took back %s", sid, p["user"], kind, took)
        await self._tell(p["user"], f"Your purchase **{self._pack_name(p)}** was {kind}: {took}.")

    def take_back(self, session: str, kind: str, money: int) -> str:
        """Remove what's left of a purchase (its unused tokens, or the pass) and settle it."""
        p = self.store.purchases[session]
        uid = p["user"]
        _, tokens = self.store.refund_quote(session, self.bot.tokens.balance(uid))
        if p["season"]:
            self.bot.tokens.end_pass(uid, why=kind)
            took = "the season pass has ended"
        else:
            if tokens:
                self.bot.tokens.give(uid, -tokens)
            took = f"{tokens} unused token{'s' if tokens != 1 else ''} removed"
        self.store.settle(session, kind, money, tokens)
        return took

    def _pack_name(self, p: dict) -> str:
        pack = self.packs.get(p["price"])
        return pack.name if pack and pack.name else (f"{p['tokens']} tokens" if not p["season"] else "season pass")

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
        """A Stripe checkout for ``pack``, paying into the buyer's channel (made now, hidden,
        if they haven't one). Raises ShopError with what to tell them."""
        user, guild = interaction.user, interaction.guild
        if pack.season:
            if not self.store.season_running():
                raise ShopError("No season is running right now, so season passes aren't on sale. Try again soon.")
            if self.bot.tokens.has_pass(user.id) and self.bot.tokens.passes[user.id] >= self.store.season_end:
                raise ShopError(f"You already have a season pass until {stamp(self.bot.tokens.passes[user.id])}.")
        async with self.lock:
            cid = self.store.channel_for(user.id)
            ch = guild.get_channel(cid) if cid else None
            made = ch is None
            if made:
                ch = await self.make_channel(guild, user)
            meta = {"app": StripeAPI.APP, "discord_user": str(user.id), "discord_name": user.name[:100],
                    "price": pack.price, "channel": str(ch.id)}
            if pack.season:
                meta["season_end"] = self.store.season_end.isoformat()
            try:
                s = await asyncio.to_thread(
                    self.api.create_checkout, mode="payment", line_items=[{"price": pack.price, "quantity": 1}],
                    client_reference_id=str(user.id), metadata=meta, payment_intent_data={"metadata": meta},
                    success_url=f"https://discord.com/channels/{guild.id}/{ch.id}",
                    cancel_url=f"https://discord.com/channels/{guild.id}/{self.buy_channel_id}",
                    expires_at=now_ts() + CHECKOUT_MINUTES * 60)
            except Exception:
                if made and self.store.channel_for(user.id) is None:
                    await ch.delete(reason="Mimikyu checkout failed")
                raise
            self.store.add_pending(s["id"], user.id, pack.price, ch.id, int(s.get("expires_at") or 0))
            return s


class PayView(discord.ui.View):
    """Under a checkout link: pay on Stripe, then "I've paid" (the bot also checks by itself)."""

    def __init__(self, shop: Shop, session: dict, pack: Pack):
        super().__init__(timeout=CHECKOUT_MINUTES * 60 + 600)
        self.shop, self.session_id = shop, session["id"]
        self.add_item(discord.ui.Button(label=f"Pay {pack.cost}", url=session["url"], emoji="\N{CREDIT CARD}"))

    @discord.ui.button(label="I've paid", emoji="\N{WHITE HEAVY CHECK MARK}", style=discord.ButtonStyle.success)
    async def paid(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            state = await self.shop.check(self.session_id)
        except Exception:  # noqa: BLE001
            log.exception("shop: checking checkout %s failed", self.session_id)
            await interaction.followup.send("Couldn't reach Stripe just now. If you've paid, it'll come through "
                                            "within a minute or two by itself.", ephemeral=True)
            return
        if state == "done":
            ch = self.shop.store.channels.get(interaction.user.id)
            where = f" Head to <#{ch}>." if ch else ""
            await interaction.followup.send(f"\N{PARTY POPPER} Payment received, you're all set.{where}",
                                            ephemeral=True)
            self.stop()
        elif state == "expired":
            await interaction.followup.send("That checkout expired without a payment. Use `/buy` again.",
                                            ephemeral=True)
        else:
            await interaction.followup.send("Stripe hasn't seen the payment yet. Finish paying on the Stripe page, "
                                            "then press this again (it also comes through by itself within a "
                                            "minute).", ephemeral=True)


class BuyView(discord.ui.View):
    """One button per pack."""

    def __init__(self, shop: Shop):
        super().__init__(timeout=15 * 60)
        self.shop = shop
        for pack in shop.packs.values():
            b = discord.ui.Button(label=f"{pack.name} · {pack.cost}"[:80], style=discord.ButtonStyle.primary,
                                  emoji="\N{WHITE MEDIUM STAR}" if pack.season else "\N{ADMISSION TICKETS}")
            b.callback = self._buyer(pack)
            self.add_item(b)

    def _buyer(self, pack: Pack):
        async def buy(interaction: discord.Interaction):
            await interaction.response.defer(ephemeral=True, thinking=True)
            try:
                s = await self.shop.checkout(interaction, pack)
            except ShopError as e:
                await interaction.followup.send(str(e), ephemeral=True)
                return
            except Exception:  # noqa: BLE001
                log.exception("shop: making a checkout failed")
                await interaction.followup.send("Couldn't start the payment just now. Try again in a minute.",
                                                ephemeral=True)
                return
            embed = discord.Embed(title=f"{pack.name} · {pack.cost}", colour=discord.Colour.blurple(), description=(
                f"Gives you **{pack.gives}**.\n\nPress **Pay** to pay securely on Stripe (the link is just for "
                f"you, and lasts {CHECKOUT_MINUTES - 1} minutes). Once paid you'll get your own channel here, "
                "where you use the bot."))
            await interaction.followup.send(embed=embed, view=PayView(self.shop, s, pack), ephemeral=True)
        return buy


def shop_embed(shop: Shop, user) -> discord.Embed:
    e = discord.Embed(title="Mimikyu shop", colour=discord.Colour.blurple(), description=(
        "**Mimikyu** reads a Clash of Clans base from a screenshot, builds it on one of our accounts and gives "
        "you a link to copy it. One token is one scan and one build of it."))
    for p in shop.packs.values():
        e.add_field(name=f"{p.name} · {p.cost}", value=p.gives[0].upper() + p.gives[1:], inline=True)
    if shop.store.season_running():
        e.add_field(name="Season ends", value=stamp(shop.store.season_end), inline=False)
    tokens = shop.bot.tokens
    if tokens.known(user.id):
        n = tokens.balance(user.id)
        e.set_footer(text=f"You have {n} token{'s' if n != 1 else ''}"
                          + (" and a season pass." if tokens.has_pass(user.id) else "."))
    return e


def parse_day(text: str) -> datetime:
    """``2027-01-31`` -> the end of that day, UTC."""
    day = datetime.strptime(text.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return day + timedelta(days=1)


def register(bot) -> None:
    """/buy, /season and /refund (only when the bot has a shop)."""

    @bot.tree.command(name="buy", description="Buy tokens or a season pass")
    @app_commands.guild_only()
    async def buy(interaction: discord.Interaction):
        shop = bot.shop
        if interaction.channel_id != shop.buy_channel_id:
            await interaction.response.send_message(f"Use `/buy` in <#{shop.buy_channel_id}>.", ephemeral=True)
            return
        if not shop.ready or not shop.packs:
            await interaction.response.send_message("The shop is still starting up. Try again in a minute.",
                                                    ephemeral=True)
            return
        await interaction.response.send_message(embed=shop_embed(shop, interaction.user), view=BuyView(shop),
                                                ephemeral=True)

    season = app_commands.Group(name="season", description="When the season (and every season pass) ends")

    @season.command(name="end", description="Set when the season ends (bot admins only)")
    @app_commands.describe(date="The season's last day, YYYY-MM-DD (it ends at midnight UTC after it)")
    async def end(interaction: discord.Interaction, date: str):
        await interaction.response.send_message(set_season(bot, interaction.user, date), ephemeral=True)

    @season.command(name="status", description="When the season ends")
    async def status(interaction: discord.Interaction):
        st = bot.shop.store
        text = (f"The season ends {stamp(st.season_end)} ({stamp(st.season_end, 'R')})." if st.season_running()
                else "No season is running: season passes aren't on sale. Admins: `/season end`.")
        if bot.tokens.has_pass(interaction.user.id):
            text += f"\nYour season pass runs until {stamp(bot.tokens.passes[interaction.user.id])}."
        await interaction.response.send_message(text, ephemeral=True)

    bot.tree.add_command(season)

    @bot.tree.command(name="refund", description="Refund the unused part of a member's latest purchase "
                                                 "(bot admins only)")
    @app_commands.describe(member="Who to refund")
    async def refund(interaction: discord.Interaction, member: discord.User):
        if not bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can refund.", ephemeral=True)
            return
        quote = refund_quote(bot.shop, member.id)
        if quote is None:
            await interaction.response.send_message(f"<@{member.id}> has nothing left to refund: no paid purchase "
                                                    "with anything unused.", ephemeral=True)
            return
        sid, money, text = quote
        await interaction.response.send_message(text, view=RefundView(bot.shop, sid, member.id, money),
                                                ephemeral=True)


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
    st = bot.shop.store
    old, st.season_end = st.season_end, new
    st.save()
    moved = bot.tokens.move_passes(old, new) if old else 0
    extra = f" {moved} season pass{'es' if moved != 1 else ''} moved to end then too." if moved else ""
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
        why = ("the part of the season still to run; their pass ends now" if p["season"]
               else f"{tokens} of {p['tokens']} tokens unused; those {tokens} are taken away")
        return sid, money, (f"Refund **{back}** of the {paid} <@{uid}> paid for **{shop._pack_name(p)}** on {when}?"
                            f"\nThat's {why}. Stripe sends it back to their card.")
    return None


class RefundView(discord.ui.View):
    def __init__(self, shop: Shop, session: str, uid: int, money: int):
        super().__init__(timeout=10 * 60)
        self.shop, self.session, self.uid, self.money = shop, session, uid, money

    @discord.ui.button(label="Refund", emoji="\N{LEFTWARDS ARROW WITH HOOK}", style=discord.ButtonStyle.danger)
    async def go(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not self.shop.bot.is_admin(interaction.user):
            await interaction.response.send_message("Only bot admins can refund.", ephemeral=True)
            return
        self.stop()
        await interaction.response.edit_message(content="Refunding…", view=None)
        shop = self.shop
        async with shop.lock:
            p = shop.store.purchases[self.session]
            money, _ = shop.store.refund_quote(self.session, shop.bot.tokens.balance(self.uid))
            if p["status"] != "paid" or money != self.money:
                await interaction.edit_original_response(content="Their purchase changed since the preview (tokens "
                                                                 "used, or already refunded). Run `/refund` again.")
                return
            try:
                await asyncio.to_thread(shop.api.refund, p["payment_intent"], money,
                                        {"discord_user": str(self.uid), "by": str(interaction.user.id)})
            except Exception as e:  # noqa: BLE001
                log.exception("shop: refund failed")
                await interaction.edit_original_response(content=f"Stripe refused the refund: {e}")
                return
            took = shop.take_back(self.session, "refunded", money)
        cost = Pack("", amount=money, currency=p["currency"]).cost
        await interaction.edit_original_response(content=f"\N{WHITE HEAVY CHECK MARK} Refunded {cost} to <@{self.uid}>;"
                                                         f" {took}.")
        await shop._tell(self.uid, f"You've been refunded {cost} for **{shop._pack_name(p)}**: {took}.")

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.stop()
        await interaction.response.edit_message(content="Cancelled: nothing refunded.", view=None)
