"""The Stripe shop's bookkeeping: what's for sale, checkouts waiting to be paid, purchases,
each customer's channel, and the season's end. No Discord here (that's basebot/buy.py).

How a purchase goes: a pack button makes a Stripe Checkout page for one pack (``Pack``) and remembers
it in ``pending``. Nothing calls the bot back (no webhook): the bot asks Stripe instead, when
the buyer presses "I've paid", and every minute for any completed checkout it made. Each
paid checkout is recorded in ``purchases`` once (its id is the key), so a payment is never
counted twice, even across restarts.

Spots: an admin can cap how many members have tokens at once (``spot_limit``; /spots limit).
A member holds a spot while they have tokens left or a season pass running, and an open
checkout holds one for its buyer. When every spot is taken the shop closes to newcomers,
who can join the ``waitlist`` instead; when a spot opens, everyone on it is told at once
(a role ping or a DM each, ``notify``) and the first to buy gets it.

Refunds give back only what wasn't used: for tokens, the share of the pack still unspent
(a member's tokens are counted as coming from their newest packs first); for a season pass,
the share of its time still to run.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path("data/shop.json")
SEEN_EVENTS = 500  # newest Stripe event ids kept, so an event isn't handled twice
EXPIRY_SLACK = 120  # seconds after a checkout's end that a payment made just in time may still show up
NOTIFY = ("role", "dm")  # how the waitlist hears a spot opened: a role ping, or a DM each


@dataclass(frozen=True)
class Pack:
    """One thing for sale: a Stripe price, and what it gives (``tokens``, or a season pass)."""
    price: str
    tokens: int = 0
    season: bool = False
    name: str = ""  # from Stripe: the product's name
    amount: int = 0  # in the smallest unit (pence)
    currency: str = "gbp"

    @property
    def cost(self) -> str:
        sign = {"gbp": "£", "usd": "$", "eur": "€"}.get(self.currency.lower())
        return f"{sign}{self.amount / 100:.2f}" if sign else f"{self.amount / 100:.2f} {self.currency.upper()}"

    @property
    def gives(self) -> str:
        return "unlimited scans and builds until the season ends" if self.season else \
            f"{self.tokens} token{'s' if self.tokens != 1 else ''}"

    @property
    def sold(self) -> dict[str, str]:
        """What it gives, for a checkout's metadata (read back by ``pack_from``)."""
        return {"pack": self.name[:100], "season" if self.season else "tokens": "1" if self.season else str(self.tokens)}


def parse_prices(text: str) -> dict[str, Pack]:
    """``price_a=10, price_b=season`` -> {price id: Pack}."""
    out: dict[str, Pack] = {}
    for item in text.replace(";", ",").split(","):
        if "=" not in item:
            continue
        price, what = (t.strip() for t in item.split("=", 1))
        if not price.startswith("price_"):
            raise SystemExit(f"STRIPE_PRICES: {price!r} isn't a Stripe price id (price_...)")
        if what.lower() == "season":
            out[price] = Pack(price, season=True)
        elif what.isdigit() and int(what) > 0:
            out[price] = Pack(price, tokens=int(what))
        else:
            raise SystemExit(f"STRIPE_PRICES: {price} must be a number of tokens or 'season', not {what!r}")
    return out


def pack_from(meta: dict) -> Pack | None:
    """What a checkout sold, from the metadata the bot put on it (``Pack.sold``): for a price
    taken out of STRIPE_PRICES since. None if it doesn't say (a checkout from an older version)."""
    if meta.get("season") == "1" or meta.get("season_end"):
        return Pack(meta.get("price", ""), season=True, name=meta.get("pack", ""))
    tokens = str(meta.get("tokens", ""))
    return Pack(meta.get("price", ""), tokens=int(tokens), name=meta.get("pack", "")) if tokens.isdigit() else None


def now_ts() -> int:
    return int(time.time())


class ShopStore:
    """Saved to ``path`` after every change (``path=None``: kept in memory only)."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self.season_end: datetime | None = None
        self.season_manual = False  # season_end was set with /season end (not from the CoC API)
        self.shop_message: int | None = None  # the shop message in the buy channel
        self.channels: dict[int, int] = {}  # member -> their customer channel (after paying)
        self.pending: dict[str, dict] = {}  # checkout id -> {user, price, channel, expires}
        self.purchases: dict[str, dict] = {}  # checkout id -> what was bought, paid and refunded
        self.events_since: int = now_ts() - 24 * 3600  # Stripe events older than this are handled
        self.seen_events: list[str] = []
        self.spot_limit: int | None = None  # most members with tokens at once (None: no limit)
        self.notify = "role"  # one of NOTIFY
        self.waitlist: dict[int, dict] = {}  # member -> {"at": when they joined, "role": the bot gave them the role}
        self.announced_free = 0  # free spots the waitlist was last told about
        self.closing: dict[int, int] = {}  # member out of tokens (or gone) -> when their channel is deleted (unix time)
        self.left: dict[int, int] = {}  # member who left the server -> when (their tokens are kept, their spot isn't)
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                end = raw.get("season_end")
                self.season_end = datetime.fromisoformat(end) if end else None
                self.season_manual = bool(raw.get("season_manual", False))
                self.shop_message = raw.get("shop_message")
                self.channels = {int(u): int(c) for u, c in raw.get("channels", {}).items()}
                self.pending = dict(raw.get("pending", {}))
                self.purchases = dict(raw.get("purchases", {}))
                self.events_since = int(raw.get("events_since", self.events_since))
                self.seen_events = list(raw.get("seen_events", []))
                limit = raw.get("spot_limit")
                self.spot_limit = int(limit) if limit is not None else None
                self.notify = raw.get("notify") if raw.get("notify") in NOTIFY else "role"
                self.waitlist = {int(u): dict(w) for u, w in raw.get("waitlist", {}).items()}
                self.announced_free = int(raw.get("announced_free", 0))
                self.closing = {int(u): int(t) for u, t in raw.get("closing", {}).items()}
                self.left = {int(u): int(t) for u, t in raw.get("left", {}).items()}
            except (ValueError, TypeError, AttributeError) as e:
                raise SystemExit(f"{self.path} is broken ({e}); fix or delete it") from e

    # --- season -------------------------------------------------------------------------
    def season_running(self, now: datetime | None = None) -> bool:
        return self.season_end is not None and (now or datetime.now(timezone.utc)) < self.season_end

    # --- channels -----------------------------------------------------------------------
    def channel_ids(self) -> set[int]:
        """Customer channels, paid for or waiting on a checkout."""
        return set(self.channels.values()) | {int(p["channel"]) for p in self.pending.values() if p.get("channel")}

    def channel_for(self, user_id: int) -> int | None:
        """Their channel: paid for, else one made for a checkout still open."""
        if user_id in self.channels:
            return self.channels[user_id]
        return next((int(p["channel"]) for p in self.pending.values()
                     if p["user"] == user_id and p.get("channel")), None)

    # --- waitlist -----------------------------------------------------------------------
    def join_waitlist(self, user_id: int, role_given: bool = False) -> bool:
        """False if they're on it already."""
        if user_id in self.waitlist:
            return False
        self.waitlist[user_id] = {"at": now_ts(), "role": role_given}
        self.save()
        return True

    def leave_waitlist(self, user_id: int) -> dict | None:
        """Their entry (None if they weren't on it)."""
        w = self.waitlist.pop(user_id, None)
        if w is not None:
            self.save()
        return w

    # --- checkouts ----------------------------------------------------------------------
    def add_pending(self, session: str, user_id: int, price: str, channel: int | None, expires: int) -> None:
        self.pending[session] = {"user": user_id, "price": price, "channel": channel, "expires": expires}
        self.save()

    def open_checkouts(self, now: int | None = None) -> list[dict]:
        """The checkouts that can still be paid (with a little slack): those hold a spot."""
        now = now_ts() if now is None else now
        return [p for p in self.pending.values() if now <= int(p["expires"]) + EXPIRY_SLACK]

    def drop_pending(self, session: str) -> int | None:
        """Forget an open checkout; returns its channel if nothing else needs it any more (it
        was made for checkouts, nobody paid, and no other checkout uses it), to delete."""
        p = self.pending.pop(session, None)
        self.save()
        if p is None or not p.get("channel"):
            return None
        ch = int(p["channel"])
        if ch in self.channels.values() or any(int(q.get("channel") or 0) == ch for q in self.pending.values()):
            return None
        return ch

    def record(self, session: str, user_id: int, pack: Pack, amount: int, currency: str,
               payment_intent: str | None, until: datetime | None = None) -> bool:
        """A paid checkout; False if it was recorded already (it's handled once)."""
        if session in self.purchases:
            return False
        self.purchases[session] = {
            "user": user_id, "price": pack.price, "tokens": pack.tokens, "season": pack.season,
            "until": until.isoformat() if until else None, "amount": amount, "currency": currency,
            "payment_intent": payment_intent, "at": now_ts(), "status": "paid", "refunded": 0,
            "tokens_removed": 0}
        self.pending.pop(session, None)
        self.save()
        return True

    def by_payment(self, payment_intent: str) -> tuple[str, dict] | None:
        return next(((s, p) for s, p in self.purchases.items() if p.get("payment_intent") == payment_intent), None)

    def bought(self, user_id: int) -> list[tuple[str, dict]]:
        """Their purchases, newest first."""
        return sorted(((s, p) for s, p in self.purchases.items() if p["user"] == user_id),
                      key=lambda sp: sp[1]["at"], reverse=True)

    # --- refunds ------------------------------------------------------------------------
    def unused_tokens(self, user_id: int, balance: int) -> dict[str, int]:
        """{checkout id: tokens of that pack still unspent}. Tokens are counted as coming from
        the newest packs first (so older packs are the ones used up), any given by admins last."""
        left, out = balance, {}
        for s, p in self.bought(user_id):
            if p["season"] or p["status"] != "paid":
                continue
            take = min(left, p["tokens"] - p["tokens_removed"])
            out[s] = take
            left -= take
        return out

    def refund_quote(self, session: str, balance: int, now: datetime | None = None) -> tuple[int, int]:
        """(amount to give back in pence, tokens to take away) to refund only what wasn't used
        of this purchase. A pass: the share of its time still to run (tokens: 0)."""
        p = self.purchases[session]
        if p["status"] != "paid":
            return 0, 0
        left = max(0, p["amount"] - p["refunded"])  # part of it may have been refunded already
        if p["season"]:
            now = now or datetime.now(timezone.utc)
            until = datetime.fromisoformat(p["until"]) if p.get("until") else None
            start = datetime.fromtimestamp(p["at"], timezone.utc)
            if until is None or now >= until or until <= start:
                return 0, 0
            share = min(1.0, (until - now) / (until - start))
            return min(int(p["amount"] * share), left), 0
        unused = self.unused_tokens(p["user"], balance).get(session, 0)
        if not p["tokens"]:
            return 0, 0
        return min(p["amount"] * unused // p["tokens"], left), unused

    def owed_tokens(self, session: str, refunded: int, amount: int) -> int:
        """Tokens still to take away once ``refunded`` of the ``amount`` paid has gone back in
        all: that share of the pack, rounded down (in the member's favour), less those taken for
        earlier refunds of it."""
        p = self.purchases[session]
        due = p["tokens"] if refunded >= amount else p["tokens"] * refunded // amount
        return max(0, due - p["tokens_removed"])

    def settle(self, session: str, status: str, refunded: int, tokens_removed: int) -> None:
        """Note a refund or dispute. ``status``: "refunded" or "disputed" once it gives nothing
        more back, still "paid" after a refund of only part of it."""
        p = self.purchases[session]
        p["status"] = status
        p["refunded"] += refunded
        p["tokens_removed"] += tokens_removed
        self.save()

    # --- events -------------------------------------------------------------------------
    def seen(self, event_id: str) -> bool:
        return event_id in self.seen_events

    def mark_seen(self, event_id: str, created: int) -> None:
        self.seen_events.append(event_id)
        del self.seen_events[:-SEEN_EVENTS]
        self.events_since = max(self.events_since, created - 60)  # a little overlap; ids stop repeats
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "season_end": self.season_end.isoformat() if self.season_end else None,
            "season_manual": self.season_manual,
            "shop_message": self.shop_message,
            "channels": {str(u): c for u, c in sorted(self.channels.items())},
            "pending": self.pending, "purchases": self.purchases,
            "events_since": self.events_since, "seen_events": self.seen_events,
            "spot_limit": self.spot_limit, "notify": self.notify,
            "waitlist": {str(u): w for u, w in sorted(self.waitlist.items())},
            "announced_free": self.announced_free,
            "closing": {str(u): t for u, t in sorted(self.closing.items())},
            "left": {str(u): t for u, t in sorted(self.left.items())}}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # never leaves a half-written file behind


class StripeAPI:
    """The few Stripe calls the shop makes, as plain dicts. Blocking: run them in a thread."""

    APP = "basebot"  # in each checkout's metadata, to tell the bot's checkouts from others

    def __init__(self, key: str):
        import stripe  # only needed with a shop

        self.stripe, self.key = stripe, key

    def price(self, price_id: str) -> dict:
        return self.stripe.Price.retrieve(price_id, api_key=self.key, expand=["product"]).to_dict()

    def create_checkout(self, **params) -> dict:
        return self.stripe.checkout.Session.create(api_key=self.key, **params).to_dict()

    def checkout(self, session_id: str) -> dict:
        """The checkout; ``status`` "missing" if Stripe has none by that id (e.g. it was made
        with the test key and STRIPE_KEY is the live one now)."""
        try:
            return self.stripe.checkout.Session.retrieve(session_id, api_key=self.key).to_dict()
        except self.stripe.InvalidRequestError as e:
            if e.code != "resource_missing":
                raise
            return {"id": session_id, "status": "missing", "payment_status": "unpaid"}

    def completed_checkouts(self, since: int) -> list[dict]:
        found = self.stripe.checkout.Session.list(api_key=self.key, status="complete",
                                                  created={"gte": since}, limit=100)
        sessions = (s.to_dict() for s in found.auto_paging_iter())  # Stripe objects aren't dicts
        return [s for s in sessions if (s.get("metadata") or {}).get("app") == self.APP]

    def events(self, since: int) -> list[dict]:
        """Refunds and chargebacks since ``since``, oldest first."""
        found = self.stripe.Event.list(api_key=self.key, created={"gte": since}, limit=100,
                                       types=["charge.refunded", "charge.dispute.created"])
        return sorted((e.to_dict() for e in found.auto_paging_iter()), key=lambda e: e["created"])

    def refund(self, payment_intent: str, amount: int, metadata: dict) -> dict:
        return self.stripe.Refund.create(api_key=self.key, payment_intent=payment_intent, amount=amount,
                                         metadata=metadata).to_dict()
