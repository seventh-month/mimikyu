from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    discord_token: str
    dev_guild_id: int | None
    detector_model: Path | None
    corner_model: Path | None
    # Discord user IDs allowed to start auto-builds on the attached emulator. Empty: building off.
    build_user_ids: frozenset[int] = field(default_factory=frozenset)
    # Discord role IDs whose members may do the same (in a server; not in DMs).
    build_role_ids: frozenset[int] = field(default_factory=frozenset)
    adb_serial: str | None = None
    adb_path: str | None = None
    # Game accounts to build on, one emulator instance each: (name, ADB serial or "mumu:N").
    # Empty: the one emulator found automatically (or ADB_SERIAL).
    build_accounts: tuple[tuple[str, str], ...] = ()
    # Shown under the build progress message while it runs: a direct .gif link or a local file.
    build_gif: str | None = None
    # Discord user IDs who may use /whitelist (and build on every account).
    whitelist_admins: frozenset[int] = field(default_factory=frozenset)
    # Channel IDs the commands work in (threads in them too), in the servers they belong to.
    # Servers with none listed, and DMs: every channel.
    allowed_channel_ids: frozenset[int] = field(default_factory=frozenset)
    # Stripe shop: a restricted key, what each price gives, the channel the shop message is in, the
    # category customer channels go in, and who the welcome message says to ping.
    stripe_key: str | None = None
    stripe_prices: str = ""
    buy_channel_id: int | None = None
    shop_category: str = "Mimikyu"
    support_user_id: int | None = None
    support_role_id: int | None = None  # pinged for help instead of support_user_id, when set
    # The role the shop's waitlist gets (and that's pinged when a spot opens, with /spots notify role).
    waitlist_role_id: int | None = None
    # Clash of Clans API key (developer.clashofclans.com, for this PC's IP): the season pass
    # follows the ranked season.
    coc_api_token: str | None = None
    # Save and share a build's layout as soon as it's done (no Save & share button to press).
    auto_share: bool = True
    # Where web/editor.html is hosted (e.g. GitHub Pages): scans get an Edit button that opens
    # the blueprint there. Empty: no Edit button.
    editor_url: str = ""
    # The editor as a Discord Activity (opens inside Discord; Build it sends the base straight
    # back): the port the bot serves it on, for a tunnel that Activities > URL Mappings points at,
    # and the app's OAuth2 client secret (Developer Portal > OAuth2) for signing members in.
    activity_port: int | None = None
    discord_client_secret: str = ""
    # Who gets the bot's status DMs (an emulator going offline, and back): these user IDs only.
    status_dm_ids: frozenset[int] = field(default_factory=lambda: STATUS_DM_DEFAULT)
    # Servers where every member may use /bases (bot admins: any server).
    bases_guild_ids: frozenset[int] = field(default_factory=lambda: BASES_GUILD_DEFAULT)
    # Screenshot scans are free (a token is spent on Build it), and members without tokens get
    # this many free scans a day to try the bot. 0: scans cost a token, as before.
    free_scans_per_day: int = 3
    # A public channel in the shop's server where anyone may /scan (their free scans).
    try_channel_id: int | None = None
    # Where people can get the bot (e.g. the shop server's invite): on the share card.
    share_url: str = ""
    # The picture on the shop message: a link, or a file (default: samples/demo_render.png).
    shop_image: str = "samples/demo_render.png"
    # Tokens a member gets when someone they referred (/refer) makes their first purchase. 0: off.
    referral_tokens: int = 1
    # Discord tells the bot at once when a customer leaves the shop's server. Needs "Server Members
    # Intent" switched on in the Developer Portal first, or the bot can't log in. Off: it checks hourly.
    members_intent: bool = False
    # Days a build's debug pictures (out/builds/.../debug, ~100 MB a build) are kept. 0: for good.
    keep_debug_days: int = 14
    # No build starts with less free disk space than this many GB. 0: don't check.
    min_free_gb: int = 2


STATUS_DM_DEFAULT = frozenset({1369326130623942706})
BASES_GUILD_DEFAULT = frozenset({1481803172962897983})
WAITLIST_ROLE_DEFAULT = 1585371734410788994


def _ids(text: str) -> frozenset[int]:
    return frozenset(int(t) for t in text.replace(",", " ").split() if t.strip().isdigit())


def _one_id(text: str) -> int | None:
    ids = _ids(text)
    return next(iter(ids)) if ids else None


def _number(text: str, default: int) -> int:
    """A whole number of 0 or more from .env; ``default`` when empty."""
    text = text.strip()
    if not text:
        return default
    if not text.isdigit():
        raise SystemExit(f"expected a whole number of 0 or more in .env, not {text!r}")
    return int(text)


def _accounts(text: str) -> tuple[tuple[str, str], ...]:
    """``main=mumu:0, alt=127.0.0.1:16416`` -> (("main", "mumu:0"), ("alt", "127.0.0.1:16416"))."""
    out = []
    for item in text.replace(";", ",").split(","):
        if "=" not in item:
            continue
        name, serial = (t.strip() for t in item.split("=", 1))
        if not name or not serial:
            continue
        if any(name == n for n, _ in out):
            raise SystemExit(f"BUILD_ACCOUNTS: the name {name!r} is used twice")
        out.append((name, serial))
    return tuple(out)


def load_config() -> Config:
    load_dotenv()
    guild = os.getenv("DEV_GUILD_ID", "").strip()
    model = os.getenv("DETECTOR_MODEL", "").strip()
    corners = os.getenv("CORNER_MODEL", "").strip()
    return Config(
        discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
        dev_guild_id=int(guild) if guild else None,
        detector_model=Path(model) if model else None,
        corner_model=Path(corners) if corners else None,
        build_user_ids=_ids(os.getenv("BUILD_USER_IDS", "")),
        build_role_ids=_ids(os.getenv("BUILD_ROLE_IDS", "")),
        adb_serial=os.getenv("ADB_SERIAL", "").strip() or None,
        adb_path=os.getenv("ADB_PATH", "").strip() or None,
        build_accounts=_accounts(os.getenv("BUILD_ACCOUNTS", "")),
        build_gif=os.getenv("BUILD_GIF", "").strip() or None,
        whitelist_admins=_ids(os.getenv("WHITELIST_ADMINS", "")),
        allowed_channel_ids=_ids(os.getenv("ALLOWED_CHANNEL_IDS", "")),
        stripe_key=os.getenv("STRIPE_KEY", "").strip() or None,
        stripe_prices=os.getenv("STRIPE_PRICES", "").strip(),
        buy_channel_id=_one_id(os.getenv("BUY_CHANNEL_ID", "")),
        shop_category=os.getenv("SHOP_CATEGORY", "").strip() or "Mimikyu",
        support_user_id=_one_id(os.getenv("SUPPORT_USER_ID", "")),
        support_role_id=_one_id(os.getenv("SUPPORT_ROLE_ID", "")),
        waitlist_role_id=_one_id(os.getenv("WAITLIST_ROLE_ID", "")) or WAITLIST_ROLE_DEFAULT,
        coc_api_token=os.getenv("COC_API_TOKEN", "").strip() or None,
        auto_share=os.getenv("AUTO_SHARE", "on").strip().lower() not in ("0", "off", "no", "false"),
        editor_url=os.getenv("EDITOR_URL", "").strip(),
        activity_port=int(os.getenv("ACTIVITY_PORT", "").strip()) if os.getenv("ACTIVITY_PORT", "").strip().isdigit() else None,
        discord_client_secret=os.getenv("DISCORD_CLIENT_SECRET", "").strip(),
        status_dm_ids=_ids(os.getenv("STATUS_DM_IDS", "")) or STATUS_DM_DEFAULT,
        bases_guild_ids=_ids(os.getenv("BASES_GUILD_IDS", "")) or BASES_GUILD_DEFAULT,
        free_scans_per_day=_number(os.getenv("FREE_SCANS_PER_DAY", ""), 3),
        try_channel_id=_one_id(os.getenv("TRY_CHANNEL_ID", "")),
        share_url=os.getenv("SHARE_URL", "").strip(),
        shop_image=os.getenv("SHOP_IMAGE", "").strip() or "samples/demo_render.png",
        referral_tokens=_number(os.getenv("REFERRAL_TOKENS", ""), 1),
        members_intent=os.getenv("MEMBERS_INTENT", "").strip().lower() in ("1", "on", "yes", "true"),
        keep_debug_days=_number(os.getenv("KEEP_DEBUG_DAYS", ""), 14),
        min_free_gb=_number(os.getenv("MIN_FREE_GB", ""), 2),
    )
