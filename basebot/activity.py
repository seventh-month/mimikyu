"""The layout editor as a Discord Activity: the bot serves ``web/editor.html`` itself and the
page talks to it, so members edit a scan and build it without leaving Discord (no links,
codes or files).

How it fits together:

* **Edit** under a scan keeps the scan's layout for that member (``EditSession``) and opens
  the Activity in Discord (an interaction response of type LAUNCH_ACTIVITY).
* Discord loads the page through its proxy from the URL mapped in the Developer Portal
  (Activities > URL Mappings: ``/`` -> the public address of this server, e.g. a tunnel).
* The page signs in with Discord (``POST /api/token`` swaps the SDK's code for a token, with
  the app's client secret), fetches the layout (``GET /api/session``) and sends the edited
  base back (``POST /api/build``). Every ``/api`` call carries the member's Discord token; the
  server asks Discord whose it is, so nobody can build as someone else.

Building goes through the same checks, tokens and queue as **Build it** (see bot.py).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from aiohttp import ClientSession, ClientTimeout, web

from .layout import Layout

log = logging.getLogger(__name__)

DISCORD_API = "https://discord.com/api/v10"
SESSION_SECONDS = 6 * 3600  # as long as a scan's buttons work
TOKEN_CACHE_SECONDS = 600  # how long "this token is user X" is trusted before asking Discord again
MAX_BODY = 512 * 1024  # a full base is ~40 KB of JSON
MAX_PIECES = 1500  # a full TH19 base is ~450


@dataclass
class EditSession:
    """A scan a member pressed Edit on: what the editor opens, and where a build of it goes."""
    user_id: int
    layout: Layout
    title: str = ""
    channel_id: int | None = None
    guild_id: int | None = None
    ticket: object = None  # the scan's token (tokens.Ticket), which covers one build
    created: float = field(default_factory=time.time)

    @property
    def expired(self) -> bool:
        return time.time() - self.created > SESSION_SECONDS


# (user id) -> what the page gets from GET /api/session
SessionFn = Callable[[int], Awaitable[dict]]
# (user id, layout, title) -> (started, messages for the member)
BuildFn = Callable[[int, Layout, str], Awaitable[tuple[bool, list[str]]]]


class ActivityServer:
    def __init__(self, client_id: Callable[[], int | str | None], client_secret: str, on_session: SessionFn,
                 on_build: BuildFn, page: Path = Path("web/editor.html"), host: str = "127.0.0.1",
                 port: int = 8080, whoami: Callable[[str], Awaitable[int | None]] | None = None):
        self.client_id, self.client_secret = client_id, client_secret
        self.on_session, self.on_build = on_session, on_build
        self.page, self.host, self.port = Path(page), host, port
        self._whoami = whoami  # tests stand in for Discord here
        self._tokens: dict[str, tuple[int, float]] = {}
        self._http: ClientSession | None = None
        self._runner: web.AppRunner | None = None
        self.app = web.Application(client_max_size=MAX_BODY)
        self.app.add_routes([
            web.get("/", self.index),
            web.get("/privacy", self.legal),  # linked from the Developer Portal for verification
            web.get("/terms", self.legal),
            web.get("/api/config", self.config),
            web.post("/api/token", self.token),
            web.get("/api/session", self.session),
            web.post("/api/build", self.build),
        ])

    # ---- running ---------------------------------------------------------
    async def start(self) -> None:
        self._http = ClientSession(timeout=ClientTimeout(total=15))
        self._runner = web.AppRunner(self.app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()
        log.info("editor Activity served on http://%s:%s", self.host, self.port)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
        if self._http is not None:
            await self._http.close()

    # ---- who's asking ------------------------------------------------------
    async def whoami(self, token: str) -> int | None:
        """The Discord user a token belongs to (asked of Discord, then remembered a while)."""
        known = self._tokens.get(token)
        if known and time.time() - known[1] < TOKEN_CACHE_SECONDS:
            return known[0]
        if self._whoami is not None:
            uid = await self._whoami(token)
        else:
            async with self._http.get(f"{DISCORD_API}/users/@me",
                                      headers={"Authorization": f"Bearer {token}"}) as r:
                uid = int((await r.json())["id"]) if r.status == 200 else None
        if uid is not None:
            if len(self._tokens) > 5000:
                self._tokens.clear()
            self._tokens[token] = (uid, time.time())
        return uid

    async def user(self, request: web.Request) -> int:
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or len(auth) < 12:
            raise web.HTTPUnauthorized(text='{"error": "not signed in"}', content_type="application/json")
        uid = await self.whoami(auth[7:].strip())
        if uid is None:
            raise web.HTTPUnauthorized(text='{"error": "Discord didn\'t recognise you: reopen the editor"}',
                                       content_type="application/json")
        return uid

    # ---- routes ----------------------------------------------------------
    async def index(self, request: web.Request) -> web.StreamResponse:
        if not self.page.exists():
            return web.Response(status=503, text="The editor page isn't built yet: python -m basebot.editor")
        return web.FileResponse(self.page, headers={"Cache-Control": "no-cache"})

    async def legal(self, request: web.Request) -> web.StreamResponse:
        """The privacy policy or terms of service, kept next to the editor page."""
        page = self.page.parent / f"{request.path.strip('/')}.html"
        if not page.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(page, headers={"Cache-Control": "no-cache"})

    async def config(self, request: web.Request) -> web.Response:
        cid = self.client_id()
        if not cid:
            return web.json_response({"error": "the bot isn't connected to Discord yet"}, status=503)
        return web.json_response({"client_id": str(cid)})

    async def token(self, request: web.Request) -> web.Response:
        """The SDK's authorize code -> an access token (needs the app's client secret)."""
        try:
            code = str((await request.json())["code"])
        except (ValueError, KeyError, TypeError):
            return web.json_response({"error": "no code"}, status=400)
        form = {"client_id": str(self.client_id()), "client_secret": self.client_secret,
                "grant_type": "authorization_code", "code": code}
        async with self._http.post(f"{DISCORD_API}/oauth2/token", data=form) as r:
            body = await r.json(content_type=None)
            if r.status != 200 or "access_token" not in body:
                log.warning("Discord refused the editor's sign-in: %s %s", r.status, body)
                return web.json_response({"error": "Discord refused the sign-in"}, status=502)
        return web.json_response({"access_token": body["access_token"]})

    async def session(self, request: web.Request) -> web.Response:
        return web.json_response(await self.on_session(await self.user(request)))

    async def build(self, request: web.Request) -> web.Response:
        uid = await self.user(request)
        try:
            data = await request.json()
            layout = Layout.from_dict({"title": data.get("title") or "", "buildings": data["buildings"]})
        except (ValueError, KeyError, TypeError, AttributeError):
            return web.json_response({"ok": False, "messages": ["That layout couldn't be read."]}, status=400)
        if not layout.buildings:
            return web.json_response({"ok": False, "messages": ["The layout is empty."]})
        if len(layout.buildings) > MAX_PIECES:
            return web.json_response({"ok": False, "messages": ["That's more pieces than a village holds."]})
        ok, messages = await self.on_build(uid, layout, " ".join(str(data.get("title") or "").split())[:80])
        return web.json_response({"ok": ok, "messages": messages})
