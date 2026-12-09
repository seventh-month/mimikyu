"""Update announcements: where the bot posts news about itself in each server it's in.

Each server can pick a channel with ``/updates channel`` or turn updates off with
``/updates off``; the choice is kept in a JSON file. A server that hasn't chosen gets them in
its ALLOWED_CHANNEL_IDS channel (where people already use the bot), else in its system channel
(where Discord posts welcome messages), and is skipped if the bot can't post in either.
``/announce`` (whitelist admins) sends one to every server.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_PATH = Path("data/update_channels.json")
OFF = 0  # stored instead of a channel id: this server wants no updates


class UpdateChannels:
    """Server id -> the channel id it picked for updates, or OFF. Saved to ``path`` after every
    change (``path=None``: kept in memory only)."""

    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self.choices: dict[int, int] = {}
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.choices = {int(g): int(c) for g, c in raw.get("servers", {}).items()}
            except (ValueError, TypeError, AttributeError) as e:
                raise SystemExit(f"{self.path} is broken ({e}); fix or delete it") from e

    def get(self, guild_id: int) -> int | None:
        """The server's choice: a channel id, OFF, or None if it hasn't chosen."""
        return self.choices.get(guild_id)

    def set(self, guild_id: int, channel_id: int) -> None:
        self.choices[guild_id] = channel_id
        self._save()

    def turn_off(self, guild_id: int) -> None:
        self.set(guild_id, OFF)

    def reset(self, guild_id: int) -> None:
        """Back to the default channel (forget the choice)."""
        if self.choices.pop(guild_id, None) is not None:
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"servers": {str(g): c for g, c in sorted(self.choices.items())}}, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.path)  # never leaves a half-written file behind


def can_post(channel, me) -> bool:
    """Can the bot (``me``: its member in that server) post an update card in ``channel``?"""
    if channel is None or me is None or not hasattr(channel, "permissions_for"):
        return False
    p = channel.permissions_for(me)
    return bool(p.view_channel and p.send_messages and p.embed_links)


def pick_channel(guild, choice: int | None, allowed_ids: set[int]) -> tuple[object | None, str]:
    """(channel to post updates in, how it was chosen) for one server, or (None, why not).
    ``choice``: the server's own pick (a channel id, OFF, or None); ``allowed_ids``: its
    ALLOWED_CHANNEL_IDS channels."""
    me = getattr(guild, "me", None)
    if choice == OFF:
        return None, "turned off"
    if choice is not None:
        ch = guild.get_channel(choice)
        if can_post(ch, me):
            return ch, "chosen"
        return None, "can't post in its chosen channel" if ch is not None else "its chosen channel is gone"
    for cid in sorted(allowed_ids):
        ch = guild.get_channel(cid)
        if can_post(ch, me):
            return ch, "bot channel"
    ch = getattr(guild, "system_channel", None)
    if can_post(ch, me):
        return ch, "system channel"
    return None, "no channel it can post in"
