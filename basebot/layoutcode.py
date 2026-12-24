"""Share codes: a whole layout in one short string, for the browser editor (web/) and
``/build code:``.

``"BB1." + base64url_nopad(deflate_raw(utf8(text)))``. ``text`` is the title (no newlines),
then one line per type: ``type:`` and two characters a piece, x then y, each
``ALPHABET[tile]``. E.g. ``"My base\\nwall:AAAB\\ncannon:KK"``. The editor (JavaScript,
CompressionStream("deflate-raw")) reads and writes exactly this.
"""

from __future__ import annotations

import base64
import re
import zlib

from .catalogue import GRID_SIZE
from .layout import MAX_PIECES, Building, Layout

PREFIX = "BB1."
CODE = re.compile(re.escape(PREFIX) + r"([A-Za-z0-9_-]*)")
MAX_TEXT = 64 * 1024  # bytes a code may unpack to: a full base is ~1.5 KB, and a tiny code can hold gigabytes
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqr"  # one character per tile, 0..43
assert len(ALPHABET) == GRID_SIZE


TOO_MANY = "That's more pieces than a village holds."


class BadCode(ValueError):
    pass


def encode(layout: Layout) -> str:
    by_type: dict[str, list[str]] = {}
    for b in layout.buildings:
        if not (0 <= b.x < GRID_SIZE and 0 <= b.y < GRID_SIZE):
            continue  # can't be written; the layout check reports these
        by_type.setdefault(b.type, []).append(ALPHABET[b.x] + ALPHABET[b.y])
    title = " ".join((layout.title or "").split())
    text = "\n".join([title] + [f"{t}:{''.join(p)}" for t, p in by_type.items()])
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    raw = c.compress(text.encode("utf-8")) + c.flush()
    return PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(code: str) -> Layout:
    """The layout in ``code``: the code itself, or anything with it inside (the whole editor link,
    or the code in backticks or quotes, as phones copy it)."""
    m = CODE.search("".join(code.split()))
    if m is None:
        raise BadCode("That isn't a layout code (they start with BB1.). In the editor, press **Copy code** and "
                      "paste all of it.")
    body = m.group(1)
    damaged = "That layout code is damaged (copied only part of it?). Press **Copy code** in the editor again."
    try:
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        unpack = zlib.decompressobj(-15)
        data = unpack.decompress(raw, MAX_TEXT)
        if not unpack.eof and len(data) >= MAX_TEXT:
            raise BadCode(TOO_MANY)
        if not unpack.eof:
            raise BadCode(damaged)
        text = data.decode("utf-8")
    except BadCode:
        raise
    except (ValueError, zlib.error) as e:
        raise BadCode(damaged) from e
    title, *lines = text.split("\n")
    buildings = []
    for line in lines:
        if not line.strip():
            continue
        t, _, spots = line.partition(":")
        if not t or len(spots) % 2:
            raise BadCode(damaged)
        if len(buildings) + len(spots) // 2 > MAX_PIECES:
            raise BadCode(TOO_MANY)
        for i in range(0, len(spots), 2):
            try:
                x, y = ALPHABET.index(spots[i]), ALPHABET.index(spots[i + 1])
            except ValueError as e:
                raise BadCode(damaged) from e
            buildings.append(Building(t.strip(), x, y))
    return Layout(buildings=buildings, title=title)


def editor_link(base_url: str, layout: Layout) -> str:
    """The editor opened on ``layout``: its code goes after ``#`` (never sent to the host)."""
    return base_url.split("#")[0] + "#" + encode(layout)
