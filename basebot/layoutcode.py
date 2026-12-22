"""Share codes: a whole layout in one short string, for the browser editor (web/) and
``/build code:``.

``"BB1." + base64url_nopad(deflate_raw(utf8(text)))``. ``text`` is the title (no newlines),
then one line per type: ``type:`` and two characters a piece, x then y, each
``ALPHABET[tile]``. E.g. ``"My base\\nwall:AAAB\\ncannon:KK"``. The editor (JavaScript,
CompressionStream("deflate-raw")) reads and writes exactly this.
"""

from __future__ import annotations

import base64
import zlib

from .catalogue import GRID_SIZE
from .layout import Building, Layout

PREFIX = "BB1."
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqr"  # one character per tile, 0..43
assert len(ALPHABET) == GRID_SIZE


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
    code = "".join(code.split())
    if "#" in code:  # a whole editor link pasted
        code = code.rsplit("#", 1)[1]
    if not code.startswith(PREFIX):
        raise BadCode("that isn't a layout code (they start with BB1.)")
    body = code[len(PREFIX):]
    try:
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        text = zlib.decompress(raw, -15).decode("utf-8")
    except (ValueError, zlib.error, UnicodeDecodeError) as e:
        raise BadCode("that layout code is damaged (copied only part of it?)") from e
    title, *lines = text.split("\n")
    buildings = []
    for line in lines:
        if not line.strip():
            continue
        t, _, spots = line.partition(":")
        if not t or len(spots) % 2:
            raise BadCode("that layout code is damaged")
        for i in range(0, len(spots), 2):
            try:
                x, y = ALPHABET.index(spots[i]), ALPHABET.index(spots[i + 1])
            except ValueError as e:
                raise BadCode("that layout code is damaged") from e
            buildings.append(Building(t.strip(), x, y))
    return Layout(buildings=buildings, title=title)


def editor_link(base_url: str, layout: Layout) -> str:
    """The editor opened on ``layout``: its code goes after ``#`` (never sent to the host)."""
    return base_url.split("#")[0] + "#" + encode(layout)
