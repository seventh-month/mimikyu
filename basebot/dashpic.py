"""The dashboard's last 30 days as a picture, for the message ``/dashboard`` sends.

Discord shows an attached web page as its code, never as a page, so the numbers and charts are
drawn here too (same period, colours and wording as web/dashboard_template.html).
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

BG, PANEL, BORDER, GRID = "#17120f", "#211a16", "#3e3229", "#342a23"
TEXT, MUTED, ACCENT = "#f5ecd6", "#b3a58c", "#f2d35b"
W, PAD, GAP = 1400, 32, 16
ROWS = 8  # most members and commands listed
PLAIN = ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
BOLD = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
# for what the main font lacks: names are full of other alphabets, symbols and emoji
SPARE = ("msyh.ttc", "malgun.ttf", "seguisym.ttf", "seguiemj.ttf", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf")


@lru_cache(maxsize=None)
def _fonts(size: int, bold: bool) -> tuple:
    def load(names):
        for name in names:
            try:
                yield ImageFont.truetype(name, size)
            except OSError:
                continue
    main = next(load(BOLD if bold else PLAIN), None) or ImageFont.load_default(size=size)
    return (main, *load(SPARE))


@lru_cache(maxsize=4096)
def _font_for(ch: str, size: int, bold: bool):
    """The first font that has ``ch``, or None when none does."""
    def drawn(font, c):
        mask = font.getmask(c)
        return mask.size, bytes(mask)
    for font in _fonts(size, bold):
        if ch.isspace() or drawn(font, ch) != drawn(font, "\uffff"):
            return font
    return None


def _runs(text: str, size: int, bold: bool) -> list[tuple[str, object]]:
    """``text`` cut where the font changes; characters no font has are left out."""
    runs: list[tuple[str, object]] = []
    for ch in text:
        font = _font_for(ch, size, bold) if ch.isprintable() else None
        if font is None:
            continue
        if runs and runs[-1][1] is font:
            runs[-1] = (runs[-1][0] + ch, font)
        else:
            runs.append((ch, font))
    return runs


def _width(text: str, size: int, bold: bool = False) -> float:
    return sum(font.getlength(t) for t, font in _runs(text, size, bold))


def _fit(text: str, size: int, room: float) -> str:
    if _width(text, size) <= room:
        return text
    while text and _width(text + "…", size) > room:
        text = text[:-1]
    return text.rstrip() + "…"


def _text(d: ImageDraw.ImageDraw, x: float, y: float, text: str, size: int, fill: str = TEXT,
          bold: bool = False, align: str = "left") -> None:
    """One line of text on the baseline ``y``."""
    if align != "left":
        x -= _width(text, size, bold) / (2 if align == "middle" else 1)
    for t, font in _runs(text, size, bold):
        d.text((x, y), t, font=font, fill=fill, anchor="ls")
        x += font.getlength(t)


def _day(at: float | datetime) -> str:
    t = at if isinstance(at, datetime) else datetime.fromtimestamp(at)
    return f"{t.day} {t:%b}"


def start(now: float, days: int) -> datetime:
    """The period's first midnight: whole days, today included (as on the page)."""
    return datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days - 1)


def _card(d, x, y, w, h, title="", note="") -> None:
    d.rounded_rectangle((x, y, x + w, y + h), 12, fill=PANEL, outline=BORDER, width=2)
    if title:
        _text(d, x + 20, y + 36, title, 22, bold=True)
        _text(d, x + 20, y + 62, _fit(note, 17, w - 40), 17, MUTED)


def _columns(d, x, y, w, h, title, note, events, first: datetime, days: int) -> None:
    _card(d, x, y, w, h, title, note)
    counts = [0] * days
    for e in events:
        counts[min(days - 1, max(0, (datetime.fromtimestamp(e["at"]).date() - first.date()).days))] += 1
    top = max(counts)
    if not top:
        _text(d, x + 20, y + 110, "Nothing in this period.", 18, MUTED)
        return
    unit = next((u for u in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if top / u <= 4), top)
    high = -(-top // unit) * unit
    left, right, base, ceil = x + 56, x + w - 20, y + h - 42, y + 100
    for n in range(0, high + 1, unit):
        at = base - (base - ceil) * n / high
        d.line((left, at, right, at), fill=GRID if n else BORDER, width=2)
        _text(d, left - 10, at + 6, f"{n:,}", 16, MUTED, align="right")
    slot = (right - left) / days
    peak = counts.index(top)
    for i, n in enumerate(counts):
        if n:
            tip, at = base - (base - ceil) * n / high, left + slot * i
            d.rounded_rectangle((at + 1, tip, at + slot - 2, base), min(4, (base - tip) / 2), fill=ACCENT,
                                corners=(True, True, False, False))
            if i == peak:
                _text(d, at + slot / 2, tip - 7, f"{n:,}", 16, TEXT, align="middle")
    _text(d, left, y + h - 16, _day(first), 16, MUTED)
    _text(d, right, y + h - 16, _day(first + timedelta(days=days - 1)), 16, MUTED, align="right")


def png(data: dict, days: int = 30) -> bytes:
    """``dashboard.gather``'s numbers as a PNG."""
    first = start(data["made"], days)
    now = {k: [e for e in data[k] if e["at"] >= first.timestamp()]
           for k in ("scans", "builds", "shares", "cards", "commands")}
    counted = f"Counted since {_day(data['since'])}" if data["since"] is not None else "Counted from now on"

    people: dict[str, dict] = {}
    for key in ("shares", "scans", "cards", "commands"):
        for e in now[key]:
            if e["user"]:
                m = people.setdefault(e["user"], {"shares": 0, "scans": 0, "cards": 0, "commands": 0, "last": 0})
                m[key] += 1
                m["last"] = max(m["last"], e["at"])
    members = sorted(people.items(), key=lambda p: (-p[1]["shares"], -p[1]["scans"], -p[1]["last"]))
    used: dict[str, int] = {}
    for c in now["commands"]:
        used[c["name_of"]] = used.get(c["name_of"], 0) + 1
    commands = sorted(used.items(), key=lambda c: -c[1])

    tile_h, chart_h = 128, 300
    rows = max(1, min(ROWS, max(len(members), len(commands))))
    list_h = 116 + rows * 34 + (26 if max(len(members), len(commands)) > ROWS else 0)
    h = PAD + 72 + tile_h + GAP + chart_h + GAP + list_h + PAD
    img = Image.new("RGB", (W, h), BG)
    d = ImageDraw.Draw(img)
    _text(d, PAD, PAD + 32, f"Usage and sharing: last {days} days", 32, bold=True)
    made = datetime.fromtimestamp(data["made"])
    _text(d, W - PAD, PAD + 32, f"As of {_day(made)} {made:%Y, %H:%M}", 18, MUTED, align="right")

    y = PAD + 72
    good, pieces = (sum(b[k] or 0 for b in now["builds"]) for k in ("on_target", "pieces"))
    failed = sum(not s["ok"] for s in now["scans"])
    stopped = sum(t >= first.timestamp() for t in data["stopped"])
    tiles = [("Scans", f"{len(now['scans']):,}", f"{failed:,} failed" if now["scans"] else ""),
             ("Builds finished", f"{len(now['builds']):,}", f"{stopped:,} stopped early" if stopped else ""),
             ("Bases shared", f"{len(now['shares']):,}", f"{len(now['cards']):,} share cards"),
             ("Active members", f"{len(people):,}", ""),
             ("Pieces on target", f"{100 * good / pieces:.1f}%" if pieces else "–", f"of {pieces:,}" if pieces else ""),
             ("Bases in the library", f"{data['bases']:,}", "right now")]
    w = (W - 2 * PAD - 5 * GAP) / 6
    for i, (name, value, note) in enumerate(tiles):
        x = PAD + i * (w + GAP)
        _card(d, x, y, w, tile_h)
        _text(d, x + 18, y + 32, name, 18, MUTED)
        _text(d, x + 18, y + 78, value, 38, bold=True)
        _text(d, x + 18, y + 108, note, 16, MUTED)

    y += tile_h + GAP
    w = (W - 2 * PAD - 2 * GAP) / 3
    for i, (title, note, key) in enumerate((("Scans", counted, "scans"),
                                            ("Builds finished", "Every account, trial runs too", "builds"),
                                            ("Bases shared", "Saved in the game, with a link", "shares"))):
        _columns(d, PAD + i * (w + GAP), y, w, chart_h, title, note, now[key], first, days)

    y += chart_h + GAP
    w = (W - 2 * PAD - GAP) / 2
    _card(d, PAD, y, w, list_h, "Members", "Most bases shared first")
    ends = [PAD + w - 20 - k for k in (270, 180, 90, 0)]
    if members:
        for end, head in zip(ends, ("Shared", "Scans", "Cards", "Last seen")):
            _text(d, end, y + 62, head, 16, MUTED, align="right")
    for i, (uid, m) in enumerate(members[:ROWS]):
        at = y + 102 + i * 34
        _text(d, PAD + 20, at, _fit(data["names"].get(uid) or f"Member …{uid[-4:]}", 19, w - 390), 19)
        for end, value in zip(ends, (f"{m['shares']:,}", f"{m['scans']:,}", f"{m['cards']:,}", _day(m["last"]))):
            _text(d, end, at, value, 19, align="right")

    x = PAD + w + GAP
    _card(d, x, y, w, list_h, "Commands used", counted)
    for i, (name, n) in enumerate(commands[:ROWS]):
        at = y + 102 + i * 34
        _text(d, x + 20, at, _fit(f"/{name}", 19, 190), 19)
        d.rounded_rectangle((x + 220, at - 14, x + 220 + max(4, (w - 310) * n / commands[0][1]), at + 1), 4, fill=ACCENT)
        _text(d, x + w - 20, at, f"{n:,}", 19, align="right")
    for left, found in ((PAD, members), (x, commands)):
        if not found:
            _text(d, left + 20, y + 102, "Nothing in this period.", 18, MUTED)
        elif len(found) > ROWS:
            _text(d, left + 20, y + 102 + ROWS * 34, f"and {len(found) - ROWS} more", 16, MUTED)
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()
