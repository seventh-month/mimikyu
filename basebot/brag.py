"""The share card: a picture of a finished build to post in clan chat or anywhere else. The
in-game screenshot with a band under it: the base's name, how the build went, and where to
get Mimikyu (SHARE_URL, e.g. the shop server's invite).
"""
from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

from .looks import percent
from .render import BG, TEXT_DARK, TEXT_LIGHT

YELLOW = "#f2d35b"
CREAM = "#fff6de"
PINK = "#e8877d"
WIDTH = 1200


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _fit(d: ImageDraw.ImageDraw, text: str, size: int, room: int):
    """The biggest font up to ``size`` that fits ``text`` in ``room`` pixels."""
    while size > 12:
        f = _font(size)
        if d.textlength(text, font=f) <= room:
            return f
        size -= 2
    return _font(12)


def card_png(screenshot: bytes, title: str, minutes: float | None = None, on_target: int | None = None,
             pieces: int | None = None, url: str = "") -> bytes:
    """The share card (PNG) for a build: ``screenshot`` (PNG/JPG of the built base) on top."""
    shot = Image.open(io.BytesIO(screenshot)).convert("RGB")
    shot = shot.resize((WIDTH, max(1, round(shot.height * WIDTH / shot.width))))
    band = 190
    img = Image.new("RGB", (WIDTH, shot.height + band), BG)
    img.paste(shot, (0, 0))
    d = ImageDraw.Draw(img)
    top = shot.height
    d.rectangle((0, top, WIDTH, top + 8), fill=YELLOW)
    pad = 36
    name = title.strip() or "A copied base"
    d.text((pad, top + 28), name, fill=TEXT_LIGHT, font=_fit(d, name, 52, WIDTH - 2 * pad))
    bits = []
    if minutes is not None:
        bits.append(f"Copied in {max(1, round(minutes))} min")
    if on_target is not None and pieces:
        bits.append(f"{percent(on_target, pieces)}% on target")
    line = " · ".join(bits) or "Copied by Mimikyu"
    d.text((pad, top + 96), line, fill=YELLOW, font=_font(34))
    # the mark: a yellow pill with the name, bottom right, and where to find it
    mark = "Mimikyu"
    f = _font(30)
    w = d.textlength(mark, font=f)
    x1, y1 = WIDTH - pad, top + band - 28
    x0, y0 = x1 - w - 44, y1 - 52
    d.rounded_rectangle((x0, y0, x1, y1), radius=26, fill=YELLOW)
    d.ellipse((x0 + 14, y0 + 20, x0 + 24, y0 + 30), fill=PINK)  # a cheek
    d.text((x0 + 32, y0 + 9), mark, fill=TEXT_DARK, font=f)
    where = f"Copy any base: {url}" if url else "Copy any Clash of Clans base"
    d.text((pad, top + 146), where, fill=CREAM, font=_fit(d, where, 22, int(x0 - 2 * pad)))
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()
