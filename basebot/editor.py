"""The browser layout editor: ``web/editor_template.html`` with the building catalogue put in,
written to ``web/editor.html``. Host that one file anywhere static (GitHub Pages, Netlify, ...)
and set EDITOR_URL to it: scans then get an **Edit** button that opens the layout in it.

Each building type gets a picture: a cut-out of it from a real screenshot, from the synthetic
training sprites (``training/synth/sprites``: sprites.json and names.txt say which file is
which type), embedded in the page so it stays one file. Types without one are drawn as a
coloured square.

    python -m basebot.editor        # (re)writes web/editor.html
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .catalogue import CATALOGUE
from .checks import limit

TEMPLATE = Path("web/editor_template.html")
OUT = Path("web/editor.html")
TOKEN = "__CATALOGUE_JSON__"
SPRITES = Path("training/synth/sprites")
# Discord's Embedded App SDK, bundled (web/sdk: npm install && npm run build). Put into the page so
# it runs as a Discord Activity, which can't load scripts from a CDN.
SDK = Path("web/discord-sdk.js")
SDK_TOKEN = "/*__DISCORD_SDK__*/"
PICTURE_PX = 96  # the longer side of each embedded picture


def _names(path: Path) -> dict[str, str]:
    """names.txt: '12 x_bow (air mode)' -> {'12': 'x_bow'} (as training/synth/synth.py reads it)."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1].lower() == "skip":
            continue
        key = parts[1].lower()
        if key == "wall" or key in CATALOGUE:
            out[parts[0].rstrip(".:")] = key
    return out


def _data_url(rgba: np.ndarray, px: int) -> str | None:
    """Trimmed to what's opaque, the longer side ``px``, as a WebP data URL."""
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return None
    ys, xs = np.nonzero(rgba[:, :, 3] > 10)
    if not len(xs):
        return None
    rgba = rgba[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = rgba.shape[:2]
    scale = px / max(h, w)
    if scale < 1:
        rgba = cv2.resize(rgba, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".webp", rgba, [cv2.IMWRITE_WEBP_QUALITY, 85])  # keeps transparency
    return "data:image/webp;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def _rgba(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return img if img is not None and img.ndim == 3 and img.shape[2] == 4 else None


WALL_PICTURE = "cyber_walls_placed_001.png"  # a clean, whole wall block


def _wall_picture(folder: Path) -> np.ndarray | None:
    """WALL_PICTURE, else the cut-out most like a whole wall block: about as wide as it is
    tall (many are slivers of a wall in a row), then the biggest."""
    chosen = _rgba(folder / WALL_PICTURE)
    if chosen is not None:
        return chosen
    ranked = []
    for p in sorted(folder.glob("*.png")):
        rgba = _rgba(p)
        if rgba is None:
            continue
        ys, xs = np.nonzero(rgba[:, :, 3] > 10)
        if len(xs):
            w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
            ranked.append((abs(w / h - 1.15), -len(xs), p.name, rgba))
    return min(ranked, key=lambda r: r[:3])[3] if ranked else None


def pictures(sprite_dir: Path = SPRITES, px: int = PICTURE_PX) -> dict[str, str]:
    """{type: data URL}: per type its biggest (sharpest) cut-out. Empty without the sprites."""
    meta_path = sprite_dir / "sprites.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8")).get("sprites", {})
    best: dict[str, tuple[int, np.ndarray]] = {}
    for num, key in _names(sprite_dir / "names.txt").items():
        m = meta.get(num)
        rgba = _rgba(sprite_dir / m["file"]) if m else None
        if rgba is None:
            continue
        area = int((rgba[:, :, 3] > 10).sum())
        if area > best.get(key, (0, None))[0]:
            best[key] = (area, rgba)
    if "wall" not in best:  # walls have their own folder of cut-outs
        wall = _wall_picture(sprite_dir / "walls")
        if wall is not None:
            best["wall"] = (0, wall)
    out = {}
    for key, (_, rgba) in best.items():
        url = _data_url(rgba, px)
        if url:
            out[key] = url
    return out


def build_editor(template: Path = TEMPLATE, out: Path = OUT, sprite_dir: Path = SPRITES, sdk: Path = SDK) -> Path:
    html = template.read_text(encoding="utf-8")
    if html.count(TOKEN) != 1:
        raise ValueError(f"{template} must contain {TOKEN} exactly once")
    if SDK_TOKEN in html and sdk.exists():
        html = html.replace(SDK_TOKEN, sdk.read_text(encoding="utf-8"), 1)
    pics = pictures(sprite_dir)
    data = []
    for t in CATALOGUE.values():
        entry = {"key": t.key, "name": t.name, "size": t.size, "category": t.category, "max": limit(t.key)}
        if t.key in pics:
            entry["img"] = pics[t.key]
        data.append(entry)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(TOKEN, json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    return out


if __name__ == "__main__":
    path = build_editor()
    print(f"wrote {path} ({len(pictures())} of {len(CATALOGUE)} types have a picture)")
