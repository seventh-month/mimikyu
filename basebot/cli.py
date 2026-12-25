"""Command-line tools for working on the pipeline without Discord.

    python -m basebot.cli scan <screenshot-or-video> [--out out/] [--model best.pt]
    python -m basebot.cli render <layout.json> [--out out/render.png]
    python -m basebot.cli frames <video> <dir> [--every 1.0]   # dump frames for labelling
    python -m basebot.cli replay [--link URL | --number 1] [--log attack|defense] [--ranked] [--serial ...]
                                                                # screenshot a replay's base
    python -m basebot.cli generate [--seed N] [--style saved|rings] [--no-learn] [--out out/]
                                                                # make a new base on its own
    python -m basebot.cli autobuild calibrate                   # collect tray icons from the device
    python -m basebot.cli autobuild label 1 town_hall 2 wall    # label collected icons
    python -m basebot.cli autobuild build <layout.json> [--dry-run screenshot.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .layout import Layout
from .pipeline import Scanner
from .render import render_layout


def cmd_replay(args) -> None:
    from .device import Device
    from .replay import capture_replay_link

    device = Device(args.serial, args.adb)
    frame = capture_replay_link(device, args.link)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"wrote {out}: scan it with `python -m basebot.cli scan {out}`")


def cmd_scan(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = Scanner.default(args.model, args.corners).scan(args.path, title=Path(args.path).stem)
    stem = Path(args.path).stem
    (out / f"{stem}_overlay.png").write_bytes(result.overlay_png())
    render_layout(result.layout).save(out / f"{stem}_render.png")
    result.layout.save(out / f"{stem}.json")
    counts: dict[str, int] = {}
    for b in result.layout.buildings:
        counts[b.type] = counts.get(b.type, 0) + 1
    g = result.grid
    fmt = lambda p: f"({p[0]:.0f}, {p[1]:.0f})"  # noqa: E731
    print(f"grid corners: top={fmt(g.top)} right={fmt(g.right)} bottom={fmt(g.bottom)} left={fmt(g.left)}")
    print("detected:", ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())) or "nothing")
    for n in result.notes:
        print("note:", n)
    print(f"wrote {out / (stem + '_overlay.png')}, {out / (stem + '_render.png')}, {out / (stem + '.json')}")


def cmd_render(args) -> None:
    layout = Layout.load(args.layout)
    out = Path(args.out or Path(args.layout).with_suffix(".png"))
    render_layout(layout).save(out)
    print(f"wrote {out}")


def cmd_frames(args) -> None:
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * args.every)))
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(out / f"{Path(args.video).stem}_{i:06d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    print(f"saved {saved} frames to {out}")


def _screen(args):
    if getattr(args, "dry_run", None):
        from .device import ImageDevice

        return ImageDevice(args.dry_run)
    from .device import Device

    return Device(args.serial, args.adb)


GRID_FILE = Path("data/autobuild_grid.json")
GRID_FRAME = Path("data/autobuild_grid.png")  # the empty layout the saved grid was measured on


def _build_grid(frame, tray_top: int, corners=None, save: bool = True):
    """The village grid on the edit-mode screen.

    On an empty layout the checkerboard lawn gives it exactly; it is then saved together with
    the screenshot. When the lawn is covered (resuming a build), the saved grid is moved by
    however far the camera has moved since, found by lining up the scenery around the village.
    """
    import json

    import cv2 as _cv2

    from .autobuild import camera_shift, shifted
    from .grid import GridNotFound, VillageGrid, checker_grid

    h, w = frame.shape[:2]
    try:
        grid = checker_grid(frame, tray_top)
        if save:
            GRID_FILE.parent.mkdir(parents=True, exist_ok=True)
            GRID_FILE.write_text(json.dumps({"screen": [w, h], "top": grid.top, "right": grid.right,
                                             "bottom": grid.bottom, "left": grid.left}, indent=2))
            _cv2.imwrite(str(GRID_FRAME), frame)
        return grid
    except GridNotFound as e:
        reason = e
    if GRID_FILE.exists() and GRID_FRAME.exists():
        saved = json.loads(GRID_FILE.read_text())
        ref = _cv2.imread(str(GRID_FRAME))
        if saved.get("screen") == [w, h] and ref is not None and ref.shape == frame.shape:
            grid = VillageGrid(*(tuple(saved[k]) for k in ("top", "right", "bottom", "left")))
            shift = camera_shift(ref, frame, grid, tray_top)
            if shift is None:
                raise SystemExit("the lawn is covered and the camera can't be lined up with the saved grid; "
                                 "clear the layout (Remove All) and start again")
            print(f"lawn covered ({reason}): using the saved grid, camera moved by ({shift[0]:.0f}, {shift[1]:.0f}) px")
            return shifted(grid, *shift)
    return Scanner.default(None, corners).find_grid(frame)


def cmd_calibrate(args) -> None:
    import cv2 as _cv2

    from .autobuild import collect_icons, contact_sheet
    from .tray import UNLABELLED, IconLibrary

    from .tray import find_tray

    lib = IconLibrary(Path(args.icons))
    screen = _screen(args)
    frame = screen.screenshot()
    tray = find_tray(frame)
    grid = _build_grid(frame, tray.top)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    _cv2.imwrite(str(Path(args.out) / "autobuild_grid.png"), grid.draw(frame, every=4))
    collect_icons(screen, lib)
    pending = sorted((Path(args.icons) / UNLABELLED).glob("card_*.png"))
    if not pending:
        print("every tray icon is already labelled")
        return
    sheet = Path(args.out) / "tray_cards.png"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    _cv2.imwrite(str(sheet), contact_sheet(pending))
    import csv

    sheet_csv = Path(args.icons) / "labels.csv"
    filled: dict[int, str] = {}  # keep labels already typed in from an earlier calibrate
    if sheet_csv.exists():
        with sheet_csv.open(newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("number") or "").strip().isdigit():
                    filled[int(row["number"])] = (row.get("label") or "").strip()
    with sheet_csv.open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["number", "label"])
        for p in pending:
            n = int(p.stem.split("_")[-1])
            wr.writerow([n, filled.get(n, "")])
    print(f"{len(pending)} icons need a label. Look at {sheet}, fill in the label column of {sheet_csv}, then run:")
    print(f"  python -m basebot.cli autobuild label --csv {sheet_csv}")
    print("Labels are the building keys in basebot/catalogue.py; _ignore for traps and decorations.")


def cmd_label(args) -> None:
    from .catalogue import CATALOGUE
    from .tray import IGNORE, UNLABELLED, next_number

    root = Path(args.icons)
    pairs = list(args.pairs or [])
    if args.csv:
        import csv

        with open(args.csv, newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("label") or "").strip():
                    pairs += [row["number"].strip(), row["label"].strip()]
    if not pairs:
        raise SystemExit("nothing to label")
    if len(pairs) % 2:
        raise SystemExit("give pairs of: <icon number> <building type>")
    import re

    def norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

    # Accept the key ("town_hall"), the in-game name ("Town Hall", "X-Bow") or "ignore".
    aliases = {norm(t.name): k for k, t in CATALOGUE.items()} | {k: k for k in CATALOGUE}
    aliases |= {"ignore": IGNORE, "_ignore": IGNORE, "walls": "wall"}
    # British spellings
    aliases |= {k.replace("defense", "defence"): v for k, v in aliases.items() if "defense" in k}
    # Short names people use
    aliases |= {"tesla": "hidden_tesla", "helpers_hut": "helper_hut", "builder_hut": "builders_hut",
                "lab": "laboratory", "cc": "clan_castle", "th": "town_hall", "xbow": "x_bow",
                "inferno": "inferno_tower"}
    # Traps have their own types (the builder places them at the end, in free space).
    aliases |= {"spring": "spring_trap", "skeleton": "skeleton_trap", "tornado": "tornado_trap",
                "air_mine": "seeking_air_mine", "decoration": IGNORE, "deco": IGNORE}

    import difflib

    # Check every label before moving anything, so a typo doesn't leave the job half done.
    plan, bad, guessed = [], [], {}
    for num, raw in zip(pairs[::2], pairs[1::2]):
        n = norm(raw)
        key = raw if raw == IGNORE else aliases.get(n)
        if key is None:  # close typo, e.g. "laborotory"
            close = difflib.get_close_matches(n, list(aliases), n=1, cutoff=0.85)
            if close:
                key = aliases[close[0]]
                guessed[raw] = key
        if key not in CATALOGUE and key != IGNORE:
            bad.append(f"  {num}: {raw!r}")
        else:
            plan.append((int(num), key))
    for raw, key in guessed.items():
        print(f"read {raw!r} as {key}")
    if bad:
        raise SystemExit("unknown building types (nothing was labelled; see basebot/catalogue.py):\n" + "\n".join(bad))

    def move(src: Path, key: str) -> str:
        """Into its label's folder. A picture there with that number already is kept: this one
        gets the next free number."""
        dst = root / key / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst = dst.with_name(f"card_{next_number(root):03d}.png")
        src.replace(dst)
        return key if dst.name == src.name else f"{key} (as {dst.name})"

    moved = already = 0
    for num, key in plan:
        name = f"card_{num:03d}.png"
        src = root / UNLABELLED / name
        if not src.exists():
            done = [p.parent.name for p in root.glob(f"*/{name}") if p.parent.name != UNLABELLED]
            if not done:
                print(f"{name}: no such icon, skipped")
            elif key not in done:  # relabelled: move it from its old folder
                print(f"{name}: {done[0]} -> {move(root / done[0] / name, key)}")
                moved += 1
            else:
                already += 1
            continue
        print(f"{name} -> {move(src, key)}")
        moved += 1
    print(f"labelled {moved} icons" + (f" ({already} were already labelled)" if already else ""))


def cmd_build(args) -> None:
    import time

    import cv2 as _cv2

    from .autobuild import AutoBuilder, draw_plan
    from .tray import IconLibrary, find_tray

    layout = Layout.load(args.layout)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    screen = _screen(args)
    lib = IconLibrary(Path(args.icons))
    if not lib.entries:
        raise SystemExit("no labelled tray icons yet; run `autobuild calibrate` first")

    frame = screen.screenshot()
    tray = lib.label_tray(frame, find_tray(frame))
    grid = _build_grid(frame, tray.top, args.corners)
    _cv2.imwrite(str(out / "autobuild_plan.png"), draw_plan(frame, grid, layout, tray))
    counts: dict[str, int] = {}
    for b in layout.buildings:
        counts[b.type] = counts.get(b.type, 0) + 1
    print(f"layout: {len(layout.buildings)} buildings ({', '.join(f'{k} x{v}' for k, v in sorted(counts.items()))})")
    print("tray cards on screen:", ", ".join(f"{c.label or '?'} ({c.score:.2f})" for c in tray.cards) or "none")
    print(f"grid and targets drawn on {out / 'autobuild_plan.png'}; check the grid sits on the village before building")
    if args.dry_run:
        return
    if not args.yes:
        ans = input("Village Edit Mode open, layout cleared (Remove All), fully zoomed out? Start building [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            return

    started = time.time()
    builder = AutoBuilder(screen, lib, grid, verify_walls=not args.fast_walls, debug_dir=out / "autobuild_debug",
                          wall_runs=not args.no_wall_runs)
    if args.resume:
        from .autobuild import read_build_log

        done = read_build_log(Path(args.resume).read_text())
        builder.resume(done)
        print(f"resuming after {len(done)} buildings from {args.resume}")
    report = builder.build(layout)
    (out / "autobuild_report.json").write_text(report.to_json())
    from .navigate import clean_shot

    final = clean_shot(screen)
    _cv2.imwrite(str(out / "autobuild_final.png"), final)
    print(f"done in {(time.time() - started) / 60:.1f} min: " + ", ".join(f"{k} {v}" for k, v in report.counts().items()))
    print(f"wrote {out / 'autobuild_report.json'} and {out / 'autobuild_final.png'}")
    print("Nothing has been saved in the game: check the layout, fix anything flagged, then press Save.")


def cmd_blueprint(args) -> None:
    """Blueprint PNG (+ the buildings, typed in or from a scan) -> layout JSON with walls."""
    from PIL import Image

    from .catalogue import get_type
    from .layout import Building
    from .render import read_blueprint

    tiles = read_blueprint(Image.open(args.png))
    walls = [(x, y) for (x, y), c in tiles.items() if c == "wall"]
    buildings = Layout.load(args.buildings).buildings if args.buildings else []
    problems = []
    covered = set()
    for b in buildings:
        t = get_type(b.type)
        cells = [(b.x + i, b.y + j) for i in range(t.size) for j in range(t.size)]
        covered.update(cells)
        wrong = [c for c in cells if tiles.get(c) != t.category]
        if wrong:
            problems.append(f"{b.type} at ({b.x}, {b.y}): {len(wrong)} of its tiles aren't {t.category} in the image")
    stray = sorted(c for c, cat in tiles.items() if cat != "wall" and c not in covered)
    if buildings and stray:
        problems.append(f"{len(stray)} building tiles in the image aren't covered by any building, e.g. {stray[:6]}")
    layout = Layout(buildings=buildings + [Building("wall", x, y) for x, y in sorted(walls)], title=Path(args.png).stem)
    layout.save(args.out)
    print(f"{len(walls)} walls read, {len(buildings)} buildings; wrote {args.out}")
    for msg in problems:
        print("check:", msg)
    if not problems and buildings:
        print("every building matches the image")


def cmd_generate(args) -> None:
    from .generate import generate, generate_from_library
    from .library import LayoutLibrary

    if args.no_learn:
        made = generate(args.seed, iterations=args.iterations)
    else:
        made = generate_from_library(LayoutLibrary(), args.seed, args.iterations, style=args.style)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"generated_{made.seed}"
    made.layout.save(stem.with_suffix(".json"))
    render_layout(made.layout).save(stem.with_suffix(".png"))
    print(f"seed {made.seed}, learned from {made.learned_from} saved bases, "
          f"walls from {made.walls_from or 'the ring template'}")
    print(made.score.summary())
    if made.left_out:
        print("didn't fit:", ", ".join(made.left_out))
    print(f"wrote {stem.with_suffix('.json')} and {stem.with_suffix('.png')}")


def cmd_dashboard(args) -> None:
    from .dashboard import write

    out = write(args.out, args.builds, args.data)
    print(f"wrote {out}")
    if args.open:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())


def main() -> None:
    p = argparse.ArgumentParser(prog="basebot")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("scan", help="scan a screenshot or replay video")
    s.add_argument("path")
    s.add_argument("--out", default="out")
    s.add_argument("--model", default=None, help="trained building detector weights (.pt)")
    s.add_argument("--corners", default=None, help="trained corner model weights (.pt)")
    s.set_defaults(func=cmd_scan)

    r = sub.add_parser("render", help="render a layout JSON to PNG")
    r.add_argument("layout")
    r.add_argument("--out", default=None)
    r.set_defaults(func=cmd_render)

    f = sub.add_parser("frames", help="dump video frames for labelling")
    f.add_argument("video")
    f.add_argument("dir")
    f.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    f.set_defaults(func=cmd_frames)

    bp = sub.add_parser("blueprint", help="read walls (and check buildings) from a blueprint PNG the bot made")
    bp.add_argument("png")
    bp.add_argument("--buildings", default=None, help="layout JSON with the buildings (their names are text in the image)")
    bp.add_argument("--out", default="out/blueprint_layout.json")
    bp.set_defaults(func=cmd_blueprint)

    rp = sub.add_parser("replay", help="open a replay link in the game and screenshot its base")
    rp.add_argument("--link", required=True, help="the replay link (the game's Share link next to Replay)")
    rp.add_argument("--out", default="out/replay.png")
    rp.add_argument("--serial", default=None, help="ADB device serial, e.g. 127.0.0.1:16416 for MuMu instance 1")
    rp.add_argument("--adb", default=None)
    rp.set_defaults(func=cmd_replay)

    g = sub.add_parser("generate", help="make a new TH19 base on its own")
    g.add_argument("--seed", type=int, default=None, help="the same seed makes the same base again")
    g.add_argument("--iterations", type=int, default=4000, help="search steps (more: slower, better)")
    g.add_argument("--no-learn", action="store_true", help="use the default profile and rings, not the saved bases")
    g.add_argument("--style", choices=["saved", "rings"], default="saved",
                   help="saved: a saved base's walls and building spots, rearranged (default); rings: a ring template")
    g.add_argument("--out", default="out")
    g.set_defaults(func=cmd_generate)

    d = sub.add_parser("dashboard", help="write the usage and sharing page (reads the bot's files, changes nothing)")
    d.add_argument("--out", default="out/dashboard.html")
    d.add_argument("--builds", default="out/builds", help="the folder with the build runs")
    d.add_argument("--data", default="data", help="the folder with members.json, usage.jsonl and saved_layouts.db")
    d.add_argument("--open", action="store_true", help="open it in the browser")
    d.set_defaults(func=cmd_dashboard)

    a = sub.add_parser("autobuild", help="rebuild a layout in the game's layout editor over ADB")
    asub = a.add_subparsers(required=True)

    def device_args(q):
        q.add_argument("--serial", default=None, help="ADB device serial, e.g. 127.0.0.1:5555 for BlueStacks")
        q.add_argument("--adb", default=None, help="path to adb (default: ADB_PATH, PATH, known emulator installs)")
        q.add_argument("--icons", default="data/tray_icons", help="labelled tray icon folder")
        q.add_argument("--out", default="out")

    c = asub.add_parser("calibrate", help="scroll the tray and save icons that need a label")
    device_args(c)
    c.set_defaults(func=cmd_calibrate)

    lb = asub.add_parser("label", help="label collected icons: <number> <type> [<number> <type> ...]")
    lb.add_argument("pairs", nargs="*")
    lb.add_argument("--csv", default=None, help="labels.csv written by calibrate, with the label column filled in")
    lb.add_argument("--icons", default="data/tray_icons")
    lb.set_defaults(func=cmd_label)

    bd = asub.add_parser("build", help="place every building of a layout JSON")
    bd.add_argument("layout")
    device_args(bd)
    bd.add_argument("--corners", default=None, help="trained corner model, for sceneries other than the classic lawn")
    bd.add_argument("--dry-run", default=None, metavar="SCREENSHOT",
                    help="don't touch a device: check grid and tray recognition on a saved screenshot")
    bd.add_argument("--fast-walls", action="store_true", help="don't check each wall after the drop offset is learnt")
    bd.add_argument("--no-wall-runs", action="store_true",
                    help="drop every wall one by one, after the buildings, instead of laying them first in "
                         "straight runs with the editor's wall arrows")
    bd.add_argument("--yes", action="store_true", help="don't ask before starting")
    bd.add_argument("--resume", default=None, metavar="LOG",
                    help="carry on a stopped build: skip what its printed log says was placed")
    bd.set_defaults(func=cmd_build)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
