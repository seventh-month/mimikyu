# base_bot

A Discord bot with one job: **send it a screenshot (or replay recording) of a
Clash of Clans base, and it replies with a blueprint**, a top-down tile map
with every building colour-coded and labelled (see `samples/demo_render.png`).

On its own it only reads the image you send; it doesn't use Supercell's servers.
With building switched on (below) it can also open a replay in the game on its
emulator from a replay link, and read the base from that.

## What works today

| Piece | Status |
|---|---|
| Village grid on the classic lawn (edit mode, normal view, replays) | ✅ no model needed (normal view within about 1 tile) |
| Walls in **Village Edit Mode** (cyan outlines after opening a layout link) | ✅ no model needed |
| Blueprint image | ✅ |
| Village grid on **any scenery** | ⏳ needs the corner model trained on more bases (training/README.md, "Corner model") |
| Buildings in normal screenshots/replays | ⏳ needs the building model trained (training/README.md) |
| Building **levels** | ⏳ optional, needs level-labelled training data |

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Windows; on macOS/Linux: .venv/bin/pip
cp .env.example .env                              # then fill in DISCORD_TOKEN
.venv/Scripts/python -m basebot.bot
```

Create a bot at <https://discord.com/developers/applications>, copy its token into
`.env`, and invite it with the `bot` + `applications.commands` scopes and the
View Channels, Send Messages, Embed Links, Attach Files and Read Message History permissions
(permissions integer `117760`; Embed Links lets it post its cards). Set `DEV_GUILD_ID` to your server's ID so the
command appears instantly.

## Commands

`/scan image [title]`: attach a screenshot of the base (zoomed out, whole base
visible) or a screen recording of a replay's first seconds (the bot uses the
sharpest frame before troops are deployed). It replies with the blueprint; the
**layout.json** button under it sends you the layout file privately.

`/scan replay_link:<replay link>`: paste a replay link instead of a screenshot (in the
game: battle log, the share icon next to **Replay**, **Share link**). The bot opens it in
the game on a free account's emulator, pauses it before most troops land, moves the view for a
look at what the replay's own text covers, fills in what the base's own heroes hide from screenshots
taken while it played, posts the screenshot and scans it (with **Build it**). Needs the emulator setup below. Replays expire some time
after the battle; an expired link gets a message saying so.
`python -m basebot.cli replay --link <link> --serial <serial>` does the capture alone.

### Building scanned bases on your account

Set `BUILD_USER_IDS` in `.env` to your Discord user ID (and/or `BUILD_ROLE_IDS` to
the ID of a server role whose members may build) and run the bot on the PC
where the emulator runs (set up as in "Auto-building a layout" below). Then:

* `/scan` replies with a **Build it** button. Check the blueprint first (it may be
  missing buildings, e.g. the Town Hall), then press it.
* `/build layout [title]` builds a `layout.json`, e.g. one you corrected by hand.
* **Rescan** (under every scan reply, also failed ones) scans again: upload a clearer
  screenshot in the pop-up, or leave it empty to rescan the same file. The buttons under a scan work
  until 6 hours after they were last used, also across a restart of the bot (`data/scans.db`).
* **Cancel build** (on the build's progress message) stops it after the piece being
  placed. Nothing is saved; `/resume` carries on from there, or a new build clears slot 3.
* When a build is done the bot **saves and shares it by itself** and the result card carries the
  share link (and an **Open in Clash of Clans** button). The game won't save while anything is
  left in the tray, so if Save is refused the bot puts the leftmost card in the tray down in free
  space (all of its pieces; a card it can't recognise goes where a 4x4 would fit) and tries again,
  up to 6 times; the result lists what went down that way. If saving still fails, the result says
  why and has a **Save & share** button to try again. `AUTO_SHARE=off` in `.env` brings back the
  button for every build. Traps and Hidden Teslas aren't listed under "Place by hand".
* **Layout editor** (`web/`): a page that opens a blueprint in the browser (a top-down view of the
  village, each building shown by its cut-out from `training/synth/sprites`; **Pictures** or P switches
  to plain coloured squares), to move, add or remove pieces and walls, then **Copy code** for `/build code:` (or download a layout.json). Build it
  with `python -m basebot.editor` (writes `web/editor.html` from `web/editor_template.html` and the
  catalogue), host that one file anywhere static (GitHub Pages works) and set `EDITOR_URL` to its
  address: scans then get an **Edit** button. A share code is `BB1.` + base64url(raw deflate) of
  the title and the pieces' tiles (`basebot/layoutcode.py`); levels aren't kept, builds don't use them.
* **The editor inside Discord** (an Activity, `basebot/activity.py`): with `ACTIVITY_PORT` and
  `DISCORD_CLIENT_SECRET` set, the bot serves `web/editor.html` itself and **Edit** opens it in
  Discord on the member's scan; **Build it** there builds the edited base (same checks, tokens and
  queue as Build it under a scan) and the progress card appears in the channel. One-time setup:
  1. Developer Portal > your app > **Activities > Settings**: enable Activities (and the mobile
     platforms). **OAuth2 > Redirects**: add `https://127.0.0.1` (Discord needs one; it isn't used).
  2. Give the bot's port a fixed public HTTPS address with a tunnel, e.g. a Cloudflare named tunnel
     (`cloudflared tunnel run`) pointing at `http://localhost:<ACTIVITY_PORT>`. Quick tunnels change
     address on every start, so they don't suit.
  3. **Activities > URL Mappings**: `/` -> that address, without `https://`.
  4. `.env`: `ACTIVITY_PORT=8080`, `DISCORD_CLIENT_SECRET=...` (OAuth2 > Client Secret).
  Until the app is distributed (App Directory), Discord lets only you and your Developer Team members
  launch it: members then get the `EDITOR_URL` link instead, if one is set. The page is rebuilt with
  `python -m basebot.editor`; Discord's SDK is bundled in it from `web/discord-sdk.js`
  (`cd web/sdk && npm install && npm run build` to update it).
* **Mimikyu look**: the editor, the blueprint and the Discord cards share one palette (costume
  yellow, brown-black, cream, cheek pink); `looks.BRAND` is the yellow.
* **Checks at scan time** (`basebot/checks.py`): pieces that overlap, stick out of the village or
  have an unknown type are listed on the scan card, and `/build` refuses them before any token is
  taken. Odd counts (over the TH19 maximum, no Town Hall) are a warning. Pieces the scan wasn't sure
  of (confidence < 0.5) get a dashed yellow outline on the blueprint.
* **Pictures** (`basebot/render.py`, `basebot/shots.py`): the blueprint shows each building's picture and
  name (the editor's pictures, from `training/synth/sprites`; names only without them). Under it, the
  screenshot itself with everything the scan read outlined: no outline, it was missed. A finished build
  shows the village without the scenery round it, then the same with where each piece belongs, in red
  what may have missed its spot. The share card uses the first (`result.jpg` in the run's folder).
* **Second check** (`basebot/recheck.py`): the finished base is scanned again and every piece compared with the
  blueprint. It clears pieces the builder only doubted, and catches ones it got wrong: a building a tile or two
  off (the result says which way to move it) or a spot that's still bare lawn, told by comparing it with the
  empty village in `start.png`. A piece it can't see clearly keeps the builder's word. `report.json` and `/stats`
  hold the corrected result; `recheck.json` in the run's folder lists what changed. Needs `DETECTOR_MODEL`.
  `LEAN` in there, and the scan's own in `basebot/detect.py`, say how far off its spot the current model always
  reads each type: measure them again after training a new one.
* **Missed buildings**: what a full TH19 base has and the scan didn't find is listed as **Missing** on the
  scan card and in the editor (press one there to place it). Over 20 missing, the card asks whether it's a
  TH19 base at all: a scan leaves out types TH19 doesn't have, such as cannons. If the base is built without
  them, the bot still has those pieces and puts them in free space: the result card names them under **Not on
  the blueprint** and counts them as off target. `/stats` doesn't: it measures the builder.
* A scan that matches a base built before takes a token like any other: it pays for the saved link. A free scan (no
  tokens) doesn't show the link, only that there is one.
* **Builder**: walls on the village's edge are always checked; drop offsets are learnt per size
  once a size has 3 checked drops; with auto-share on, the fill skips its last tray sweep (the save
  puts down whatever is left). An unrecognised tray card is named by elimination when there's
  exactly one such card and exactly one type the layout couldn't find (`data/tray_icons/<type>/auto_NNN.png`:
  delete it if it's wrong). Every build that's saved is copied to `data/training_builds/`
  (final.png, layout.json, report.json, grid.json, start.png) for training the scan.
* The progress card shows a live picture from the game every 3 minutes.
* `/stats [days]` (admins): builds, average time, % on target, most-missed types. A watchdog looks
  at idle accounts every 5 min: it opens the game if it's closed, presses Reload game if it
  disconnected, and DMs the bot admins when an account goes offline (and when it's back).
* `/leak` posts a random base from the saved ones in the channel, with its link. It takes a token from members who
  pay with them, given back if the post fails. It can be a base of any Town Hall level, and it
  never says who a base was built for.
* `/dashboard` (admins): usage and sharing. The message shows the last 30 days as a picture
  (`basebot/dashpic.py`), with a zipped page to open in a browser (`basebot/dashboard.py`): scans,
  builds and shared bases over 7, 30 or 90 days or all time, active members, commands used and the latest
  shared bases with their links. It comes privately, as it has members' names in it.
  `python -m basebot.cli dashboard --open` makes the same page without Discord. Builds and shared bases go
  back as far as the bot's files do; scans, commands and share cards are counted from the first start with
  this version (`data/usage.jsonl`).
* **When something goes wrong**: the console log is also kept in `data/logs/bot.log`, and every warning
  and error in `data/logs/errors.jsonl`, with the traceback, who it happened to, where, and the
  build's folder (`basebot/issuelog.py`; each rolls over at 5 MB, 4 older ones kept). Members send
  problems with `/report problem [screenshot]` (at most 5 an hour each): kept in `data/reports/` and
  DMed to `STATUS_DM_IDS`. `/issues [days]` (admins) shows both, with the details in a file, and
  `/issues done:<number>` closes a report.
* Members see "a problem on the bot's side" instead of emulator errors; admins see them as they are.
* Saving also keeps the built layout with its link (`data/saved_layouts.db`). When
  anyone later scans the same base (at least 90% of the pieces on the same tiles, give or
  take one), the scan reply says **Already built** with the link and an **Open saved layout**
  button, so it needn't be built again (**Build again** is still there). Saving the same base
  again replaces its link.

Only the listed users (or members with a listed role) can start a build, one at a time. Before starting, the bot
checks the emulator is in Village Edit Mode on an empty layout and says what to fix
if not. Progress is posted as it goes (walls first in straight runs, then the
buildings; about 15 min for a maxed base), then the finished base, the same with the targets outlined, the share
link and a list of anything to place by hand.
It never presses Save. Each run is kept in `out/builds/<time>/`; a stopped one can be
carried on with `cli autobuild build <its layout.json> --resume <its build.log>`.
Its `debug/` pictures (~100 MB a build) are deleted after `KEEP_DEBUG_DAYS` days (default 14),
and no build starts with less than `MIN_FREE_GB` GB of disk space free (default 2).

The same warning applies: automating the game can get the account banned, and with
this anyone on your list can start it whenever the bot is running.

#### Several accounts

To build more than one base at a time, run one emulator instance per game account
and list them in `.env`:

```
BUILD_ACCOUNTS=main=mumu:0, alt=mumu:1
```

`mumu:N` is instance N in MuMu's multi-instance manager (0 is the first); any ADB
address (`alt=127.0.0.1:16416`) works too. Every instance needs the same display
setup (Custom 1600x1200, 240 DPI), the game logged in to its own account, and a
spare layout slot 3. On startup the bot logs the MuMu instances it can see.

A new build goes to the first free account and the status message names it. **Save & share** saves on
the account that built the layout. `/share` and `/resume` take an optional account
name (default: the newest build), and `/accounts` shows what each one is doing.
Each account keeps its runs in `out/builds/<name>/` and its own empty-lawn reference
in `data/accounts/<name>/`. Each instance needs a few GB of RAM, and builds running
side by side share the CPU.

#### Whitelist: who may build, from Discord

Put your user ID in `WHITELIST_ADMINS` and you can let others build without
editing `.env` or restarting:

```
/whitelist add member:@someone [account:alt]
/whitelist add role:@Builders [account:main]
/whitelist add server:this                     (or pick a server, or paste its ID)
/whitelist remove member:@someone [account:alt]   (no account: all their grants)
/whitelist list
```

* A **member** grant counts everywhere, a **role** grant only in its own server, and a
  **server** grant lets *everyone* in that server build.
* Leave `account` empty for any account. Grants add up, and builds, `/resume`,
  `/share`, **Save & share** and **Cancel build** only use accounts the person is allowed on.
* Admins and the `BUILD_USER_IDS` / `BUILD_ROLE_IDS` from `.env` can use every account;
  only admins can change or see the whitelist. Admins can only be set in `.env`.
* The whitelist is kept in `data/whitelist.json`.

#### Limiting the bot to some channels

Put a channel from each server you want to limit in `ALLOWED_CHANNEL_IDS` in `.env`
(comma separated). In those servers the commands only work in the listed channel(s) and
threads inside them; elsewhere the bot privately says which channel to use. Servers with no
channel listed, and DMs, work everywhere. Whitelist admins can use it anywhere. On startup
the bot logs each server's channel, and warns about IDs it can't see.

#### Selling it: free scans, history, Town Hall, referrals, share card

These are on by default once the Stripe shop is (they're the shop's pitch); each has a `.env` switch.

* **Free screenshot scans** (`FREE_SCANS_PER_DAY`, default 3; 0 turns it off): a `/scan` takes a token,
  which covers one **Build it** of it, and is used up even if they never press it (the buttons stop 6
  hours after the last press). Rescans are free, for the same base only. Members with no tokens get that many free
  screenshot scans a day to see the blueprint first, wherever they may use the bot and in
  `TRY_CHANNEL_ID` (a public channel in the shop's server where anyone may `/scan`). A free scan that
  reads nothing doesn't count. **Build it** on a free scan points them at the shop, with the spots left.
* **The shop message** says what the bot does and that the buyer's own account is never touched (it
  builds on its own accounts and sends a link), shows the numbers from `/stats` once there are 10 builds
  (bases built, % on target, minutes each, re-counted hourly), the try-it channel, and a
  picture: `SHOP_IMAGE`, a link or a file (default `samples/demo_render.png`).
* **`/mybases`**: every base built for the member, with its link and how the build went, and their
  track record ("6 bases copied · 1 h 35 min of building done for you · 97% of pieces on target").
  Kept in `data/members.json`, so it outlives their channel. The welcome message greets returning
  buyers with it, and so do the top-up thanks, `/tokens balance` and the last-token goodbye.
* **`/bases [th]`** (`WHITELIST_ADMINS` only): browse the saved bases and their links;
  `th` shows only that Town Hall level.
* **`/refer member`** (`REFERRAL_TOKENS`, default 1; 0 turns it off): before their first purchase a
  member names who sent them; when they buy, that member (who must have bought before) gets the tokens,
  once, with a ping in their channel (reopened if it had closed).
* **Share card**: under a finished, shared build, a button makes a picture of it (the in-game
  screenshot, how long it took, % on target, a Mimikyu mark and `SHARE_URL`, e.g. the shop server's
  invite) with a ready-to-copy line, to post in clan chat (`basebot/brag.py`).
* **Mimikyu's voice** (`basebot/voice.py`): a line of personality on scans, finished builds, welcomes
  and goodbyes. The rest of the text stays plain.

### Generating a base

`/generate [title]` gives anyone who can scan a **tweak** of a random saved Town Hall 19 base
(`tweak` in `basebot/generate.py`): the walls and the Town Hall stay where they are, and 12 pairs of
same-sized buildings trade places, each pair with a defence in it. The base never scores lower than it did (see
below). Only the saved base's number is shown, never its title. It takes a token, which covers **Build it**.
The library keeps a tweak as a base of its own (`SAME_SWAPPED`, `basebot/library.py`): building one doesn't replace
the original's link.

With `style` or `seed` (`WHITELIST_ADMINS` only, free) it makes a new maxed TH19 base on its own and replies with **Build it**,
**layout.json** and **Another one**.

**New, on a saved base's spots** takes the walls and building spots of one of the saved bases (picked by the seed,
always turned or mirrored) and decides which building goes on which spot. The spots are kept
because real bases end wall lines at buildings and let the buildings close the gap. With
**New, in rings** it lays out 350 walls as three rings with spokes instead and places buildings freely.
Either way it moves pieces around to score better on:

* ground and air cover of every building by the defences in reach (rough reach numbers in
  `DEFENCES`, `basebot/catalogue.py`);
* how deep in the walls each building type sits, compared with the rest of its base, learned from
  the saved bases (`data/saved_layouts.db`): every **Save & share** teaches it a little more;
* defences of one type spread apart, defences round the Town Hall, and few defences an attacker
  reaches without breaking a wall.

The same seed makes the same base again. The score is only an estimate: the bot can't attack its own
bases. `python -m basebot.cli generate --seed 42` does the same without Discord.

## Working without Discord

```bash
.venv/Scripts/python -m basebot.cli scan tests/fixtures/edit_mode.webp      # -> out/*_overlay.png, *_render.png, *.json
.venv/Scripts/python -m basebot.cli render samples/demo_layout.json
.venv/Scripts/python -m basebot.cli frames replay.mp4 training/dataset/raw  # frames for labelling
.venv/Scripts/python -m pytest
```

## Auto-building a layout on an account

`basebot.cli autobuild` rebuilds a scanned layout in the game's layout editor by
driving an Android emulator or phone over ADB: it drags each building from the
inventory tray to its tile, checks where it landed and moves it if needed.

> Supercell's terms of service forbid automating the game, and accounts are banned
> for it. Use this on an account you can afford to lose.

1. Run the game on an emulator (BlueStacks, LDPlayer, ...) or a phone with ADB
   debugging on, in landscape. `adb` is found on PATH, via `ADB_PATH`, or in the
   usual emulator install folders. A running MuMu Player instance is found
   automatically; for BlueStacks pass `--serial 127.0.0.1:5555`.
   Use a 4:3 screen (MuMu: Display, Custom, 1600 x 1200, 240 DPI); on 16:9 the
   village doesn't fit above the tray. Tested on MuMu at that size; the drop offset in
   `basebot/autobuild.py` (`DROP_OFFSET`) was measured there and adapts while building.
2. **Once (and again after upgrades change icons)**: open Village Edit Mode,
   press Remove All so everything is in the tray, then collect and label the tray icons:
   ```bash
   .venv/Scripts/python -m basebot.cli autobuild calibrate          # writes out/tray_cards.png
   .venv/Scripts/python -m basebot.cli autobuild label 1 town_hall 2 wall 3 wall 4 _ignore
   ```
   Labels are catalogue keys (`basebot/catalogue.py`); `_ignore` is for traps and
   decorations. Icons are kept in `data/tray_icons/<type>/`.
3. Scan the base (`cli scan ...` or the bot's JSON), then with a cleared layout open
   and the camera fully zoomed out:
   ```bash
   .venv/Scripts/python -m basebot.cli autobuild build out/base.json
   ```
   It first writes `out/autobuild_plan.png` (grid, targets and recognised cards).
   Don't touch the screen while it runs. Walls go first, while the lawn is empty: the
   builder drops one wall, then drags the editor's wall arrow to lay a whole straight
   line, turning corners from each line's end (a maxed base's ~350 walls in about
   6 minutes). Walls the lines can't reach are dropped one by one, then the buildings,
   big ones first. `--no-wall-runs` drops every wall one by one after the buildings
   instead (about 5 s each; `--fast-walls` then skips checking walls once the drop
   offset is learnt).
   The piece tray is slid along quickly, and only as far as Giga Bomb, the last piece in it
   (the decorations after it are never placed). After each quick slide the builder checks that
   no card went by unseen; if one may have, it goes back and slides slowly from then on.
   `BUILD_QUICK_SLIDES=0` in `.env` keeps to the slow slides.
   Anything that lands on the wrong tile is reported as `misplaced`, not moved: the
   game ignores short drags, so moving buildings by script isn't reliable.
4. It never saves. Check `out/autobuild_report.json` for anything `misplaced` or
   `not_found`, fix those by hand and press Save.

`--dry-run screenshot.png` runs the grid and tray checks on a saved screenshot
without touching a device.

## How it works

1. **Frame** (`basebot/frames.py`): for a video, take the sharpest frame from the
   first 4 seconds, before troops are deployed.
2. **Grid** (`basebot/grid.py`, `basebot/corners.py`): find the 44×44 village grid,
   using the trained corner model if one is set, otherwise the rule-based detector
   for the classic lawn.
3. **Detect** (`basebot/detect.py`): the building model (once trained) boxes
   buildings, and each box is snapped to its footprint on the grid. Edit-mode
   cyan wall outlines are read directly.
4. **Blueprint** (`basebot/layout.py`, `basebot/render.py`): the tile layout is
   drawn as the top-down map.

Building footprints and categories live in `basebot/catalogue.py`. Add new
buildings there, then rerun `training/export_classes.py`.

## Update announcements

`/announce` (whitelist admins only) opens a form for a title and the news, shows a preview
listing every server it will reach, and posts it as a card once you press **Send**. Each
server gets it in the channel its admins picked with `/updates channel`; otherwise in its
`ALLOWED_CHANNEL_IDS` channel, otherwise in its system channel, and not at all with
`/updates off` or where the bot can't post. `/updates status` shows where they go. Choices
are kept in `data/update_channels.json`.
