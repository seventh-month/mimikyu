# Edge cases to fix

Found by reading the code on 2026-12-24. **(checked)** means the code was read line by line and the
problem confirmed; the rest are likely but should be reproduced (or confirmed with a test) first.
Tick an issue off (`- [x]`) when it's fixed, with a test where one is practical, and add a line
saying what changed. Each area is worked on in its own session and branch.

## A. Shop, spots and channels (`buy.py`, `tokens.py`, `members.py`)

- [x] **5. One bad pending Stripe checkout stops all payment polling** (checked). `poll_pending` and
  `poll` (buy.py ~296, ~570) have no per-checkout error handling, so one checkout Stripe can't find
  (e.g. after switching STRIPE_KEY from test to live) aborts every cycle: payments, refunds and
  chargebacks stop being processed, and the stale checkout holds a spot forever.
  Fixed: each checkout and each refund/chargeback event is handled on its own, so one that fails is
  logged and tried again without stopping the rest; a checkout Stripe does not know is forgotten,
  and one past its end no longer holds a spot.
- [x] **6. Price removed from STRIPE_PRICES while a checkout for it is open.** `_fulfill`
  (buy.py ~612) logs and returns: the buyer is told "you're all set" but gets nothing, and the
  pending entry is never cleared (holds a spot, keeps fast polling on).
  Fixed: checkouts now carry what they sold, so it is given even if the price has gone; an older one
  that does not say tells the buyer and DMs the admins, and is no longer pending.
- [x] **7. A partial refund takes back every unused token of the pack** (buy.py ~860 `take_back`),
  and marks the purchase settled so a later refund or dispute on it is ignored.
  Fixed: a refund made in Stripe takes the refunded share of the pack (rounded down, never more than
  is unused); the purchase stays open, so later refunds and disputes take the rest. A partly
  refunded season pass keeps running until it's fully refunded or charged back.
- [x] **8. Referral tokens aren't taken back** when the referred member's purchase is refunded or
  charged back (buy.py ~662, ~860). Farmable with alts.
  Fixed: the reward is noted on the purchase that earned it, and a full refund or chargeback of that
  purchase takes it back (as many as the referrer still has), once. Rewards given before this fix
  aren't noted, so those stay.
- [x] **9. `/tokens give` doesn't make a channel.** A member given tokens by an admin (new, or
  whose channel was deleted) has no channel; in the shop server `/scan` sends them to #buy, and
  `/waitlist join` says "top up in your channel", which doesn't exist.
  Fixed: `/tokens give` and `/tokens set` open the member's channel (with a welcome message) if they
  have none or it was deleted; the admin is told if they aren't in the shop's server. `/waitlist
  join` opens it too for someone who has tokens but no channel.
- [x] **10. "Top up below to keep it" fails when spots are full.** At 0 tokens the member no longer
  holds a spot, so if someone takes it, Top up says "All N spots are taken".
  Fixed: the wording only. Spots still go as soon as the last token is used (as the last-token
  reminder says), so with a limit the notice says to top up while a spot is free, and otherwise to
  join the waitlist.
- [x] **11. Members who leave the server keep their spot and channel forever.** No
  `on_member_remove`; tokens never expire.
  Fixed: when a customer leaves, their spot is free at once and their channel closes after the usual
  6 h countdown, never while a build in it is running, starting or queued. Tokens are kept, and with
  some left they get a channel again if they come back. Checked hourly; `MEMBERS_INTENT=on` makes it
  immediate.
- [x] **12. Channels that never close / small spot leaks.** After `/tokens remove` the countdown is
  dropped and the channel stays; a season pass that runs out without a build never closes the
  channel; an abandoned checkout holds a spot ~33 min; `close_due` can delete a channel while a
  top-up checkout from it is open.
  Fixed: a sweep every 10 min starts the countdown for any channel whose owner has nothing left
  (`/tokens remove`, a refund, a pass that ran out); a channel isn't deleted while its owner has a
  checkout open; an unpaid checkout frees its spot as soon as Stripe says it expired. It still holds
  it until then (31 min; Stripe's minimum is 30), or two people could pay for one spot.

## B. Scan errors and scan buttons (`bot.py` `_send_scan`, ScanView, replay scan, `/addbase`, global error handler)

- [x] **3. A frozen emulator loses the replay token and leaves "thinking…" forever** (checked).
  `subprocess.TimeoutExpired` from `Device._run` (device.py ~229) isn't caught; the replay path only
  refunds on `BuildNotReady`/`RuntimeError` (bot.py ~992). Same in `/addbase` (bot.py ~3139).
  Fixed: both catch any exception; the replay gives the token back with a reply (members see "a problem
  on the bot's side", admins the error), `/addbase` reports it on that link and stops; account freed.
- [x] **4. Other exceptions during a scan leave no proper reply** (checked). `_send_scan`
  (bot.py ~1122) only catches `GridNotFound` and `ValueError`; there's no `tree.on_error`. Triggers:
  cv2 errors, MemoryError, `Attachment.read()` HTTPException on Rescan (expired CDN URL), YOLO
  errors from concurrent `asyncio.to_thread` scans sharing one model (detect.py ~74, no lock).
  Paid: "Your token was given back." with no reason. Free/whitelisted: "thinking…" forever and the
  free scan isn't given back (`after_trial` skipped). Add a global error handler too.
  Fixed: `send_scan` catches anything, logs it and always replies (with Rescan), refunding a paid scan
  and giving a free one back; `tree.on_error` (and ScanView/RescanModal `on_error`) reply privately to
  anything else; an expired upload asks them to upload again; YOLO predict (buildings and corners) is
  behind a lock.
- [x] **28. Scan buttons time out after 6 h** (ScanView, bot.py ~546) and are never disabled:
  Discord just says "This interaction failed". Add `on_timeout` that disables them (and see 2 for
  restarts).
  Fixed: ScanView keeps its message and greys its buttons out on timeout (edited with the bot's token;
  the link button stays).
  Fixed since: scan buttons work after a restart too. What they need is kept in `data/scans.db`
  (`ScanStore`), and `restore_scans` registers them again on startup. The 6 h (since the last press)
  stays as it was and keeps counting while the bot is off; scans that ran out meanwhile are greyed out
  then. Rescan fetches the upload from its Discord link again, and asks for a new upload once that has
  run out. Scans posted before this fix weren't kept, so their buttons still fail after the restart
  that installs it.

## C. Build payment, queue, resume and share (`bot.py` `start_build` and build handlers, `remote_build.py` build/share, `build_queue.py`)

Tests for this section: `tests/test_build_edge_cases.py`.

- [x] **1. Pressing Build it twice gives a free build or a free token** (checked). `ticket.built`
  is only set after `_start_build` returns (bot.py ~1331-1351), which can be minutes when queued.
  Queued: the second press gets "you already have a build waiting" and `give_back` refunds the
  scan's token. Two free accounts: two builds for one token.
  Fixed: the scan's ticket is reserved (`built`) before `_start_build` and released if the build
  doesn't start; a second press while it starts or waits is refused before any token is taken, and
  so is any new build while the member already has one in the queue.
- [x] **2. A restart loses the queue, jobs and started_by with no refund.** Tokens are taken before
  joining the queue (bot.py ~1334); `BuildQueue`, `jobs`, `started_by`, `open_tickets` are
  memory-only (bot.py ~172-175). No build/scan view is re-registered (no `add_view` outside buy.py),
  so Cancel, Leave queue, Save & share fail after a restart and progress cards stay on "building".
  At least refund queued paid builds (persist the queue or the charges).
  Fixed: `data/build_state.json` (`BuildLedger`) keeps paid builds that haven't started, running
  builds' progress cards and `started_by`. On startup (`recover_builds`) those tokens are given back
  with a ping in the channel, the cards say the restart stopped the build (`/resume` carries on),
  and `started_by` comes back. Cancel (`add_view` per account), Save & share and Leave queue
  (`DynamicItem`s named by run folder / queue place) keep answering after a restart.
  Fixed since: paid scans that weren't built yet (`open_tickets`) are kept in the same file, so their
  token still covers the member's next `/scan` or that scan's Build it. No expiry: a token that was
  paid for is kept until it's used, as it was before a restart. A queued build and its scan are never
  both refunded. Scan buttons: see 28.
- [x] **13. `/resume` with nothing to resume may start an empty build that wipes slot 3.**
  bot.py ~3333 calls `start_build(Layout(), pay=False)` when `mine()` is empty (paying member after
  a restart, or who never built). No empty-layout check was found, so preflight would press
  Remove All and auto-share a junk base. Reproduce, then refuse empty layouts / reply directly.
  Fixed (reproduced first: setup ran on an empty layout): `/resume` replies directly ("You don't
  have a build to carry on with", busy, out of use) and `start_build` refuses empty layouts.
- [x] **14. `/resume` while a build is still running** queues a replay of it: `last_stopped()`
  (remote_build.py ~560) doesn't know the run is live, so it runs again afterwards and shares twice.
  Fixed: `BuildService.live_run` marks the running build (not "stopped"), and `/resume` on a busy
  account says to try again once it's done instead of queueing.
- [x] **15. `/resume` after slot 3 was disturbed places pieces wrongly.** A failed preflight (Remove
  All pressed) or a replay/layout-link capture (`_leave_edit_mode`, navigate.py ~142-153, ~215)
  puts placed pieces back in the tray without a new run folder; the resume assumes they're on the map.
  Fixed: each account records what slot 3 holds (`<out_root>/slot3.json`): a build sets it, a
  preflight's Remove All and a replay or layout-link capture clear it (a saved build survives a
  capture). `/resume` refuses with a plain message, and so does `preflight_resume` (a resume that
  waited in the queue).
  Fixed since: the watchdog finding the game closed (`heal`) puts an unsaved build in doubt, as the
  game only sometimes keeps it. The next `/resume` or Save & share then opens slot 3 and compares the
  tiles with something on them with those before the game closed (`slotcheck.py`: the run's last
  picture, `stopped.png` or `final.png`, and its log). The same: it carries on. Different: it's refused
  and slot 3 counts as cleared. Can't tell: it's refused, nothing changes, and it can be tried again.
  A build that stops because the game closed notes it at once, so it's checked even if someone opens
  the game before the watchdog looks. Rules (2026-12-24): the member is pinged when a problem
  stops their build, and if the check finds the pieces gone, whoever paid gets the token back, once
  (`BuildLedger.payers`, `refund_lost`), unless the build was saved. A stopped build that another
  build or a replay clears first isn't refunded.
  Neither takes the account out of use, and a saved build isn't checked. The tolerances were chosen on
  the simulated editor and still need a try on the real game. Reload game after a disconnect doesn't clear it: a build that
  disconnects part way already carries on after a reload, relying on the pieces still being there.
- [x] **16. An old Save & share button (up to 6 h, bot.py ~1794) saves whatever is in slot 3 now**,
  and `remember_link` (bot.py ~1861) links the old layout to the new base's link.
  Fixed: the button names its build's run folder and only saves while slot 3 still holds that
  build (checked once the account is reserved); otherwise it says the build isn't in the game any
  more. Its layout, title and picture come from the run folder.
- [x] **17. Every share failure takes the account out of use** (checked), including `NotFinished`
  "no room for leftovers" (remote_build.py ~239-260), a layout problem. The message says press
  Save & share, which then refuses (bot.py ~1833). Queued members for that account wait forever
  with their token spent (`reserve()` fails in `pump_queue`, bot.py ~1535) until `/fixed`.
  Fixed: `NotFinished` becomes `LayoutNotFinished` and doesn't flag the account; the member gets a
  plain message and the owner a DM. `pump_queue` drops queued requests whose every account is out
  of use, pinging them in the channel with their token given back.
- [x] **19. Progress message or channel deleted mid-build: the result is never posted.** The final
  `status.edit` / `status.channel.send` calls (bot.py ~1726-1774) have no error handling; NotFound
  aborts before the result (and any Save & share button) is sent.
  Fixed: a failed card edit is posted in the channel instead, and if the channel is gone the
  result (with its buttons) or how the build ended goes to the member by DM.
- [x] **22. Any whitelisted member can cancel, resume or share another member's build.** For
  non-paying members `mine()` returns every account they can use (bot.py ~1282), contradicting
  "Only whoever started it can cancel".
  Fixed: `mine()` gives everyone only the accounts whose newest build they started; bot admins
  (WHITELIST_ADMINS) and the owner (BUILD_USER_IDS) can still act on any build.

## D. Emulator, watchdog and operations (`device.py`, `remote_build.py` watchdog, `pace.py`, `mumu_ipc.py`)

- [x] **18. Game popups aren't noticed by the watchdog.** `probe` only checks the game process
  (device.py ~112). Maintenance break, "update required", "logged in elsewhere" count as online:
  no admin DM, and every queued build fails in preflight with "problem on the bot's side" and loses
  its place. Also check `reload_if_disconnected` pressing any "reload" button.
  Fixed: `navigate.BLOCKING` spots the three popups (by Android text, or a picture in data/ui/ once
  captured: blocked_maintenance.png, blocked_update.png, blocked_other_device.png); the account
  shows as "stuck on a popup", admins get a DM, the queue keeps its place, and only the Reload
  button itself is pressed, never on those popups.
- [x] **20. Two accounts filling at once share one set of pace settings** (pace.py ~81-90):
  pauses can stick on the slow set or run fast; between `PACE.clear()` and `PACE.update()` another
  thread can hit `KeyError` (e.g. autobuild.py ~187). Make pace per account (or lock it).
  Fixed: the slow set applies only to the thread (so the account) that's filling; the shared
  settings are never changed while running. The timings are the same.
- [x] **21. Nothing cleans up disk space** (checked: `out/builds` is 20 GB). Full disk: `build.log`
  writes fail mid-build, `cv2.imwrite` fails silently. Add retention for `out/builds` debug folders
  and a free-space check before a build.
  Fixed: the watchdog deletes runs' `debug/` folders (20.3 of the 21 GB) once a day after
  KEEP_DEBUG_DAYS (14), never each account's newest run or slot 3's; everything else in a run folder
  stays. No build starts with under MIN_FREE_GB (2) free, and admins get a DM.
- [x] **29. `data/members.json` is tracked in git** (checked). A pull on the bot's machine can
  overwrite live data; a conflict marker in any data file stops the bot starting (SystemExit).
  Untrack it (keep the file) and add it to .gitignore.
  Fixed: untracked on main (file kept on disk) and added to .gitignore.
- [x] **D-extra. Hangs and the watchdog.** No overall build deadline; MuMu IPC calls have no
  timeout; Cancel is only checked between pieces; the watchdog skips busy accounts. `heal`
  (remote_build.py ~366) doesn't catch `TimeoutExpired`, aborting the round for other accounts.
  Fixed: a build that logs nothing for 15 minutes is ended (the member and admins are told; an
  account whose thread still hangs isn't used until it lets go). MuMu library calls give up after 10
  s and adb takes over. Each account's check has a time limit and its own error handling, so one
  can't stop the round.
- [x] **D-extra 2. A replay scan's token is lost if finding an account fails.** In `replay_scan`
  (bot.py) the token was taken before the reply was deferred and an account chosen or queued for;
  an error there only gave it back when the capture had started.
  Fixed: any error (or the bot stopping) before the capture gives the token back and says so.

## E. Input parsing (`layoutcode.py`, `replay.py`, `frames.py`, `layout.py`, `checks.py`, `/build` and `/scan` argument handling)

- [x] **23. Codes and links pasted slightly wrong are rejected.** Editor codes in backticks or
  quotes (mobile "Copy Text" keeps the backticks) get "they start with BB1." (layoutcode.py ~40-66).
  Replay links without `https://` or with a trailing comma (replay.py ~67, ~70). A layout link in
  `replay_link` gets battle-log steps instead of "layout links can't be scanned" (bot.py ~963).
  `replay_link` plus `image2` silently ignores the images; `image2` without `image` shows generic help.
  Fixed: codes are found inside backticks, quotes or a whole link; replay (and layout) links work
  without https:// and with punctuation around them; a layout link in `replay_link` gets told what
  it is and what to do with it, before any token; images with a `replay_link` are refused instead of
  ignored, and `image2` alone is scanned.
- [x] **24. Unhelpful file messages.** HEIC/PDF renamed to .jpg: the error includes the server temp
  path (frames.py ~22, ~40). No extension: "Unsupported file type ``" (bot.py ~354) without the
  accepted types. `/build` with a PNG attached: a raw utf-8 decode error.
  Fixed: no path in any message, every one lists the accepted types, and `/build` says to `/scan` a
  picture first.
- [x] **25. Screen recordings are only read in their first 4 s** (frames.py ~31). A recording that
  starts in the battle log gets "couldn't find the grid" with screenshot advice. NaN fps from VFR
  phone recordings may crash `int(nan)`.
  Fixed: when the village isn't in view the search goes on through the first 60 s, one frame per 4 s
  (at most 15 reads); a frame rate that makes no sense (NaN, 0, 90000) counts as 30.
- [x] **26. Malformed layout.json for `/build`.** Top-level list/null: `AttributeError`
  (layout.py ~57-70) → "The application did not respond". Non-string `type`: unhashable TypeError in
  `checks.problems` (checks.py ~26). Non-string title breaks `escape_markdown` (bot.py ~1449).
  Titles over ~245 chars overflow the 256-char embed title (looks.py ~149). No size check before
  reading the attachment.
  Fixed: `Layout.from_dict` checks the shape and types and says what's wrong; an odd title, level or
  confidence counts as not given; names are cut to 80 characters and every embed title to 256; files
  over 512 KB aren't read.
- [x] **27. `/build code` has no piece limit and no TH19 limit check.** The Activity caps at
  `MAX_PIECES`; `/build code` doesn't, and a small code can inflate to millions of pieces that
  `checks.problems` walks on the event loop. `checks.over_limits` only runs for editor builds
  (bot.py ~485), so `/build` and Build it can build pieces the account doesn't have.
  Fixed: a code may unpack to 64 KB and `MAX_PIECES` (1500, shared with the Activity and
  layout.json); `over_limits` runs in `start_build` for every new build, before a token is taken
  (`/resume` is exempt). So a lower Town Hall base with Cannons, Archer Towers or Scattershots is
  now refused up front.
- [x] **E-extra. `/addbase` (admin).** 20 links can exceed the 15-min interaction (final
  `followup.send`, bot.py ~3166, unhandled); `DecompressionBombError` isn't caught in `_as_png`
  (bot.py ~3017).
  Fixed: a final reply that fails goes to the admin by DM; a decompression bomb gets "far too big".
