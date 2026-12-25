from types import SimpleNamespace

import pytest

from basebot import looks
from basebot.autobuild import BuildReport, StepResult
from basebot.layout import Building, Layout
from basebot.remote_build import BuildOutcome, Progress


def fields(e):
    return {f.name: f.value for f in e.fields}


def test_bar():
    assert looks.bar(0, 10) == "▱" * 10
    assert looks.bar(0.5, 10) == "▰" * 5 + "▱" * 5
    assert looks.bar(2, 4) == "▰" * 4  # clamped


def test_scan_card_counts_by_kind_and_warns_without_a_town_hall():
    layout = Layout([Building("x_bow", 1, 1), Building("wall", 5, 5), Building("wall", 6, 5),
                     Building("gold_mine", 10, 10)])
    e = looks.scan_embed(layout, "My base", can_build=True)
    f = fields(e)
    assert "My base" in e.title and "**4**" in e.description and "No Town Hall" in e.description
    assert f["\N{SHIELD} Defences"] == "**1**" and f["\N{BRICK} Walls"] == "**2**"
    assert f["\N{CROWN} Town Hall"] == "none"
    assert e.image.url == "attachment://blueprint.png" and "Build it" in e.footer.text
    with_th = looks.scan_embed(Layout([Building("town_hall", 20, 20)]), "x")
    assert "No Town Hall" not in with_th.description


def test_progress_card_shows_bar_stage_and_time_left():
    p = Progress(done=100, total=400, placed=95, problems=5, started=1000.0)
    e = looks.progress_embed("Base", p, account="account_one", now=1000.0 + 400)  # 4 s a piece
    f = fields(e)
    assert "17%" in e.description and "**100** of 400" in e.description  # of the whole build, fill included
    assert f["\N{WHITE HEAVY CHECK MARK} On target"] == "**95**"
    assert f["\N{STOPWATCH} Elapsed"] == "7 min"
    assert f["\N{HOURGLASS WITH FLOWING SAND} Left"] == f"about {300 * 4 // 60 + looks.FILL_MINUTES} min"
    assert "account_one" in e.footer.text
    p.stage, p.filled = "fill", 12
    e = looks.progress_embed("Base", p, now=2000.0)
    assert "**12** traps" in e.description and fields(e)["\N{HOURGLASS WITH FLOWING SAND} Left"] == "about 3 min"
    assert "Getting the game ready" in looks.progress_embed("Base", None).description


def test_result_card_groups_what_to_place_by_hand():
    steps = [StepResult("x_bow", 1, 1, "placed")] * 8 + [StepResult("wall", 2, 2, "misplaced")]
    left = ["Wall at (3, 4): refused: the spot is taken", "Wall at (5, 4): refused: the spot is taken",
            "Hero Hall (meant for (1, 2)): put in free space, move it"]
    filled = [StepResult("bomb", 1, 1, "placed")] * 3 + [StepResult("x_bow", -1, -1, "not_found")]
    outcome = BuildOutcome(BuildReport(steps), "", None, b"", b"", 34.0, left, filled)
    e = looks.result_embed("Base", outcome)
    f = fields(e)
    assert "**8** of 9 on target" in e.description and "34 min" in e.description
    assert f["\N{HAMMER AND WRENCH} Place by hand (3)"].startswith("\N{BULLET} Wall at (3, 4)")  # few: with spots
    grouped = fields(looks.result_embed("Base", BuildOutcome(BuildReport(steps), "", None, b"", b"", 34.0, left * 3)))
    assert grouped["\N{HAMMER AND WRENCH} Place by hand (9)"].startswith("Wall ×6 · Hero Hall ×3")  # many: grouped
    assert "\N{LEFT-POINTING MAGNIFYING GLASS} Worth a look (1)" in f
    assert f["\N{PACKAGE} Put in free space (3)"] == "Bomb ×3"
    assert f["\N{NO ENTRY SIGN} No room left for"] == "X-Bow"
    assert e.colour == looks.GOOD  # 3 to place by hand: still clean
    many = BuildOutcome(BuildReport(steps), "", None, b"", b"", 34.0, left * 3, [])
    assert looks.result_embed("Base", many).colour == looks.CHECK
    assert looks.result_embed("Base", BuildOutcome(BuildReport(), "", None, b"", b"", 2.0)).description.startswith(
        "Finished")


def test_long_lists_fit_in_a_field():
    left = [f"Building {i} at (1, 1): refused" for i in range(300)]
    e = looks.result_embed("Base", BuildOutcome(BuildReport([StepResult("wall", 1, 1, "placed")]), "", None,
                                                b"", b"", 1.0, left))
    assert all(len(f.value) <= 1024 for f in e.fields)


def test_accounts_card():
    p = Progress(done=50, total=100)
    e = looks.accounts_embed([("main", "building", p), ("alt", "free", None), ("third", "busy", None)])
    f = fields(e)
    assert "18%" in f["main"] and "Free" in f["alt"] and "Busy" in f["third"]


def test_accounts_card_shows_offline_and_closed_games():
    e = looks.accounts_embed([("main", "offline", "MuMu instance 0 isn't running"),
                              ("alt", "no_game", "the game isn't open"), ("third", "free", None)])
    f = fields(e)
    assert "Offline" in f["main"] and "isn't running" in f["main"]
    assert "Game closed" in f["alt"] and "Free" in f["third"]


def test_the_bar_never_sits_at_100_while_the_traps_go_in():
    p = Progress(done=447, total=447, placed=447, stage="walls")
    seen = [looks.done_share(p)]
    p.stage = "fill"
    for p.filled in (0, 20, 40, looks.FILL_PIECES, looks.FILL_PIECES + 30):  # leftovers can go past it
        seen.append(looks.done_share(p))
    assert seen == sorted(seen) and 0.6 < seen[0] < 0.8 and seen[-1] == 0.99
    e = looks.progress_embed("Base", p)
    assert "99%" in e.description and fields(e)["\N{HOURGLASS WITH FLOWING SAND} Left"] == "under a minute"
    assert "100%" not in p.line() and "traps and leftovers" in p.line()


def test_time_left_doesnt_take_the_quick_walls_for_the_pace_of_the_rest():
    p = Progress(done=300, total=447, started=1000.0)  # walls laid in runs: 300 in 2 min
    assert looks.eta_seconds(p, 1120.0) == pytest.approx(147 * looks.SECONDS_PER_PIECE + looks.FILL_MINUTES * 60)
    p.started = 0.0  # a slow emulator: its own pace counts
    assert looks.eta_seconds(p, 1200.0) == pytest.approx(147 * 4 + looks.FILL_MINUTES * 60)


def test_only_admins_are_told_to_label_tray_pictures():
    outcome = BuildOutcome(BuildReport([StepResult("wall", 1, 1, "placed")]), "", None, b"", b"", 20.0,
                           [], [], unrecognised=1)
    name = "\N{BLACK QUESTION MARK ORNAMENT} Not recognised (1)"
    member, admin = (fields(looks.result_embed("Base", outcome, admin=a))[name] for a in (False, True))
    assert "autobuild" not in member and "Place them by hand" in member and "autobuild calibrate" in admin


def test_result_card_mentions_cards_it_couldnt_name():
    outcome = BuildOutcome(BuildReport([StepResult("wall", 1, 1, "placed")]), "", None, b"", b"", 20.0,
                           [], [], unrecognised=1)
    e = looks.result_embed("Base", outcome)
    assert "\N{BLACK QUESTION MARK ORNAMENT} Not recognised (1)" in fields(e)
    assert e.colour == looks.CHECK  # something's left to do by hand


def test_result_card_carries_the_share_link_and_what_went_down_to_save_it():
    steps = [StepResult("x_bow", 1, 1, "placed")] * 8
    left = ["Hero Hall at (41, 9): no room", "Cannon (meant for (3, 4)): put in free space, move it"]
    outcome = BuildOutcome(BuildReport(steps), "", None, b"", b"", 12.0, left, [], unrecognised=1)
    link = "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AAAAA"
    e = looks.result_embed("Base", outcome, "main", link=link, leftovers=["unrecognised card"] * 2, auto=True)
    f = fields(e)
    assert link in e.description and "Open it in Clash of Clans" in e.description
    # a few pieces to place by hand are listed with their spots, not just their names
    assert f["\N{HAMMER AND WRENCH} Place by hand (2)"] == "\N{BULLET} " + "\n\N{BULLET} ".join(left)
    assert f["\N{INBOX TRAY} Put down so the game would save (2)"].startswith("unrecognised card ×2")
    assert "went down in free space" in f["\N{BLACK QUESTION MARK ORNAMENT} Not recognised (1)"]
    assert e.colour == looks.GOOD and e.footer.text == "Account main · Saved and shared"

    failed = looks.result_embed("Base", outcome, share_error="The spanner menu didn't open.", auto=True)
    assert "spanner menu" in fields(failed)["\N{WARNING SIGN} Not saved yet"]
    assert failed.colour == looks.CHECK and failed.footer.text == "Not saved yet"
