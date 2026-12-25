"""Buildings a scan missed: named on the scan card, in the editor and on the result card, and
never counted as on target (a base with its Army Camp in a corner once said "100%")."""

import json
from collections import Counter
from types import SimpleNamespace

from basebot import checks, looks, voice
from basebot.autobuild import BuildReport, StepResult
from basebot.catalogue import GRID_SIZE, TH19_MAX, WALL_MAX, get_type
from basebot.layout import Building, Layout
from basebot.remote_build import BuildOutcome, summarise

PUZZLE = "\N{JIGSAW PUZZLE PIECE}"
BY_HAND = "\N{HAMMER AND WRENCH} Place by hand"


def full(**less) -> Layout:
    """A full TH19 base, short of ``less``: packed in rows, biggest pieces first, so nothing overlaps."""
    counts = {**TH19_MAX, "wall": WALL_MAX}
    out, x, y, row = [], 0, 0, 4
    for key in sorted(counts, key=lambda k: -get_type(k).size):
        size = get_type(key).size
        for _ in range(counts[key] - less.get(key, 0)):
            if x + size > GRID_SIZE:
                x, y, row = 0, y + row, size
            out.append(Building(key, x, y))
            x += size
    assert not checks.problems(Layout(out))
    return Layout(out)


def fields(e) -> dict:
    return {f.name: f.value for f in e.fields}


def outcome(layout, filled=(), bad=None, left=()) -> BuildOutcome:
    """A finished build of ``layout``; ``bad``: {type: status} for its first piece of that type."""
    bad = dict(bad or {})
    steps = [StepResult("mortar" if b.type == "multi_mortar" else b.type, b.x, b.y, bad.pop(b.type, "placed"))
             for b in layout.buildings]
    return BuildOutcome(BuildReport(steps), "", None, b"", b"", 12.0, list(left),
                        [StepResult(k, 1, 1, "placed") for k in filled], 0, layout)


def test_missing_names_what_a_full_base_has_and_the_scan_does_not():
    assert not checks.missing(full())
    assert not checks.missing(full(hidden_tesla=4))  # can't be seen in a screenshot
    gone = checks.missing(full(army_camp=1, x_bow=2, wall=6))
    assert gone == Counter(army_camp=1, x_bow=2, wall=6)
    assert checks.tally(gone) == "3 buildings, 6 walls"
    assert checks.tally(Counter(wall=1)) == "1 wall" and checks.tally(Counter(x_bow=1)) == "1 building"


def test_scan_card_lists_missed_buildings():
    e = looks.scan_embed(full(army_camp=1, x_bow=2, wall=6), "Base", can_build=True, editor=True)
    text = fields(e)[f"{PUZZLE} Missing (3 buildings, 6 walls)"]
    assert "Army Camp" in text and "X-Bow ×2" in text and "free space" in text and "**Edit**" in text
    assert e.colour == looks.CHECK and e.footer.text.startswith("Add what's missing")
    whole = looks.scan_embed(full(), "Base", can_build=True)
    assert not any(PUZZLE in f.name for f in whole.fields)
    assert whole.colour == looks.SCAN and whole.footer.text.startswith("Check it")
    walls = looks.scan_embed(full(wall=4), "Base", can_build=True)  # listed, but no alarm
    assert f"{PUZZLE} Missing (4 walls)" in fields(walls) and walls.colour == looks.SCAN


def test_scan_card_asks_whether_it_is_a_th19_base_when_a_lot_is_missing():
    """A scan leaves out what TH19 doesn't have, so a lower Town Hall reads as a base with holes."""
    few = Layout([Building("town_hall", 20, 20), Building("gold_mine", 1, 1)])
    e = looks.scan_embed(few, "Base", can_build=True)
    [text] = [v for k, v in fields(e).items() if PUZZLE in k]
    assert "Only **2**" in text and "Town Hall 19" in text and e.footer.text.startswith("Check it")


def test_result_card_does_not_call_a_base_with_missed_buildings_perfect():
    done = outcome(full(army_camp=1, wall=2), filled=["army_camp", "wall", "wall"] + ["bomb"] * 8)
    e = looks.result_embed("Base", done, link="https://link", auto=True)
    f = fields(e)
    n = len(done.report.steps)
    assert f"**{n}** of {n + 3} on target" in e.description and "**99%**" in e.description
    assert "Army Camp" in f[f"{PUZZLE} Not on the blueprint (1 building, 2 walls)"]
    assert BY_HAND not in f  # it isn't "Nothing"
    assert f["\N{PACKAGE} Put in free space (8)"] == "Bomb ×8"
    assert any(line in e.description for line in voice.BUILT_NEARLY)

    e = looks.result_embed("Base", outcome(full(), filled=["bomb"] * 8), link="https://link", auto=True)
    assert "**100%**" in e.description and fields(e)[BY_HAND].startswith("Nothing")
    assert any(line in e.description for line in voice.BUILT)


def test_pieces_the_blueprint_had_are_not_called_missed():
    # its own X-Bow missed its spot and went in free space: that's "Place by hand"
    done = outcome(full(), filled=["x_bow"], bad={"x_bow": "failed"})
    assert not checks.unplanned(done.layout, done.report.steps, done.filled)
    # one landed off its spot and another went down in the fill (a Workshop, 2026-12-23)
    done = outcome(full(), filled=["workshop"], bad={"workshop": "misplaced"})
    assert not checks.unplanned(done.layout, done.report.steps, done.filled)
    # the game's tray calls a Multi Mortar a Mortar
    done = outcome(full(multi_mortar=1), filled=["mortar"])
    assert checks.unplanned(done.layout, done.report.steps, done.filled) == Counter(mortar=1)
    # no layout to compare with (the fill on its own): nothing to say
    assert not checks.unplanned(None, [], done.filled) and not checks.unplanned(Layout([]), [], done.filled)


def test_what_saving_put_down_counts_too():
    done = outcome(full(barracks=1))
    e = looks.result_embed("Base", done, link="https://link", leftovers=["Barracks", "unrecognised card"], auto=True)
    assert "Barracks" in fields(e)[f"{PUZZLE} Not on the blueprint (1 building)"]


def test_the_share_card_and_history_get_the_same_numbers(tmp_path):
    import basebot.bot as botmod

    done = outcome(full(army_camp=1), filled=["army_camp"])
    n = len(done.report.steps)
    now = botmod.build_numbers(done)
    assert (now.on_target, now.pieces, now.minutes) == (n, n + 1, 12.0)

    done.layout.save(tmp_path / "layout.json")  # read back from its folder (Save & share, after a restart)
    (tmp_path / "report.json").write_text(done.report.to_json(), encoding="utf-8")
    (tmp_path / "filled.json").write_text(json.dumps([f.__dict__ for f in done.filled]), encoding="utf-8")
    (tmp_path / "outcome.json").write_text(json.dumps({"minutes": 12.0}), encoding="utf-8")
    svc = SimpleNamespace(run_dir=lambda run: tmp_path)
    assert botmod.saved_build(svc, "x")[3] == now
    (tmp_path / "filled.json").unlink()  # a build without a fill
    assert botmod.saved_build(svc, "x")[3].pieces == n


def test_summary_names_them():
    done = outcome(full(army_camp=1), filled=["army_camp"])
    text, left = summarise(done.layout, done.report, None, 12.0, done.filled)
    assert "Not on the blueprint (1 building): Army Camp" in text and not left


def test_percent_is_100_only_when_all_of_them_are():
    assert looks.percent(447, 447) == 100 and looks.percent(446, 447) == 99 and looks.percent(1, 2) == 50
    assert looks.bar(0.99, 10) == "\N{BLACK PARALLELOGRAM}" * 9 + "\N{WHITE PARALLELOGRAM}"


def test_editor_page_lists_missing_pieces():
    from basebot.editor import OUT, TEMPLATE

    for page in (TEMPLATE, OUT):  # the built page too: that's the one members get
        text = page.read_text(encoding="utf-8")
        for bit in ('id="missingList"', 'id="statMissing"', "function missingPieces", "function pickPiece"):
            assert bit in text, (page, bit)
