"""The pictures members get: the blueprint, their screenshot with what was read outlined, and the
finished base without the scenery round it."""

import asyncio
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import basebot.bot as botmod
from basebot import looks, render, shots
from basebot.autobuild import BuildReport, StepResult
from basebot.grid import VillageGrid
from basebot.layout import Building, Layout
from basebot.pipeline import ScanResult
from basebot.remote_build import BuildOutcome, BuildService

GRID = VillageGrid((600, 200), (930, 447.5), (600, 695), (270, 447.5))  # 15 px a tile
LAWN = (60, 160, 90)


def frame(w=1200, h=900):
    return np.full((h, w, 3), LAWN, np.uint8)


def opened(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)


def count(img, colour):
    return int((np.abs(img - render._hex(colour)).sum(axis=2) < 60).sum())


def base():
    return Layout([Building("town_hall", 20, 20), Building("x_bow", 5, 5), *[Building("wall", x, 12) for x in range(10, 30)]])


def test_the_village_is_cut_out_with_its_grid():
    cut, g = shots.village(frame(), GRID)
    assert cut.shape[1] < 760 and cut.shape[0] < 600  # not 1200 x 900
    assert np.allclose(np.array(g.right) - g.left, np.array(GRID.right) - GRID.left)  # the same size...
    assert g.left[0] == pytest.approx(30) and g.top[1] == pytest.approx(45)  # ...2 tiles of scenery beside it, 3 above
    wide, g = shots.village(frame(), GRID, 1600)
    assert wide.shape[1] == 1600 and g.tile_width_px == pytest.approx(15 * 1600 / cut.shape[1], rel=0.01)
    huge = VillageGrid(*[tuple(np.array(c) * 5) for c in (GRID.top, GRID.right, GRID.bottom, GRID.left)])
    assert shots.village(frame(6000, 4500), huge)[0].shape[1] == shots.MAX_WIDTH
    half, _ = shots.village(frame(600, 900), GRID)  # the right half is off the screenshot
    assert half.shape[1] == 360
    with pytest.raises(ValueError):
        shots.village(frame(200, 100), GRID)


def test_scan_outlines_show_what_was_read_and_what_was_unsure():
    sure = opened(shots.scan_picture(frame(), GRID, base()))
    assert count(sure, render.COLOURS["defense"]) > 50 and count(sure, render.COLOURS["wall"]) > 100
    assert count(sure, render.UNSURE_LINE) < 20
    lay = base()
    lay.buildings[1] = Building("x_bow", 5, 5, confidence=0.2)
    doubtful = opened(shots.scan_picture(frame(), GRID, lay))
    assert count(doubtful, render.UNSURE_LINE) > 100 and count(doubtful, render.COLOURS["defense"]) < 20


def test_targets_are_red_where_a_piece_may_have_missed_its_spot():
    lay = base()
    steps = [StepResult(b.type, b.x, b.y, "placed") for b in lay.buildings]
    assert count(opened(shots.targets_picture(frame(), GRID, lay, steps)), shots.OFF_TARGET) == 0
    assert "Every piece" in looks.targets_embed(steps, "t.jpg").description
    steps[1].status = "failed"
    assert count(opened(shots.targets_picture(frame(), GRID, lay, steps)), shots.OFF_TARGET) > 100
    e = looks.targets_embed(steps, "t.jpg")
    assert "**1**" in e.description and "red" in e.description and e.image.url == "attachment://t.jpg"


def test_labels_stay_on_the_picture_and_apart():
    img = np.zeros((300, 400, 3), np.uint8)
    out = shots._label(img, [(0, 10, "Dark Elixir Storage", "#ffffff"), (5, 12, "Pet House", "#ffffff"),
                             (399, 299, "X-Bow", "#ffffff")])
    assert out.shape == img.shape and out.any() and not img.any()


def test_blueprint_has_pictures_and_no_level_when_there_is_none(monkeypatch):
    names = []
    real = render._name_lines
    monkeypatch.setattr(render, "_name_lines", lambda name, *a: names.append(name) or real(name, *a))
    with_pictures = render.render_layout(Layout([Building("x_bow", 5, 5), Building("town_hall", 20, 20, 19),
                                                 Building("seasonal_defense", 30, 30)]))
    assert names == ["X-Bow", "Town Hall 19", "Seasonal Defense"]  # it said "L?" under every name
    monkeypatch.setattr(render, "_picture", lambda *a: None)  # no sprites here: names only
    assert render.render_layout(Layout([Building("x_bow", 5, 5)])).size == with_pictures.size


def test_every_building_reads_back_from_a_blueprint_with_pictures():
    from test_missing import full

    lay = full()
    tiles = render.read_blueprint(render.render_layout(lay))
    want = {}
    for b in lay.buildings:
        want.update({(b.x + i, b.y + j): render.get_type(b.type).category for i in range(b.size) for j in range(b.size)})
    assert tiles == want


def test_scan_reply_has_both_pictures_or_just_the_blueprint(monkeypatch, tmp_path):
    from test_plain_answers import Picture
    from test_shop import ALICE, make_shop
    from test_topup import Clicker

    bot, shop, api, guild = make_shop(tmp_path)
    result = ScanResult(frame=frame(), grid=GRID, layout=base())
    bot.scanner = SimpleNamespace(scan=lambda path, title="": result, corner_model=None)

    def reply():
        who = Clicker(ALICE, guild)
        assert asyncio.run(botmod.send_scan(bot, who, Picture(), "Base"))
        return next(kw for _, kw in who.replies if "embed" in kw or "embeds" in kw)

    kw = reply()
    assert [f.filename for f in kw["files"]] == ["blueprint.png", "outlines.jpg"]
    assert [e.image.url for e in kw["embeds"]] == ["attachment://blueprint.png", "attachment://outlines.jpg"]
    monkeypatch.setattr(shots, "scan_picture", lambda *a: 1 / 0)  # never the end of a scan
    kw = reply()
    assert kw["file"].filename == "blueprint.png" and "embeds" not in kw


def test_result_pictures_are_the_village_and_fall_back_to_the_whole_screenshot(tmp_path):
    whole = io.BytesIO()
    Image.fromarray(frame()[:, :, ::-1]).save(whole, "PNG")
    lay = base()
    steps = [StepResult(b.type, b.x, b.y, "placed") for b in lay.buildings]
    run = tmp_path / "20261225-120000"
    run.mkdir()
    lay.save(run / "layout.json")
    done = BuildOutcome(BuildReport(steps), "", run, whole.getvalue(), b"overlay", 12.0, [], [], 0, lay, GRID)
    picture, targets = botmod.result_pictures(done)
    assert opened(picture).shape[1] < 760 and opened(targets).shape[1] == shots.LINES_WIDTH
    svc = BuildService(out_root=tmp_path)
    assert botmod.card_picture(svc, run.name, b"whole") == picture  # the share card, also after a restart
    assert botmod.card_picture(svc, "20261101-120000", b"whole") == b"whole"  # an old build
    done.grid = None
    assert botmod.result_pictures(done) == (whole.getvalue(), b"overlay")
    done.grid, done.final_png = GRID, b"not a picture"
    assert botmod.result_pictures(done) == (b"not a picture", b"overlay")
