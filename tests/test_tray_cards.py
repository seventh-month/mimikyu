"""Naming the cards in the tray: a card cut out of it a few pixels to the side is still that card."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import basebot.tray as traymod
from basebot.autobuild import AutoBuilder, StepResult, UnlabelledIcons, without_a_card
from basebot.cli import cmd_label
from basebot.tray import IconLibrary, Slider, find_tray, same_card, signature, similarity

from test_autobuild import FakeEditor, make_library  # noqa: F401
from test_autobuild import blank_editor, edit_mode, grid  # noqa: F401

NAMES = {0: "wall", 3: "town_hall", 5: "x_bow"}


def cut(frame, card, dx):
    """The card's picture as if find_tray had put the card ``dx`` px to the side."""
    return type(card)(card.x0 + dx, card.x1 + dx, card.y0, card.y1).icon(frame)


@pytest.mark.parametrize("dx", [-12, -7, 7, 12])
def test_a_card_cut_a_little_to_the_side_is_still_known(tmp_path, edit_mode, monkeypatch, dx):  # noqa: F811
    # The builds of 2026-12-21 and 12-23 had pictures of the Hero Hall and B.O.B's Hut, cut 4-7 px
    # apart from the cards in the tray, and called them unknown: the base went without.
    lib = make_library(tmp_path, edit_mode, NAMES)
    cards = find_tray(edit_mode).cards
    got = {i: lib.classify(cut(edit_mode, cards[i], dx))[0] for i in range(1, len(cards) - 1)}
    assert got == {i: NAMES.get(i) for i in got}  # and the unlabelled ones still match nothing
    monkeypatch.setattr(traymod, "SLID_THRESHOLD", 9)
    if abs(dx) > 7:
        assert None in (lib.classify(cut(edit_mode, cards[i], dx))[0] for i in (3, 5))  # as it was


def test_sliding_scores_like_similarity_and_shortlists(edit_mode, monkeypatch):  # noqa: F811
    sigs = [signature(c.icon(edit_mode)) for c in find_tray(edit_mode).cards]
    monkeypatch.setattr(traymod, "SLIDE", 0)
    want = [max(similarity(sigs[0], s), 0) for s in sigs]
    assert np.allclose(Slider(sigs).scores(sigs[0]), want, atol=1e-3)
    monkeypatch.setattr(traymod, "SLIDE", 6)
    many = [s for s in sigs for _ in range(4)]  # more than the shortlist: the best are still found
    scores = Slider(many).scores(sigs[2])
    assert scores.argmax() // 4 == 2 and scores.max() > 0.99 and (scores > 0).sum() <= Slider.SHORTLIST
    assert not same_card(sigs[0], []) and Slider([]).scores(sigs[0]).size == 0


def test_the_same_card_isnt_saved_for_labelling_again(tmp_path, edit_mode):  # noqa: F811
    cards = find_tray(edit_mode).cards
    make_library(tmp_path, edit_mode, {0: "wall"})
    (tmp_path / "wall" / "card_000.png").rename(tmp_path / "wall" / "card_140.png")
    store = UnlabelledIcons(IconLibrary(tmp_path))
    first = store.add(cards[4].icon(edit_mode))
    assert first.name == "card_141.png"  # a number no labelled picture has either
    for dx in (-10, 10):
        assert store.add(cut(edit_mode, cards[4], dx)) is None
        assert store.add(cut(edit_mode, cards[0], abs(dx))) is None  # labelled already
        assert UnlabelledIcons(IconLibrary(tmp_path)).add(cut(edit_mode, cards[4], dx)) is None
    assert store.add(cards[1].icon(edit_mode)).name == "card_142.png"


def test_labelling_never_replaces_another_picture(tmp_path, capsys):
    def pic(folder, n, shade):
        (tmp_path / folder).mkdir(exist_ok=True)
        cv2.imwrite(str(tmp_path / folder / f"card_{n:03d}.png"), np.full((8, 8, 3), shade, np.uint8))

    def shades():
        return {f"{p.parent.name}/{p.name}": int(cv2.imread(str(p))[0, 0, 0]) for p in tmp_path.glob("*/*.png")}

    def label(*pairs):
        cmd_label(SimpleNamespace(icons=str(tmp_path), pairs=list(pairs), csv=None))

    pic("_ignore", 4, 10), pic("_unlabelled", 4, 20), pic("_unlabelled", 9, 30)
    label("4", "ignore", "9", "mortar")
    assert shades() == {"_ignore/card_004.png": 10, "_ignore/card_010.png": 20, "mortar/card_009.png": 30}
    assert "card_004.png -> _ignore (as card_010.png)" in capsys.readouterr().out
    label("9", "x_bow")  # relabelled: moved
    assert "x_bow/card_009.png" in shades() and "mortar/card_009.png" not in shades()
    pic("mortar", 4, 40)
    label("4", "mortar")  # the number is in two folders, one of them this label's: nothing to move
    assert shades()["mortar/card_004.png"] == 40 and shades()["_ignore/card_004.png"] == 10


def test_a_lost_piece_doesnt_name_a_statue():
    # 2026-12-21: the Laboratory's card was known and dropped, but its landing wasn't seen, so it
    # counted as missing while one statue in the tray had no name.
    steps = [StepResult("laboratory", 4, 35, "not_found", note="none left in the tray"),
             StepResult("pet_house", 9, 9, "not_found", note="none left in the tray"),
             StepResult("x_bow", 9, 20, "not_found", note="none left in the tray"),
             StepResult("wall", 1, 1, "failed", note="refused")]
    filled = [StepResult("x_bow", 30, 30, "placed")]
    assert without_a_card(steps, filled, {"laboratory", "wall"}) == {"pet_house"}


def test_the_builder_remembers_every_card_it_named(tmp_path, edit_mode, grid, blank_editor):  # noqa: F811
    blank, tray = blank_editor
    labels = {0: "wall", 6: "bomb"}
    lib = make_library(tmp_path, edit_mode, labels)
    editor = FakeEditor(blank, grid, tray, {i: labels.get(i, "unknown") for i in range(len(tray.cards))},
                        counts={0: 1, 6: 1})
    builder = AutoBuilder(editor, lib, grid, wall_runs=False, log=lambda m: None)
    builder.read_tray()
    builder.fill()
    assert {"wall", "bomb"} <= builder.known_cards
