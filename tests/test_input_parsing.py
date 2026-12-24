"""Things pasted or uploaded slightly wrong: codes, links, files and recordings (ISSUES.md, section E)."""

import asyncio
import base64
import json
import zlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from basebot import checks, layoutcode, looks
from basebot.frames import _fps, best_replay_frame, load_image, replay_frames
from basebot.grid import GridNotFound
from basebot.layout import MAX_PIECES, Building, Layout
from basebot.layout_link import layout_link, layout_links
from basebot.pipeline import Scanner
from basebot.replay import is_layout_link, replay_link
from test_scan_errors import interaction
from test_tokens import ADMIN, ALICE, Attachment, base, make_bot, user

REPLAY = "https://link.clashofclans.com/en?action=OpenReplay&id=2-13805682661&version=19.32.22"
LAYOUT = "https://link.clashofclans.com/en?action=OpenLayout&id=TH16%3AWB%3AAAAABBBBCCCC_-"


def run(coro):
    return asyncio.run(coro)


# --- 23: codes and links ------------------------------------------------------------------

@pytest.mark.parametrize("wrap", ["{}", "`{}`", "```\n{}\n```", '"{}"', "'{}'", "“{}”", "<https://e.example/#{}>",
                                  "[Open](https://e.example/editor.html#{})", "`{}`."])
def test_codes_are_found_however_they_were_pasted(wrap):
    code = layoutcode.encode(Layout(title="My base", buildings=[Building("wall", 1, 2)]))
    got = layoutcode.decode(wrap.format(code))
    assert got.title == "My base" and [(b.type, b.x, b.y) for b in got.buildings] == [("wall", 1, 2)]


@pytest.mark.parametrize("wrap", ["{}", "{},", "`{}`", "<{}>", '"{}".', "({})", "look: {} !"])
def test_links_are_found_however_they_were_pasted(wrap):
    for link in (REPLAY, REPLAY.removeprefix("https://")):
        assert replay_link(wrap.format(link)) == REPLAY
    for link in (LAYOUT, LAYOUT.removeprefix("https://")):
        assert layout_link(wrap.format(link)) == LAYOUT and layout_links(wrap.format(link)) == [LAYOUT]


def test_other_hosts_still_arent_links():
    for bad in ("https://evil.example/link.clashofclans.com/en?action=OpenReplay&id=1-2",
                "https://x@link.clashofclans.com/en?action=OpenReplay&id=1-2",
                "https://notlink.clashofclans.com/en?action=OpenReplay&id=1-2",
                "https://link.clashofclans.com.evil.example/en?action=OpenReplay&id=1-2"):
        assert replay_link(bad) is None
    assert replay_link("link.clashofclans.com/en?action=OpenReplay&id=1;reboot") is None


def scan(bot, uid=ALICE, **kw):
    from basebot.bot import scan_command

    i = interaction(user(uid))
    run(scan_command(bot, i, kw.pop("image", None), **kw))
    return i.response.sent


def test_a_layout_link_in_replay_link_says_so_and_costs_nothing(tmp_path):
    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    [said] = scan(bot, replay_link=LAYOUT + ",")
    assert "layout link" in said and "`image`" in said and bot.tokens.balance(ALICE) == 1
    assert is_layout_link(LAYOUT) and not is_layout_link(REPLAY)


def test_images_with_a_replay_link_or_without_the_first(tmp_path, monkeypatch):
    import basebot.bot as botmod

    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    assert "one or the other" in scan(bot, replay_link=REPLAY, image2=Attachment())[0]
    seen = []

    async def send_scan(bot, interaction, images, *a, **kw):
        seen.append(images)
        return True

    monkeypatch.setattr(botmod, "send_scan", send_scan)
    shot = Attachment()
    scan(bot, image2=shot)
    assert seen == [[shot]]


# --- 24: files that can't be read ---------------------------------------------------------

def test_unreadable_files_never_show_a_path_and_list_what_works(tmp_path):
    for name, data in (("photo.jpg", b"\0\0\0 ftypheic"), ("empty.png", b""), ("clip.mp4", b"not a video")):
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError) as e:
            (best_replay_frame if name.endswith("mp4") else load_image)(path)
        assert str(tmp_path) not in str(e.value) and name not in str(e.value)
        assert "PNG" in str(e.value) and "MP4" in str(e.value)


def test_unsupported_types_list_what_works():
    from basebot.bot import scan_attachment

    for name, said in (("photo.heic", "`.heic`"), ("photo", "doesn't say what type")):
        with pytest.raises(ValueError) as e:
            run(scan_attachment(None, SimpleNamespace(filename=name, size=1), ""))
        assert said in str(e.value) and "JPG" in str(e.value) and "``" not in str(e.value)


class File:
    def __init__(self, data, filename="layout.json", size=None):
        self.data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.filename, self.size = filename, len(self.data) if size is None else size

    async def read(self):
        return self.data


def build(bot, uid=ALICE, **kw):
    i = interaction(user(uid))
    run(bot.tree.get_command("build").callback(i, **kw))
    return i.response.sent


# --- 26: malformed layout.json ------------------------------------------------------------

@pytest.mark.parametrize("data, said", [
    ([1, 2], "no list of buildings"), (None, "no list of buildings"), ({"buildings": 5}, "no list of buildings"),
    ({"buildings": ["wall"]}, "needs a type"), ({"buildings": [{"type": ["wall"], "x": 1, "y": 1}]}, "needs a type"),
    ({"buildings": [{"type": "wall", "x": None, "y": 1}]}, "whole numbers"),
    ({"buildings": [{"type": "wall", "x": float("nan"), "y": 1}]}, "whole numbers"),
    ({"buildings": [{"type": "wall", "x": float("inf"), "y": 1}]}, "whole numbers"),
    (b"\x89PNG\r\n\x1a\n\xff", "isn't a layout.json"), (b"[" * 200_000, "isn't a layout.json"),
    ({"buildings": [{"type": "wall", "x": 1, "y": 1}] * (MAX_PIECES + 1)}, "more pieces than a village"),
])
def test_a_bad_layout_json_gets_a_plain_answer(tmp_path, data, said):
    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    [text] = build(bot, layout=File(data))
    assert said in text and "codec" not in text and bot.tokens.balance(ALICE) == 1


def test_a_picture_or_a_huge_file_isnt_even_read(tmp_path):
    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    assert "`/scan` it first" in build(bot, layout=File(b"", "base.png"))[0]
    assert "too big" in build(bot, layout=File(b"", size=5_000_000))[0]


def test_odd_titles_levels_and_long_names():
    got = Layout.from_dict({"title": 7, "buildings": [{"type": "wall", "x": "1", "y": 2.0, "level": [], "confidence": "?"}]})
    assert got.title == "" and got.buildings == [Building("wall", 1, 2)]
    for e in (looks.progress_embed("x" * 300, None), looks.stopped_embed("\\*" * 200, "why"),
              looks.sharing_embed("x" * 300, 1), looks.scan_embed(base(), "x" * 300, [])):
        assert len(e.title) <= 256 and e.title.endswith("…")
    [line] = checks.problems(Layout(buildings=[Building("z" * 5000, 1, 1)]))
    assert len(line) < 100


# --- 27: too many pieces ------------------------------------------------------------------

def code_of(text):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return "BB1." + base64.urlsafe_b64encode(c.compress(text.encode()) + c.flush()).decode().rstrip("=")


def test_a_code_cant_unpack_to_millions_of_pieces():
    for text in ("\nwall:" + "AA" * 20_000_000, "\nwall:" + "AA" * (MAX_PIECES + 1)):
        with pytest.raises(layoutcode.BadCode, match="more pieces"):
            layoutcode.decode(code_of(text))
    assert len(layoutcode.decode(code_of("\nwall:" + "AA" * MAX_PIECES)).buildings) == MAX_PIECES


def test_every_new_build_checks_the_limits_before_taking_a_token(tmp_path):
    from basebot.bot import start_build

    bot, main = make_bot(tmp_path)
    bot.tokens.give(ALICE, 1)
    five = Layout(buildings=[Building("x_bow", 3 * i, 3) for i in range(5)])
    for uid in (ALICE, ADMIN):
        i = interaction(user(uid))
        assert not run(start_build(bot, i, five, "Five X-Bows"))
        assert "5 × X-Bow: a base can have 4" in i.response.sent[0]
    assert "a base can have 4" in build(bot, code=layoutcode.encode(five))[0]
    assert bot.tokens.balance(ALICE) == 1 and not main.busy


# --- 25: recordings -----------------------------------------------------------------------

def test_silly_frame_rates_count_as_30():
    assert [_fps(v) for v in (float("nan"), float("inf"), 0.0, 90000.0, 59.94)] == [30.0, 30.0, 30.0, 30.0, 59.94]


def recording(path, shades, fps=5, seconds=4):
    """A recording showing each grey shade (with some texture) for ``seconds``."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert out.isOpened()
    for shade in shades:
        frame = np.full((48, 64, 3), shade, np.uint8)
        frame[::8] //= 2
        for _ in range(fps * seconds):
            out.write(frame)
    out.release()
    return path


class Village(Scanner):
    """Finds the grid only in bright frames."""

    def __init__(self):
        super().__init__([])
        self.looked = 0

    def read_placed(self, frame, closeup=False):
        self.looked += 1
        if frame.max() < 150:
            raise GridNotFound("no lawn")
        return None, [], "lawn"

    def _finish(self, frame, grid, candidates, title):
        return SimpleNamespace(frame=frame, notes=[], layout=Layout())


def test_a_recording_that_starts_in_the_battle_log_is_looked_through(tmp_path):
    path = recording(tmp_path / "log_first.avi", [40, 40, 200])
    s = Village()
    assert s.scan(path).frame.max() > 150 and s.looked == 3
    assert s._village_frame(path).max() > 150
    path.unlink()  # not held open (Windows)


def test_the_search_through_a_recording_is_bounded(tmp_path):
    path = recording(tmp_path / "never.avi", [40] * 20)  # 80 s
    s = Village()
    with pytest.raises(GridNotFound, match="first 60 seconds"):
        s.scan(path)
    assert s.looked == 15
    assert s._village_frame(path).max() < 150  # with other screenshots: left out with a note, as before
    assert len(list(replay_frames(path, look_s=8))) == 2
    path.unlink()
