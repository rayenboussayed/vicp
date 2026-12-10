"""Edge-case tests for the film parser, fragments, VTT, writer and converter."""

from __future__ import annotations

import json

import pytest

from vicp.core.film.convert import film_to_timeline
from vicp.core.film.fragments import parse_fragment
from vicp.core.film.models import Clip, Film, MediaFragment, Track
from vicp.core.film.parser import parse_film
from vicp.core.film.vtt import parse_vtt
from vicp.core.film.writer import timeline_to_film
from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource


@pytest.mark.parametrize(
    ("src", "base", "start", "end", "track"),
    [
        ("a.mp4", "a.mp4", None, None, None),
        ("a.mp4#", "a.mp4", None, None, None),
        ("a.mp4#track=2", "a.mp4", None, None, 2),
        ("a.mp4#foo=bar", "a.mp4", None, None, None),
        ("a.mp4#t=,5", "a.mp4", None, 5.0, None),
        ("a.mp4#t=5", "a.mp4", 5.0, None, None),
        ("a.mp4#t=5,", "a.mp4", 5.0, None, None),
        ("a.mp4#t=,", "a.mp4", None, None, None),
        ("a.mp4#t=", "a.mp4", None, None, None),
        ("a.mp4#t=abc,xyz", "a.mp4", None, None, None),
        ("a.mp4#t=5,xyz", "a.mp4", None, None, None),
        ("a.mp4#t=xyz,5", "a.mp4", None, None, None),
        ("a.mp4#track=abc", "a.mp4", None, None, None),
        ("a.mp4#track=", "a.mp4", None, None, None),
        ("dir/a.mp4#t=1.23456,2.34567&track=3", "dir/a.mp4", 1.235, 2.346, 3),
        ("a.mp4#t=0,1&track=0", "a.mp4", 0.0, 1.0, 0),
    ],
)
def test_parse_fragment_edges(src: str, base: str, start: float | None, end: float | None, track: int | None) -> None:
    got_base, frag = parse_fragment(src)
    assert got_base == base
    assert frag == MediaFragment(start=start, end=end, track=track)


def test_fragment_duration_branches() -> None:
    assert MediaFragment().duration() is None
    assert MediaFragment(start=1.0).duration() is None
    assert MediaFragment(end=2.0).duration() is None
    assert MediaFragment(start=5.0, end=2.0).duration() == 0.0
    assert MediaFragment(start=1.0, end=2.5).duration() == 1.5


def test_parse_overrides_valid_and_partial_entries() -> None:
    data = [
        {
            "at": ".title",
            "n": 2,
            "t": [10, 20],
            "s": 1.5,
            "r": 30,
            "style": {"color": "red"},
            "text": "hi",
            "runs": [{"x": 1}],
            "lock": True,
            "split": {"at": 1},
            "fade": [0, 1],
            "volume": [[0, 0.5], [1, 1]],
        },
        "junk-entry",
        5,
        {"t": [1], "fade": [1], "volume": []},
        {"t": "bad", "fade": "bad", "volume": [[0], [1, 0.9], "junk"]},
        {},
    ]
    html = f"<section><video id='v' src='a.mp4' overrides='{json.dumps(data)}'></video></section>"
    clip = parse_film(html).tracks[0].clips[0]
    assert len(clip.overrides) == 4  # non-dict entries are skipped
    full = clip.overrides[0]
    assert full.at == ".title" and full.n == 2
    assert full.translate == (10.0, 20.0)
    assert full.scale == 1.5 and full.rotate == 30
    assert full.style == {"color": "red"} and full.text == "hi"
    assert full.runs == [{"x": 1}] and full.lock is True
    assert full.split == {"at": 1}
    assert full.fade == (0.0, 1.0)
    assert full.volume == [(0.0, 0.5), (1.0, 1.0)]
    short = clip.overrides[1]
    assert short.translate is None and short.fade is None and short.volume is None
    partial = clip.overrides[2]
    assert partial.translate is None and partial.fade is None
    assert partial.volume == [(1.0, 0.9)]
    empty = clip.overrides[3]
    assert empty.at is None and empty.n is None and empty.style == {} and empty.lock is False


@pytest.mark.parametrize("raw", ["not-json", '{"a": 1}', "123", '"text"', "null", "[]", "[1, 2]", ""])
def test_parse_overrides_malformed_or_non_list(raw: str) -> None:
    html = f"<section><video id='v' src='a.mp4' overrides='{raw}'></video></section>"
    assert parse_film(html).tracks[0].clips[0].overrides == []


def test_parse_overrides_missing_attr() -> None:
    film = parse_film("<section><video id='v' src='a.mp4'></video></section>")
    assert film.tracks[0].clips[0].overrides == []


def test_parser_style_px_units_and_junk() -> None:
    html = (
        "<section>"
        '<video id="px" src="a.mp4" style="left:10px; top:-5.5; width:100; height:junk; rotate:15deg"></video>'
        '<video id="plain" src="b.mp4" style="left: 42; top: 7.25; width: 640; height: 360; rotate: -30"></video>'
        '<video id="junk" src="c.mp4" style="no-colon-here; left:; top:12x; width: 10.5px"></video>'
        '<video id="nostyle" src="d.mp4"></video>'
        "</section>"
    )
    clips = {c.clip_id: c for c in parse_film(html).tracks[0].clips}
    px = clips["px"]
    assert px.left is None and px.top == -5.5 and px.width == 100.0 and px.height is None
    assert px.rotate == 0.0  # "15deg" is not a plain number
    assert px.style["left"] == "10px" and px.style["height"] == "junk"
    plain = clips["plain"]
    assert (plain.left, plain.top, plain.width, plain.height, plain.rotate) == (42.0, 7.25, 640.0, 360.0, -30.0)
    junk = clips["junk"]
    assert junk.left is None and junk.top is None and junk.width is None
    assert "no-colon-here" not in junk.style
    assert clips["nostyle"].left is None and clips["nostyle"].rotate == 0.0


def test_parser_numeric_attrs_junk_and_flags() -> None:
    html = (
        "<section>"
        '<video id="a" src="a.mp4" at="junk" speed="junk" volume="junk" dur="-2" reverse="TRUE" loop="Yes"></video>'
        '<video id="b" src="b.mp4" at="-1.5" speed="0" volume="0" dur="0" reverse="false" loop="0" muted></video>'
        '<video id="c" src="c.mp4" at="2" speed="2.5" volume="0.25" dur="2.5" disabled></video>'
        "</section>"
    )
    clips = {c.clip_id: c for c in parse_film(html).tracks[0].clips}
    assert (clips["a"].at, clips["a"].speed, clips["a"].volume, clips["a"].dur) == (0.0, 1.0, 1.0, None)
    assert clips["a"].reverse is True and clips["a"].loop is True
    assert (clips["b"].at, clips["b"].speed, clips["b"].volume, clips["b"].dur) == (-1.5, 1.0, 1.0, None)
    assert clips["b"].reverse is False and clips["b"].loop is False and clips["b"].muted is True
    assert (clips["c"].at, clips["c"].speed, clips["c"].volume, clips["c"].dur) == (2.0, 2.5, 0.25, 2.5)
    assert clips["c"].disabled is True


def test_parser_sections_multi_track_and_loose_clips() -> None:
    html = (
        '<section hidden muted locked id="main"><video id="v1" src="a.mp4#t=0,2"></video></section>'
        '<section id="second"><img id="i1" src="p.png"></section>'
        '<video id="loose" src="loose.mp4#t=0,1"></video>'
    )
    film = parse_film(html)
    assert len(film.tracks) == 3
    first, second, loose = film.tracks
    assert (first.hidden, first.muted, first.locked, first.track_id) == (True, True, True, "main")
    assert (second.hidden, second.muted, second.locked, second.track_id) == (False, False, False, "second")
    assert loose.track_id is None and [c.clip_id for c in loose.clips] == ["loose"]


def test_parser_loose_clip_before_any_section() -> None:
    film = parse_film('<video id="pre" src="x.mp4"></video><section><img id="in" src="y.png"></section>')
    assert len(film.tracks) == 2
    assert film.tracks[0].clips[0].clip_id == "pre"
    assert film.tracks[1].clips[0].clip_id == "in"


def test_parser_missing_src_and_id_fallbacks() -> None:
    html = (
        "<section>"
        '<img src="a/b/poster.png#t=0,2">'
        '<video id="given" src=""></video>'
        "<iframe></iframe>"
        '<audio src="song.wav#t=1,3"></audio>'
        "<video></video>"
        "</section>"
    )
    clips = parse_film(html).tracks[0].clips
    assert [c.clip_id for c in clips] == ["poster.png", "given", "", "song.wav", ""]
    assert clips[1].src == "" and clips[4].src == ""
    assert clips[3].fragment == MediaFragment(start=1.0, end=3.0)


def test_parser_viewport_variants_and_styles() -> None:
    spaced = parse_film(
        '<meta name="viewport" content="width = 800 , height = 600">'
        "<style>.x { color: red; }</style><section></section>"
    )
    assert (spaced.width, spaced.height) == (800, 600)
    assert spaced.styles == ".x { color: red; }"
    wrong_name = parse_film('<meta name="other" content="width=111, height=222"><section></section>')
    assert (wrong_name.width, wrong_name.height) == (1920, 1080)
    junk = parse_film('<meta name="viewport" content="width=abc, height=def"><section></section>')
    assert (junk.width, junk.height) == (1920, 1080)
    no_style = parse_film("<section></section>")
    assert no_style.styles == ""


def test_clip_duration_on_film_dur_branch() -> None:
    explicit = Clip(tag="video", src="a.mp4", clip_id="v", at=1.0, speed=2.0, dur=2.5, fragment=MediaFragment(0, 10))
    assert explicit.duration_on_film() == 2.5
    assert explicit.end_on_film() == 3.5
    for dur in (0.0, -1.0, None):
        clip = Clip(tag="video", src="a.mp4", clip_id="v", speed=2.0, dur=dur, fragment=MediaFragment(0, 10))
        assert clip.duration_on_film() == 5.0
    assert Clip(tag="img", src="a.png", clip_id="i").duration_on_film() == 0.0
    assert Clip(tag="img", src="a.png", clip_id="i", fragment=MediaFragment(start=1.0)).duration_on_film() == 0.0
    zero_speed = Clip(tag="video", src="a.mp4", clip_id="v", speed=0.0, fragment=MediaFragment(0, 4))
    assert zero_speed.duration_on_film() == 4.0


def test_track_and_film_duration_empty() -> None:
    assert Track().total_duration() == 0.0
    assert Film().duration() == 0.0
    clip = Clip(tag="video", src="a.mp4", clip_id="v", at=2.0, fragment=MediaFragment(0, 3))
    assert Track(clips=[clip]).total_duration() == 5.0
    assert Film(tracks=[Track(clips=[clip])]).duration() == 5.0
    assert Film(width=800, height=600).stage_size == (800, 600)


def test_writer_disabled_video_and_text_layers() -> None:
    tl = Timeline(
        fps=30,
        width=640,
        height=360,
        duration_f=30,
        layers=[
            Layer(
                id="v", start_f=0, end_f=30, enabled=False, source=VideoSource(asset="c.mp4", start_s=1.0, end_s=3.0)
            ),
            Layer(id="t", start_f=0, end_f=30, enabled=False, source=TextSource(text="hi")),
            Layer(id="von", start_f=0, end_f=30, source=VideoSource(asset="d.mp4")),
            Layer(id="ton", start_f=0, end_f=30, source=TextSource(text="on")),
            Layer(id="img", start_f=0, end_f=30, enabled=False, source=ImageSource(asset="p.png")),
            Layer(id="imgon", start_f=0, end_f=30, source=ImageSource(asset="q.png")),
        ],
    )
    html = timeline_to_film(tl)
    id_by_line = {}
    for line in html.splitlines():
        if 'id="' in line:
            id_by_line[line.split('id="', 1)[1].split('"', 1)[0]] = line
    assert "disabled" in id_by_line["v"]
    assert "disabled" in id_by_line["t"]
    assert "disabled" not in id_by_line["von"]
    assert "disabled" not in id_by_line["ton"]
    assert "disabled" not in id_by_line["imgon"]
    back = film_to_timeline(parse_film(html))
    enabled = {layer.id: layer.enabled for layer in back.layers}
    assert enabled == {"v": False, "t": False, "von": True, "ton": True, "img": False, "imgon": True}


def test_convert_skips_blank_video_and_img_assets() -> None:
    film = Film(
        tracks=[
            Track(
                clips=[
                    Clip(tag="video", src="   ", clip_id="bv", fragment=MediaFragment(0, 5)),
                    Clip(tag="img", src="", clip_id="bi", fragment=MediaFragment(0, 5)),
                    Clip(tag="video", src="ok.mp4", clip_id="ok", fragment=MediaFragment(0, 1)),
                ]
            )
        ]
    )
    tl = film_to_timeline(film)
    assert [layer.id for layer in tl.layers] == ["ok"]


def test_convert_blank_assets_via_parse_film() -> None:
    html = (
        "<section>"
        '<video id="bv" src="" at="5"></video>'
        '<img id="bi" at="5">'
        '<video id="good" src="g.mp4#t=0,1" at="0"></video>'
        "</section>"
    )
    tl = film_to_timeline(parse_film(html))
    assert [layer.id for layer in tl.layers] == ["good"]
    only_blank = film_to_timeline(
        Film(tracks=[Track(clips=[Clip(tag="video", src="", clip_id="bv"), Clip(tag="img", src=" ", clip_id="bi")])])
    )
    assert only_blank.layers == [] and only_blank.duration_f == 1


def test_vtt_malformed_timing_then_real_cue() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> junk\norphan text\n\n00:00:03.000 --> 00:00:04.000\nreal\n"
    vtt = parse_vtt(text)
    assert [(c.start, c.end, c.text) for c in vtt.cues] == [(3.0, 4.0, "real")]


def test_vtt_single_timestamp_timing_skipped() -> None:
    text = "WEBVTT\n\n--> 00:00:02.000\nno start time\n\n00:00:05.000 --> 00:00:06.000\nkept\n"
    vtt = parse_vtt(text)
    assert [c.text for c in vtt.cues] == ["kept"]


def test_vtt_cue_settings_after_timing_ignored() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:02.500 align:center position:50% line:90%\nhello\n"
    cue = parse_vtt(text).cues[0]
    assert (cue.start, cue.end, cue.text) == (1.0, 2.5, "hello")


def test_vtt_note_and_identifier_blocks() -> None:
    text = (
        "WEBVTT\n\nNOTE this is a note\nmore note text\n\n"
        "cue-1\n00:00:01.000 --> 00:00:02.000\nfirst\n\n"
        "NOTE trailing comment\n\n"
        "00:00:05.000 --> 00:00:06.000\nsecond\n"
    )
    vtt = parse_vtt(text)
    assert [(c.start, c.text) for c in vtt.cues] == [(1.0, "first"), (5.0, "second")]


def test_vtt_multiline_text_joined() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nhello\nbrave new\nworld\n"
    cue = parse_vtt(text).cues[0]
    assert cue.text == "hello brave new world"


def test_vtt_word_timings_pair_with_next_and_cue_end() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n<00:00:01.000>hello <00:00:02.000>world <00:00:03.500>again\n"
    cue = parse_vtt(text).cues[0]
    assert cue.text == "hello world again"
    assert cue.words == [(1.0, 2.0, "hello"), (2.0, 3.5, "world"), (3.5, 4.0, "again")]


def test_vtt_empty_word_timestamps_skipped() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n<00:00:01.000><00:00:02.000>world <00:00:03.000> \n"
    cue = parse_vtt(text).cues[0]
    assert cue.words == [(2.0, 4.0, "world")]
    assert cue.text == "world"


def test_vtt_timestamp_before_formatting_tag_yields_no_word() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n<00:00:01.000><b>bold</b> plain\n"
    cue = parse_vtt(text).cues[0]
    assert cue.words == []
    assert cue.text == "bold plain"


def test_vtt_empty_text_and_no_cues() -> None:
    assert parse_vtt("no cues at all\n").cues == []
    assert parse_vtt("").cues == []
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n\n00:00:03.000 --> 00:00:04.000\nsecond\n"
    cues = parse_vtt(text).cues
    assert cues[0].text == "" and cues[0].words == []
    assert cues[1].text == "second"


def test_vtt_parse_time_helper_malformed() -> None:
    # ``_parse_time``'s malformed-token path is unreachable through parse_vtt
    # (the word-timing regex only yields well-formed tokens), so exercise the
    # helper directly, as test_film_bridge does for ``_source_time``.
    from vicp.core.film.vtt import _parse_time

    assert _parse_time("not-a-time") == 0.0
    assert _parse_time("") == 0.0
    assert _parse_time("00:01:02.500") == 62.5


def test_vtt_hours_minutes_seconds() -> None:
    text = "WEBVTT\n\n01:02:03.004 --> 01:02:04.500\ntimestamped\n"
    cue = parse_vtt(text).cues[0]
    assert cue.start == 3723.004 and cue.end == 3724.5
