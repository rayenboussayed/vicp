"""Tests for vicp.core.film (parser, fragments, vtt)."""

from __future__ import annotations

from vicp.core.film import parse_film, parse_fragment, parse_vtt


def test_parse_fragment_basic() -> None:
    base, frag = parse_fragment("assets/a.mp4#t=12.2,15&track=2")
    assert base == "assets/a.mp4"
    assert frag.start == 12.2
    assert frag.end == 15.0
    assert frag.track == 2
    assert frag.duration() == 2.8


def test_parse_fragment_none() -> None:
    base, frag = parse_fragment("assets/x.mp4")
    assert base == "assets/x.mp4"
    assert frag.start is None
    assert frag.end is None
    assert frag.duration() is None


def test_parse_film_basic() -> None:
    html = (
        "<!doctype html><html><head>"
        '<meta name="viewport" content="width=1080, height=1920">'
        "<style>.c{}</style></head><body><section>"
        '<video id="v" src="a.mp4#t=0,4" '
        'style="left: 10px; top: 20px; width: 100px; height: 50px" '
        'speed="0.5"></video></section></body></html>"'
    )
    film = parse_film(html)
    assert film.width == 1080
    assert film.height == 1920
    assert len(film.tracks) == 1
    assert film.tracks[0].clips[0].clip_id == "v"
    assert film.tracks[0].clips[0].speed == 0.5
    assert film.duration() == 8.0  # (4-0)/0.5


def test_parse_film_default_viewport() -> None:
    film = parse_film("<html><body><section></section></body></html>")
    assert film.width == 1920
    assert film.height == 1080


def test_parse_vtt() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nhello world\n"
    vtt = parse_vtt(text)
    assert len(vtt.cues) == 1
    assert vtt.cues[0].start == 1.0
    assert vtt.cues[0].end == 2.5
    assert vtt.cues[0].text == "hello world"
