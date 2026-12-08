"""Tests for WebVTT parsing, cue lookup, subtitle phrases and serialisation."""

from __future__ import annotations

from vicp.core.subtitle_sync import Cue, cue_at, cues_in, parse_vtt, subtitle_phrase, to_vtt

SAMPLE = """WEBVTT - demo

NOTE this is a note
with an arrow --> inside

STYLE
::cue { color: yellow }

REGION
id:speaker width:40%

intro
00:00:01.000 --> 00:00:03.500 align:start position:10%
Hello there

00:00:04.000 --> 00:00:06.000
second
line
"""


def test_parse_vtt_reads_cues_skips_headers_and_metadata() -> None:
    assert parse_vtt(SAMPLE) == [Cue(1.0, 3.5, "Hello there"), Cue(4.0, 6.0, "second line")]


def test_parse_vtt_accepts_mm_ss_and_optional_hours() -> None:
    text = "WEBVTT\n\n00:05.250 --> 00:07.000\nshort\n\n01:02:03.400 --> 01:02:04.000\nlong\n"
    assert parse_vtt(text) == [Cue(5.25, 7.0, "short"), Cue(3723.4, 3724.0, "long")]


def test_parse_vtt_ignores_settings_after_timestamp() -> None:
    text = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000 line:90% align:middle size:50%\ntext\n"
    assert parse_vtt(text) == [Cue(1.0, 2.0, "text")]


def test_parse_vtt_without_blank_line_after_header() -> None:
    text = "WEBVTT\nKind: captions\nLanguage: en\n\n00:00:01.000 --> 00:00:02.000\nhi\n"
    assert parse_vtt(text) == [Cue(1.0, 2.0, "hi")]


def test_parse_vtt_handles_crlf_bom_and_numeric_ids() -> None:
    text = "\ufeffWEBVTT\r\n\r\n1\r\n00:00:01.000 --> 00:00:02.000\r\nhi\r\n"
    assert parse_vtt(text) == [Cue(1.0, 2.0, "hi")]


def test_parse_vtt_empty_or_malformed() -> None:
    assert parse_vtt("") == []
    assert parse_vtt("WEBVTT") == []
    assert parse_vtt("WEBVTT\n\nnot a cue\n\n00:00:01.000 --> 00:00:02.000\n") == []


def test_cue_at_returns_covering_cue() -> None:
    cues = [Cue(0.0, 2.0, "a"), Cue(2.0, 4.0, "b")]
    assert cue_at(cues, 1.0) == cues[0]


def test_cue_at_boundaries_are_inclusive_and_later_cue_wins() -> None:
    cues = [Cue(0.0, 2.0, "a"), Cue(2.0, 4.0, "b")]
    assert cue_at(cues, 0.0) == cues[0]
    assert cue_at(cues, 2.0) == cues[1]
    assert cue_at(cues, 4.0) == cues[1]
    assert cue_at(cues, 4.001) is None
    assert cue_at(cues, -1.0) is None


def test_cue_at_overlap_last_matching_cue_wins() -> None:
    cues = [Cue(0.0, 3.0, "first"), Cue(1.0, 2.0, "second")]
    assert cue_at(cues, 1.5) == cues[1]
    assert cue_at(cues, 2.5) == cues[0]


def test_cue_at_empty() -> None:
    assert cue_at([], 1.0) is None


def test_cues_in_returns_overlapping_cues() -> None:
    cues = [Cue(0.0, 1.0, "a"), Cue(2.0, 3.0, "b"), Cue(4.0, 5.0, "c")]
    assert cues_in(cues, 1.5, 3.5) == [cues[1]]
    assert cues_in(cues, 1.2, 3.8) == [cues[1]]
    assert cues_in(cues, 10.0, 11.0) == []


def test_cues_in_touching_boundaries_count() -> None:
    cues = [Cue(0.0, 1.0, "a"), Cue(2.0, 3.0, "b"), Cue(4.0, 5.0, "c")]
    assert cues_in(cues, 1.0, 2.0) == [cues[0], cues[1]]
    assert cues_in(cues, 5.0, 6.0) == [cues[2]]


def test_cues_in_range_inside_one_cue() -> None:
    assert cues_in([Cue(0.0, 10.0, "a")], 3.0, 4.0) == [Cue(0.0, 10.0, "a")]


def test_cues_in_preserves_given_order() -> None:
    cues = [Cue(4.0, 5.0, "c"), Cue(0.0, 1.0, "a")]
    assert cues_in(cues, 0.0, 5.0) == cues


def test_subtitle_phrase_joins_active_and_upcoming_cues() -> None:
    cues = [Cue(0.0, 1.0, "one"), Cue(1.2, 2.0, "two"), Cue(3.0, 4.0, "three")]
    assert subtitle_phrase(cues, 0.5) == "one two"
    assert subtitle_phrase(cues, 2.5) == "three"


def test_subtitle_phrase_respects_lookahead() -> None:
    cues = [Cue(0.0, 1.0, "one"), Cue(1.2, 2.0, "two"), Cue(3.0, 4.0, "three")]
    assert subtitle_phrase(cues, 0.5, lookahead_s=0.2) == "one"
    assert subtitle_phrase(cues, 2.5, lookahead_s=0.4) == ""
    assert subtitle_phrase(cues, 2.5, lookahead_s=0.6) == "three"


def test_subtitle_phrase_keeps_cue_already_on_screen() -> None:
    cues = [Cue(0.0, 10.0, "long"), Cue(9.0, 9.5, "soon")]
    assert subtitle_phrase(cues, 5.0) == "long"


def test_subtitle_phrase_orders_by_start_and_skips_empty_text() -> None:
    cues = [Cue(1.2, 2.0, "two"), Cue(0.0, 1.0, "one"), Cue(0.5, 1.5, "  ")]
    assert subtitle_phrase(cues, 0.0, lookahead_s=2.5) == "one two"


def test_subtitle_phrase_clamps_negative_lookahead() -> None:
    cues = [Cue(0.0, 1.0, "one"), Cue(1.2, 2.0, "two")]
    assert subtitle_phrase(cues, 0.5, lookahead_s=-5.0) == "one"


def test_subtitle_phrase_no_cues() -> None:
    assert subtitle_phrase([], 1.0) == ""


def test_to_vtt_formats_timestamps() -> None:
    assert to_vtt([Cue(0.0, 1.5, "hello"), Cue(3661.25, 3662.0, "late")]) == (
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nhello\n\n01:01:01.250 --> 01:01:02.000\nlate\n"
    )


def test_to_vtt_clamps_negative_and_rounds_milliseconds() -> None:
    assert to_vtt([Cue(-0.5, 0.9999, "x")]) == "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nx\n"


def test_to_vtt_empty() -> None:
    assert to_vtt([]) == "WEBVTT\n"


def test_vtt_round_trip() -> None:
    cues = [Cue(0.0, 1.5, "hello"), Cue(2.25, 4.0, "second line")]
    assert parse_vtt(to_vtt(cues)) == cues
