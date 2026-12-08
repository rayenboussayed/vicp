"""Tests for transcript-based editing (Descript-style word deletion -> trim ranges)."""

from __future__ import annotations

import pytest

from vicp.core.transcript_edit import (
    EditDecision,
    WordSpan,
    delete_words,
    ffmpeg_trim_filter,
    keep_ranges,
    to_dict,
    total_kept_s,
    words_from_cues,
)


def test_words_from_cues_splits_evenly() -> None:
    words = words_from_cues([(0.0, 2.0, "hello world")])
    assert [(w.text, w.start_s, w.end_s) for w in words] == [
        ("hello", 0.0, 1.0),
        ("world", 1.0, 2.0),
    ]


def test_words_from_cues_multiple_cues_and_rounding() -> None:
    words = words_from_cues([(1.0, 2.0, "a b c"), (5.0, 5.0, "late")])
    assert [w.text for w in words] == ["a", "b", "c", "late"]
    assert [w.start_s for w in words[:3]] == [1.0, 1.333, 1.667]
    assert words[2].end_s == 2.0
    # a zero-length cue collapses every word onto its start time
    assert words[3] == WordSpan("late", 5.0, 5.0)


def test_words_from_cues_edge_cases() -> None:
    assert words_from_cues([]) == []
    assert words_from_cues([(0.0, 1.0, "   ")]) == []
    # negative cue duration is clamped to zero instead of producing reversed spans
    words = words_from_cues([(2.0, 1.0, "x y")])
    assert [(w.start_s, w.end_s) for w in words] == [(2.0, 2.0), (2.0, 2.0)]


def test_delete_words_merges_adjacent() -> None:
    words = words_from_cues([(0.0, 4.0, "one two three four")])
    decisions = delete_words(words, {1, 2}, padding_s=0.0)
    assert [(d.keep, d.start_s, d.end_s) for d in decisions] == [
        (True, 0.0, 1.0),
        (False, 1.0, 3.0),
        (True, 3.0, 4.0),
    ]
    assert decisions[1].reason == "removed 2 word(s)"
    assert decisions[0].reason == "kept speech"


def test_delete_words_keeps_gaps_between_cuts() -> None:
    words = words_from_cues([(0.0, 4.0, "one two three four")])
    decisions = delete_words(words, {1, 3}, padding_s=0.0)
    assert [(d.keep, d.start_s, d.end_s) for d in decisions] == [
        (True, 0.0, 1.0),
        (False, 1.0, 2.0),
        (True, 2.0, 3.0),
        (False, 3.0, 4.0),
    ]


def test_delete_words_padding_is_clamped_to_kept_speech() -> None:
    words = [WordSpan("a", 0.0, 1.0), WordSpan("b", 1.02, 1.5), WordSpan("c", 1.52, 2.0)]
    decisions = delete_words(words, {1}, padding_s=0.1)
    assert [(d.keep, d.start_s, d.end_s) for d in decisions] == [
        (True, 0.0, 1.0),
        (False, 1.0, 1.52),
        (True, 1.52, 2.0),
    ]
    # a smaller pad expands into the gaps on both sides
    small = delete_words(words, {1}, padding_s=0.01)
    assert [(d.keep, d.start_s, d.end_s) for d in small] == [
        (True, 0.0, 1.01),
        (False, 1.01, 1.51),
        (True, 1.51, 2.0),
    ]


def test_delete_words_zero_and_negative_padding() -> None:
    words = [WordSpan("a", 0.0, 1.0), WordSpan("b", 1.02, 1.5), WordSpan("c", 1.52, 2.0)]
    for padding in (0.0, -0.5):
        decisions = delete_words(words, {1}, padding_s=padding)
        assert [(d.keep, d.start_s, d.end_s) for d in decisions] == [
            (True, 0.0, 1.02),
            (False, 1.02, 1.5),
            (True, 1.5, 2.0),
        ]


def test_delete_words_merges_cuts_around_zero_length_word() -> None:
    words = [WordSpan("a", 0.0, 1.0), WordSpan("b", 1.0, 1.0), WordSpan("c", 1.0, 2.0)]
    decisions = delete_words(words, {0, 2}, padding_s=0.0)
    # the kept word between the two cuts has no duration, so the cuts join
    assert [(d.keep, d.start_s, d.end_s) for d in decisions] == [(False, 0.0, 2.0)]
    assert decisions[0].reason == "removed 1 word(s)"


def test_delete_words_first_word() -> None:
    words = words_from_cues([(0.0, 2.0, "drop keep")])
    decisions = delete_words(words, {0}, padding_s=0.5)
    assert [(d.keep, d.start_s, d.end_s) for d in decisions] == [
        (False, 0.0, 1.0),
        (True, 1.0, 2.0),
    ]


def test_delete_words_all_removed() -> None:
    words = words_from_cues([(0.0, 2.0, "one two")])
    decisions = delete_words(words, {0, 1})
    assert len(decisions) == 1
    assert decisions[0].keep is False
    assert decisions[0].start_s == 0.0
    assert decisions[0].end_s == pytest.approx(2.05)
    assert keep_ranges(decisions) == []
    assert total_kept_s(decisions) == 0.0


def test_delete_words_empty_input() -> None:
    assert delete_words([], set()) == []
    assert delete_words([], {0, 1}) == []


def test_keep_ranges_sorts_merges_and_filters() -> None:
    decisions = [
        EditDecision(False, 0.0, 1.0, "cut"),
        EditDecision(True, 2.0, 3.0, "b"),
        EditDecision(True, 1.0, 2.0, "a"),
        EditDecision(True, 3.0, 3.5, "c"),
        EditDecision(True, 4.0, 4.0, "zero length"),
        EditDecision(True, 5.0, 4.5, "inverted"),
        EditDecision(True, 6.0, 7.0, "disjoint"),
    ]
    assert keep_ranges(decisions) == [(1.0, 3.5), (6.0, 7.0)]
    assert keep_ranges([]) == []
    assert keep_ranges([EditDecision(False, 0.0, 1.0, "cut")]) == []


def test_total_kept_s() -> None:
    decisions = [
        EditDecision(True, 0.0, 1.0, "a"),
        EditDecision(False, 1.0, 2.0, "cut"),
        EditDecision(True, 2.0, 3.5, "b"),
    ]
    assert total_kept_s(decisions) == pytest.approx(2.5)
    assert total_kept_s([]) == 0.0


def test_ffmpeg_trim_filter() -> None:
    result = ffmpeg_trim_filter([(1.0, 2.5), (4.0, 5.0)])
    assert result == (
        "[0:v]trim=start=1:end=2.5,setpts=PTS-STARTPTS[v0];"
        "[0:a]atrim=start=1:end=2.5,asetpts=PTS-STARTPTS[a0];"
        "[0:v]trim=start=4:end=5,setpts=PTS-STARTPTS[v1];"
        "[0:a]atrim=start=4:end=5,asetpts=PTS-STARTPTS[a1];"
        "[v0][a0][v1][a1]concat=n=2:v=1:a=1[vout][aout]"
    )


def test_ffmpeg_trim_filter_single_and_invalid() -> None:
    single = ffmpeg_trim_filter([(0.0, 3.0)])
    assert single == (
        "[0:v]trim=start=0:end=3,setpts=PTS-STARTPTS[v0];"
        "[0:a]atrim=start=0:end=3,asetpts=PTS-STARTPTS[a0];"
        "[v0][a0]concat=n=1:v=1:a=1[vout][aout]"
    )
    # negative starts clamp to zero; empty and inverted ranges are dropped
    assert ffmpeg_trim_filter([(-1.0, 1.0)]) == ffmpeg_trim_filter([(0.0, 1.0)])
    assert ffmpeg_trim_filter([]) == ""
    assert ffmpeg_trim_filter([(2.0, 1.0), (1.0, 1.0)]) == ""


def test_to_dict() -> None:
    decisions = [EditDecision(True, 0.0, 1.0, "kept speech"), EditDecision(False, 1.0, 2.0, "removed 1 word(s)")]
    assert to_dict(decisions) == [
        {"keep": True, "start_s": 0.0, "end_s": 1.0, "reason": "kept speech"},
        {"keep": False, "start_s": 1.0, "end_s": 2.0, "reason": "removed 1 word(s)"},
    ]
    assert to_dict([]) == []


def test_transcript_to_trim_ranges_round_trip() -> None:
    words = words_from_cues([(0.0, 3.0, "keep um drop keep")])
    decisions = delete_words(words, {1, 2}, padding_s=0.0)
    ranges = keep_ranges(decisions)
    assert ranges == [(0.0, 0.75), (2.25, 3.0)]
    assert total_kept_s(decisions) == pytest.approx(1.5)
    assert "concat=n=2" in ffmpeg_trim_filter(ranges)
