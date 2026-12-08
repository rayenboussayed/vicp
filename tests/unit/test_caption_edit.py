"""Tests for caption editing operations (shift, split, merge, retime, overlap repair, SRT I/O)."""

from __future__ import annotations

import pytest

from vicp.core.caption_edit import (
    Cue,
    fix_overlaps,
    from_srt,
    merge,
    retime,
    search_replace,
    shift,
    split,
    to_srt,
    validate,
)


def test_shift_moves_times() -> None:
    cues = [Cue(1.0, 2.0, "a"), Cue(3.0, 4.5, "b")]
    assert shift(cues, 2.5) == [Cue(3.5, 4.5, "a"), Cue(5.5, 7.0, "b")]


def test_shift_clamps_start_at_zero_and_keeps_duration() -> None:
    assert shift([Cue(1.0, 3.0, "a")], -2.0) == [Cue(0.0, 2.0, "a")]


def test_shift_empty() -> None:
    assert shift([], 5.0) == []


def test_split_middle_splits_words_proportionally() -> None:
    assert split(Cue(0.0, 10.0, "one two three four"), 2.5) == [
        Cue(0.0, 2.5, "one"),
        Cue(2.5, 10.0, "two three four"),
    ]


def test_split_halfway_even_words() -> None:
    assert split(Cue(10.0, 14.0, "a b c d"), 12.0) == [Cue(10.0, 12.0, "a b"), Cue(12.0, 14.0, "c d")]


def test_split_outside_or_degenerate_returns_copy() -> None:
    cue = Cue(1.0, 2.0, "hello world")
    assert split(cue, 0.5) == [cue]
    assert split(cue, 2.5) == [cue]
    assert split(Cue(1.0, 1.0, "hello world"), 1.0) == [Cue(1.0, 1.0, "hello world")]
    assert split(Cue(1.0, 2.0, "single"), 1.5) == [Cue(1.0, 2.0, "single")]
    assert split(cue, 0.5)[0] is not cue


def test_merge_touching_cues() -> None:
    cues = [Cue(0.0, 1.0, "a"), Cue(1.0, 2.0, "b"), Cue(2.5, 3.0, "c")]
    assert merge(cues) == [Cue(0.0, 2.0, "a b"), Cue(2.5, 3.0, "c")]


def test_merge_with_max_gap() -> None:
    cues = [Cue(0.0, 1.0, "a"), Cue(1.5, 2.0, "b"), Cue(3.0, 4.0, "c")]
    assert merge(cues, max_gap_s=0.5) == [Cue(0.0, 2.0, "a b"), Cue(3.0, 4.0, "c")]


def test_merge_overlap_keeps_latest_end_and_skips_empty_text() -> None:
    cues = [Cue(0.0, 2.0, "a"), Cue(1.0, 3.0, ""), Cue(3.5, 4.0, "b")]
    assert merge(cues) == [Cue(0.0, 3.0, "a"), Cue(3.5, 4.0, "b")]


def test_merge_empty() -> None:
    assert merge([]) == []


def test_retime_scales_timestamps() -> None:
    cues = [Cue(1.0, 3.0, "a")]
    assert retime(cues, 2.0) == [Cue(0.5, 1.5, "a")]
    assert retime(cues, 0.5) == [Cue(2.0, 6.0, "a")]


def test_retime_rejects_non_positive_speed() -> None:
    for speed in (0.0, -1.0):
        with pytest.raises(ValueError, match="speed must be positive"):
            retime([], speed)


def test_fix_overlaps_trims_to_next_start() -> None:
    cues = [Cue(0.0, 3.0, "a"), Cue(2.0, 4.0, "b"), Cue(4.0, 5.0, "c")]
    assert fix_overlaps(cues) == [Cue(0.0, 2.0, "a"), Cue(2.0, 4.0, "b"), Cue(4.0, 5.0, "c")]


def test_fix_overlaps_drops_covered_and_invalid_cues() -> None:
    cues = [Cue(2.0, 2.5, "covered"), Cue(2.0, 4.0, "winner"), Cue(6.0, 5.0, "inverted")]
    assert fix_overlaps(cues) == [Cue(2.0, 4.0, "winner")]


def test_fix_overlaps_sorts_input() -> None:
    assert fix_overlaps([Cue(4.0, 5.0, "b"), Cue(0.0, 4.5, "a")]) == [Cue(0.0, 4.0, "a"), Cue(4.0, 5.0, "b")]


def test_fix_overlaps_empty() -> None:
    assert fix_overlaps([]) == []


def test_search_replace_all_occurrences_without_mutating_input() -> None:
    cues = [Cue(0.0, 1.0, "cat cat"), Cue(1.0, 2.0, "dog")]
    assert search_replace(cues, "cat", "fox") == [Cue(0.0, 1.0, "fox fox"), Cue(1.0, 2.0, "dog")]
    assert cues[0].text == "cat cat"


def test_search_replace_empty_query_is_noop() -> None:
    cues = [Cue(0.0, 1.0, "a")]
    result = search_replace(cues, "", "x")
    assert result == cues
    assert result[0] is not cues[0]


def test_validate_accepts_clean_cues() -> None:
    assert validate([Cue(0.0, 1.0, "a"), Cue(1.0, 2.0, "b")]) == []


def test_validate_reports_every_problem() -> None:
    errors = validate([Cue(-1.0, 2.0, "negative"), Cue(3.0, 3.0, ""), Cue(4.0, 6.0, "x"), Cue(5.0, 7.0, "y")])
    assert any("negative" in error for error in errors)
    assert any("not after start" in error for error in errors)
    assert any("empty text" in error for error in errors)
    assert any(error.startswith("overlap:") for error in errors)
    assert len(errors) == 4


def test_to_srt_formats_timestamps() -> None:
    cues = [Cue(0.0, 1.5, "hello"), Cue(3661.25, 3662.0, "late")]
    assert to_srt(cues) == ("1\n00:00:00,000 --> 00:00:01,500\nhello\n\n2\n01:01:01,250 --> 01:01:02,000\nlate\n")


def test_to_srt_rounds_milliseconds_with_carry() -> None:
    assert to_srt([Cue(0.9999, 1.9999, "x")]) == "1\n00:00:01,000 --> 00:00:02,000\nx\n"


def test_to_srt_clamps_negative_time() -> None:
    assert to_srt([Cue(-0.5, 1.0, "x")]) == "1\n00:00:00,000 --> 00:00:01,000\nx\n"


def test_to_srt_empty() -> None:
    assert to_srt([]) == ""


def test_srt_round_trip() -> None:
    cues = [Cue(0.0, 1.5, "first"), Cue(2.25, 4.0, "second line")]
    assert from_srt(to_srt(cues)) == cues


def test_from_srt_parses_multiline_crlf_without_index() -> None:
    text = "00:00:01,000 --> 00:00:02,500\r\nhello\r\nthere\r\n\r\n2\r\n00:02:03.5 --> 00:02:04,000\r\nworld\r\n"
    assert from_srt(text) == [Cue(1.0, 2.5, "hello there"), Cue(123.5, 124.0, "world")]


def test_from_srt_skips_malformed_blocks() -> None:
    text = "not a caption\n\n1\n00:00:01,000 --> 00:00:02,000\n\n2\n00:00:03,000 --> 00:00:04,000\nkept\n"
    assert from_srt(text) == [Cue(3.0, 4.0, "kept")]


def test_from_srt_empty() -> None:
    assert from_srt("") == []
    assert from_srt("   \n\n") == []
