"""Text layout: fallback and real metrics, wrapping, fitting, ellipsis and alignment."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import ImageFont

from vicp.core import text_layout
from vicp.core.fonts import font_index
from vicp.core.text_layout import (
    FontQuery,
    TextAlign,
    TextOverflow,
    align,
    break_lines,
    ellipsis,
    fit,
    layout_block,
    measure,
    overflow,
)

SANS = FontQuery(family="Sans", size=20)


def _system_font_path() -> str | None:
    """A real TrueType face from the system font index, or None when none is installed."""
    index = font_index()
    for name in ("dejavusans.ttf", "liberationsans-regular.ttf", "notosans-regular.ttf"):
        if name in index:
            return str(index[name])
    return next((str(path) for path in sorted(index.values()) if path.suffix.lower() == ".ttf"), None)


@pytest.fixture(scope="module")
def real_font() -> FontQuery:
    path = _system_font_path()
    if path is None:
        pytest.skip("no system font installed")
    return FontQuery(family="Sans", size=20, path=path)


def test_font_query_rejects_a_non_positive_size() -> None:
    with pytest.raises(ValueError):
        FontQuery("Sans", 0)


def test_fallback_metrics_without_a_font_file() -> None:
    metrics = measure("hello world", SANS)
    assert metrics.lines == ["hello world"]
    assert metrics.line_count == 1
    assert metrics.width == pytest.approx(len("hello world") * SANS.size * 0.55)
    assert metrics.height == pytest.approx(SANS.size * 1.2)


def test_fallback_metrics_with_a_missing_font_file() -> None:
    missing = FontQuery("Sans", SANS.size, path="/nonexistent/font.ttf")
    assert measure("hello", missing) == measure("hello", SANS)


def test_unreadable_font_file_falls_back_instead_of_crashing(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.ttf"
    bogus.write_bytes(b"not a font")
    assert measure("hello", FontQuery("Sans", SANS.size, path=str(bogus))) == measure("hello", SANS)


def test_fallback_counts_wide_scripts_as_a_full_em() -> None:
    assert measure("漢", SANS).width == pytest.approx(SANS.size)
    assert measure("h", SANS).width == pytest.approx(SANS.size * 0.55)


def test_measure_multiline_and_empty() -> None:
    metrics = measure("ab\nc", SANS)
    assert metrics.lines == ["ab", "c"]
    assert metrics.line_count == 2
    assert metrics.width == pytest.approx(2 * SANS.size * 0.55)
    assert metrics.height == pytest.approx(2 * SANS.size * 1.2)
    empty = measure("", SANS)
    assert (empty.width, empty.height, empty.line_count, empty.lines) == (0.0, 0.0, 0, [])


def test_real_metrics_come_from_the_font_file(real_font: FontQuery) -> None:
    metrics = measure("Hello", real_font)
    loaded = ImageFont.truetype(str(real_font.path), real_font.size)
    ascent, descent = loaded.getmetrics()
    assert metrics.lines == ["Hello"]
    assert metrics.width == pytest.approx(loaded.getlength("Hello"))
    assert metrics.height == pytest.approx(ascent + descent)
    assert measure("Hello world", real_font).width > metrics.width


def test_break_lines_wraps_greedily() -> None:
    # Fallback at size 10 is 5.5 px per character, so 60 px fits 10 characters.
    font = FontQuery("Sans", 10)
    assert break_lines("one two three four", 60, font) == ["one two", "three four"]


def test_break_lines_empty_text() -> None:
    assert break_lines("", 100, SANS) == []


def test_break_lines_preserves_explicit_newlines() -> None:
    assert break_lines("a\n\nb", 100, SANS) == ["a", "", "b"]
    assert break_lines("   ", 100, SANS) == [""]


def test_break_lines_splits_only_a_word_that_alone_overflows() -> None:
    font = FontQuery("Sans", 10)
    lines = break_lines("short abcdefghij", 30, font)
    assert lines[0] == "short"
    assert "".join(lines[1:]) == "abcdefghij"
    assert all(len(line) <= 5 for line in lines[1:])
    # A word that fits stays whole.
    assert break_lines("abc de", 40, font) == ["abc de"]


def test_break_lines_rejects_a_non_positive_width() -> None:
    with pytest.raises(ValueError):
        break_lines("text", 0, SANS)


def test_fit_shrinks_until_the_wrapped_text_fits() -> None:
    font = FontQuery("Sans", 40)
    text = "the quick brown fox jumps over the lazy dog"
    fitted = fit(text, 120, 80, font)
    assert 8 <= fitted.size < 40
    metrics = measure("\n".join(break_lines(text, 120, fitted)), fitted)
    assert metrics.width <= 120
    assert metrics.height <= 80


def test_fit_keeps_a_font_that_already_fits() -> None:
    font = FontQuery("Sans", 12)
    assert fit("hi", 1000, 1000, font) == font


def test_fit_never_goes_below_the_minimum() -> None:
    fitted = fit("word " * 50, 10, 10, FontQuery("Sans", 40), min_size=12)
    assert fitted.size == 12
    with pytest.raises(ValueError):
        fit("x", 10, 10, SANS, min_size=0)


def test_ellipsis_leaves_fitting_text_alone() -> None:
    assert ellipsis("short", 100, SANS) == "short"


def test_ellipsis_truncates_to_the_longest_fitting_prefix() -> None:
    font = FontQuery("Sans", 10)  # 5.5 px per character
    assert ellipsis("abcdefghij", 35, font) == "abcde…"


def test_ellipsis_gives_up_when_nothing_fits() -> None:
    font = FontQuery("Sans", 10)
    assert ellipsis("abcdef", 3, font) == ""  # the marker alone is wider
    assert ellipsis("ab", 6, font) == ""  # the marker fits, no prefix plus marker does


def test_align_pads_left_center_right() -> None:
    assert align("ab", 5) == "ab   "
    assert align("ab", 5, "right") == "   ab"
    assert align("ab", 5, "center") == "  ab "
    assert align("abcdef", 4) == "abcdef"


def test_align_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        align("x", 3, "justify")


# --- overflow modes -------------------------------------------------------------------------


def test_overflow_leaves_fitting_text_alone_in_every_mode() -> None:
    for mode in TextOverflow:
        assert overflow("short", 100, SANS, mode) == "short"


def test_overflow_ellipsis_is_ellipsis() -> None:
    font = FontQuery("Sans", 10)  # 5.5 px per character
    assert overflow("abcdefghij", 35, font) == ellipsis("abcdefghij", 35, font) == "abcde…"
    assert overflow("abcdefghij", 35, font, TextOverflow.ELLIPSIS) == "abcde…"


def test_overflow_clip_keeps_the_longest_fitting_prefix_without_a_marker() -> None:
    font = FontQuery("Sans", 10)
    assert overflow("abcdefghij", 35, font, TextOverflow.CLIP) == "abcdef"
    assert overflow("abcdefghij", 33, font, TextOverflow.CLIP) == "abcdef"  # exactly 6 characters
    assert overflow("abcdefghij", 32, font, TextOverflow.CLIP) == "abcde"
    assert overflow("abc", 3, font, TextOverflow.CLIP) == ""  # not even one character fits


def test_overflow_marker_appends_the_default_and_a_custom_marker() -> None:
    font = FontQuery("Sans", 10)
    assert overflow("abcdefghij", 35, font, TextOverflow.MARKER) == "abcde…"
    assert overflow("abcdefghij", 35, font, TextOverflow.MARKER, marker="▶") == "abcde▶"


def test_overflow_marker_gives_up_when_the_marker_cannot_fit() -> None:
    font = FontQuery("Sans", 10)
    assert overflow("abcdef", 3, font, TextOverflow.MARKER) == ""  # the marker alone is wider
    assert overflow("abcdefghij", 35, font, TextOverflow.MARKER, marker="") == ""
    assert overflow("ab", 6, font, TextOverflow.MARKER) == ""  # marker fits, no prefix plus marker does


def test_overflow_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        overflow("x", 0, SANS)
    with pytest.raises(ValueError):
        overflow("x", -5, SANS)
    with pytest.raises(ValueError):
        overflow("x", 10, SANS, "bogus")  # type: ignore[arg-type]


def test_overflow_and_layout_block_reject_a_non_positive_font_size() -> None:
    font = FontQuery("Sans", 10)
    font.size = 0  # bypasses FontQuery.__post_init__ to exercise the explicit check
    with pytest.raises(ValueError):
        overflow("x", 10, font)
    with pytest.raises(ValueError):
        layout_block("x", 10, font)


# --- layout_block: wrapping, alignment and metrics -------------------------------------------


def test_layout_block_wraps_and_reports_metrics() -> None:
    font = FontQuery("Sans", 10)
    block = layout_block("aa bb cc", 33, font)
    assert block.lines == ["aa bb", "cc"]
    assert block.line_count == 2
    assert block.height == pytest.approx(2 * font.size * 1.2)
    assert block.width == pytest.approx(5 * font.size * 0.55)


def test_layout_block_empty_and_blank_lines() -> None:
    assert layout_block("", 100, SANS) == measure("", SANS)
    block = layout_block("a\n\nb", 100, SANS)
    assert block.lines == ["a", "", "b"]
    assert block.line_count == 3


def test_layout_block_aligns_left_by_default() -> None:
    block = layout_block("aa bb cc", 33, FontQuery("Sans", 10))
    assert block.lines == ["aa bb", "cc"]


def test_layout_block_aligns_right_and_center_in_pixels() -> None:
    font = FontQuery("Sans", 10)  # 5.5 px per character, so 55 px fits 10 characters
    right = layout_block("ab\ncd", 55, font, align=TextAlign.RIGHT)
    assert right.lines == ["        ab", "        cd"]
    center = layout_block("ab", 55, font, align=TextAlign.CENTER)
    assert center.lines == ["    ab    "]
    assert all(measure(line, font).width <= 55 for line in right.lines + center.lines)


def test_layout_block_justify_stretches_all_but_the_last_line_of_a_paragraph() -> None:
    font = FontQuery("Sans", 10)
    block = layout_block("aa bb cc", 33, font, align=TextAlign.JUSTIFY)
    assert block.lines == ["aa  bb", "cc"]  # the last line is never stretched
    multi = layout_block("aa bb\ncc dd ee", 33, font, align=TextAlign.JUSTIFY)
    assert multi.lines == ["aa bb", "cc  dd", "ee"]  # one last line per paragraph


def test_layout_block_justify_cannot_stretch_a_single_word() -> None:
    font = FontQuery("Sans", 10)
    assert layout_block("aaaa bb", 33, font, align=TextAlign.JUSTIFY).lines == ["aaaa", "bb"]


def test_layout_block_applies_overflow_when_a_single_character_cannot_fit() -> None:
    font = FontQuery("Sans", 10)  # every character is 5.5 px wide
    assert layout_block("ab", 4, font).lines == ["", ""]
    assert layout_block("ab", 4, font, overflow_mode=TextOverflow.CLIP).lines == ["", ""]
    assert layout_block("ab", 4, font, overflow_mode=TextOverflow.MARKER).lines == ["", ""]


@pytest.mark.parametrize("mode", list(TextOverflow))
@pytest.mark.parametrize("alignment", list(TextAlign))
@pytest.mark.parametrize("max_width", [7, 20, 33, 60, 120])
def test_layout_block_never_exceeds_max_width(mode: TextOverflow, alignment: TextAlign, max_width: float) -> None:
    font = FontQuery("Sans", 10)
    text = "the quick brown fox 漢字 jumps over a verylongwordwithoutspaces and stops"
    block = layout_block(text, max_width, font, align=alignment, overflow_mode=mode)
    assert block.line_count == len(block.lines)
    assert block.width <= max_width
    assert all(measure(line, font).width <= max_width for line in block.lines)


def test_layout_block_never_exceeds_max_width_with_a_real_font(real_font: FontQuery) -> None:
    text = "The quick brown fox 漢字 jumps over the lazy dog"
    for max_width in (30, 80, 200):
        block = layout_block(text, max_width, real_font, align=TextAlign.JUSTIFY)
        assert all(measure(line, real_font).width <= max_width for line in block.lines)


def test_layout_block_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        layout_block("x", 0, SANS)
    with pytest.raises(ValueError):
        layout_block("x", -1, SANS)
    with pytest.raises(ValueError):
        layout_block("x", 10, SANS, align="middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        layout_block("x", 10, SANS, overflow_mode="bogus")  # type: ignore[arg-type]


def test_alignment_is_a_no_op_when_spaces_have_no_width(monkeypatch: pytest.MonkeyPatch) -> None:
    real_width = text_layout._line_width

    def zero_for_spaces(line: str, font: FontQuery) -> float:
        return 0.0 if not line.strip() else real_width(line, font)

    monkeypatch.setattr(text_layout, "_line_width", zero_for_spaces)
    assert layout_block("ab\ncd", 55, SANS, align=TextAlign.RIGHT).lines == ["ab", "cd"]
    assert layout_block("aa bb cc", 60, SANS, align=TextAlign.JUSTIFY).lines == ["aa bb", "cc"]
