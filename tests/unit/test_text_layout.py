"""Text layout: fallback and real metrics, wrapping, fitting, ellipsis and alignment."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import ImageFont

from vicp.core.fonts import font_index
from vicp.core.text_layout import FontQuery, align, break_lines, ellipsis, fit, measure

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
