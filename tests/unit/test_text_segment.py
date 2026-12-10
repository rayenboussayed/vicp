"""Sentence segmentation (pySBD): abbreviations, decimals, languages, pacing integration."""

from __future__ import annotations

import pytest

from vicp.core.analysis_tools import transcript_stats
from vicp.core.text_segment import segment_sentences


def test_abbreviations_decimals_and_initials() -> None:
    text = "Dr. Smith paid $5.50 in Washington D.C. He left at 3.30 p.m. Was he late? Yes!"
    assert segment_sentences(text) == [
        "Dr. Smith paid $5.50 in Washington D.C. He left at 3.30 p.m.",
        "Was he late?",
        "Yes!",
    ]


def test_initials_and_ellipsis() -> None:
    assert segment_sentences("My name is Jonas E. Smith. Please turn to p. 55.") == [
        "My name is Jonas E. Smith.",
        "Please turn to p. 55.",
    ]
    # Ellipsis followed by lowercase continues the same sentence.
    assert segment_sentences("Wait... what happened?") == ["Wait... what happened?"]


def test_other_languages() -> None:
    assert segment_sentences("Guten Morgen. Wie geht es Ihnen?", "de") == [
        "Guten Morgen.",
        "Wie geht es Ihnen?",
    ]
    assert segment_sentences("Bonjour. Comment allez-vous?", "fr") == ["Bonjour.", "Comment allez-vous?"]


def test_empty_and_whitespace() -> None:
    assert segment_sentences("") == []
    assert segment_sentences("   \n\t  ") == []
    assert segment_sentences("one") == ["one"]


def test_unsupported_language_raises() -> None:
    with pytest.raises(ValueError, match="valid language ID"):
        segment_sentences("Hello world.", "xx")


def test_pacing_sentence_count_uses_segmentation() -> None:
    stats = transcript_stats("Dr. Smith paid $5.50 in Washington D.C. He left at 3.30 p.m. Was he late?")
    assert stats["sentence_count"] == 2
    assert transcript_stats("")["sentence_count"] == 0
