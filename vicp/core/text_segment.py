"""Sentence segmentation via pySBD (rule-based, 23 languages, no model downloads).

A plain regex split on ``[.!?]`` miscounts abbreviations ("Dr.", "D.C."),
decimals ("$5.50") and initials; pySBD implements the Pragmatic Segmenter
golden rules for this. Used for transcript pacing stats and for turning a
paragraph of script text into spoken lines. Raises ``ValueError`` (from
pySBD, listing the supported ISO codes) for an unsupported ``language``.
"""

from __future__ import annotations

import pysbd


def segment_sentences(text: str, language: str = "en") -> list[str]:
    """Split ``text`` into sentences for ``language`` (ISO code, default English).

    Segments are stripped and empty ones dropped; whitespace-only input
    yields an empty list.
    """
    if not text.strip():
        return []
    segmenter = pysbd.Segmenter(language=language, clean=False)
    return [segment.strip() for segment in segmenter.segment(text) if segment.strip()]
