"""Captions from word timings: SRT, WebVTT, ASS sidecars, and the active-word lookup used to burn them in.

Captions are always built from the alignment layer's word timings, never retyped. ASS styles use Encoding -1 so
libass picks the base direction per line: an Arabic line with an English name or a number stays right-to-left.
"""

from __future__ import annotations

import bisect
from typing import Any

from pydantic import TypeAdapter

from ..schemas import Word

_WORDS = TypeAdapter(list[Word])


def load_words(data: Any) -> list[Word]:
    """Accept a list of words or the ``{"words": [...]}`` document written by speech-to-text."""
    return _WORDS.validate_python(data["words"] if isinstance(data, dict) else data)


def group_words(words: list[Word], max_words: int, max_gap: float) -> list[list[Word]]:
    """Split into caption lines: at most ``max_words`` words, and a new line after a pause."""
    groups: list[list[Word]] = []
    for word in words:
        if groups and len(groups[-1]) < max_words and word.start - groups[-1][-1].end <= max_gap:
            groups[-1].append(word)
        else:
            groups.append([word])
    return groups


def _clock(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def to_srt(words: list[Word], max_words: int = 7, max_gap: float = 0.6) -> str:
    blocks = [
        f"{i}\n{_clock(g[0].start, ',')} --> {_clock(g[-1].end, ',')}\n{' '.join(w.w for w in g)}\n"
        for i, g in enumerate(group_words(words, max_words, max_gap), 1)
    ]
    return "\n".join(blocks)


def to_vtt(words: list[Word], max_words: int = 7, max_gap: float = 0.6) -> str:
    blocks = [
        f"{_clock(g[0].start, '.')} --> {_clock(g[-1].end, '.')}\n{' '.join(w.w for w in g)}\n"
        for g in group_words(words, max_words, max_gap)
    ]
    return "WEBVTT\n\n" + "\n".join(blocks)


def _ass_clock(seconds: float) -> str:
    cs = round(seconds * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def to_ass(
    words: list[Word], width: int, height: int, font: str = "DejaVu Sans", max_words: int = 4, max_gap: float = 0.35
) -> str:
    """One event per spoken word, that word in the accent colour; sized from the legibility gate."""
    size = round(height * (0.045 if width > height else 0.032))
    margin = round(height * (0.08 if width > height else 0.22))  # vertical video: clear of the platform UI
    events = []
    for g in group_words(words, max_words, max_gap):
        for i, word in enumerate(g):
            end = g[i + 1].start if i + 1 < len(g) else word.end
            text = " ".join("{\\c&H33CCFF&}" + x.w + "{\\c&HFFFFFF&}" if j == i else x.w for j, x in enumerate(g))
            events.append(f"Dialogue: 0,{_ass_clock(word.start)},{_ass_clock(end)},Cap,,0,0,0,,{text}")
    return (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\nWrapStyle: 0\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,"
        f"{max(2, size // 14)},1,2,60,60,{margin},-1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events)
        + "\n"
    )


class CaptionTrack:
    """Which caption line and which word are on screen at a given time."""

    def __init__(self, words: list[Word], max_words: int, max_gap: float) -> None:
        self.groups = group_words(words, max_words, max_gap)
        self._starts = [g[0].start for g in self.groups]

    def active(self, t: float) -> tuple[int, int] | None:
        gi = bisect.bisect_right(self._starts, t) - 1
        if gi < 0 or t > self.groups[gi][-1].end:
            return None
        wi = bisect.bisect_right([w.start for w in self.groups[gi]], t) - 1
        return gi, wi
