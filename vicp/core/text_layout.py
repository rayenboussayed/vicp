"""Deterministic text measurement, fitting and line breaking (fframes feature #11).

Every measurement goes through :class:`FontQuery`: when it carries a readable font file the real
Pillow metrics are used, otherwise a fixed average-advance heuristic keeps layout deterministic --
and crash-free -- on machines with no font installed. :func:`break_lines` is a greedy word wrap,
:func:`fit` shrinks a font until the wrapped text fits a box, :func:`ellipsis` truncates a line and
:func:`align` pads it. :func:`overflow` truncates by mode (:class:`TextOverflow`) and
:func:`layout_block` wraps, truncates and aligns a whole block in one go (:class:`TextAlign`).
"""

from __future__ import annotations

import functools
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from PIL import ImageFont

#: Average glyph advance as a fraction of the font size, for the no-font fallback.
_FALLBACK_EM = 0.55
#: Full-width scripts (CJK, Hangul, ...) take a whole em in the fallback.
_FALLBACK_WIDE_EM = 1.0
#: Line height as a multiple of the font size, for the no-font fallback.
_FALLBACK_LINE_HEIGHT = 1.2
#: The overflow marker of :func:`ellipsis` (the TextOverflow::Ellipsis analog).
_ELLIPSIS = "…"


class TextOverflow(StrEnum):
    """What :func:`overflow` does to a line that is wider than its box."""

    ELLIPSIS = "ellipsis"
    CLIP = "clip"
    MARKER = "marker"


class TextAlign(StrEnum):
    """How :func:`layout_block` places each wrapped line inside the box."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    JUSTIFY = "justify"


@dataclass
class TextMetrics:
    """Measured size of a text block.

    ``width`` is the widest line, ``height`` the total of every line's height and
    ``lines`` the text split on explicit newlines (measurement never wraps).
    """

    width: float
    height: float
    line_count: int
    lines: list[str]


@dataclass
class FontQuery:
    """Which face to measure with: a family name, a size and an optional font file.

    ``path`` points at a ``.ttf``/``.otf``/``.ttc`` file; when it is missing or unreadable the
    deterministic fallback metric is used instead of failing.
    """

    family: str
    size: int
    path: str | None = None

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("font size must be at least 1")


@functools.lru_cache(maxsize=64)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    """Pillow font for one file and size, cached because measuring loads it line by line."""
    return ImageFont.truetype(path, size)


def _font(query: FontQuery) -> ImageFont.FreeTypeFont | None:
    """The real Pillow font for ``query``, or ``None`` when no usable file is given."""
    if query.path is None or not Path(query.path).is_file():
        return None
    try:
        return _load_font(query.path, query.size)
    except OSError:  # a corrupt or unsupported file must fall back, not crash a render
        return None


def _fallback_width(line: str, size: int) -> float:
    """Average-advance width: wide scripts count a full em, everything else ``_FALLBACK_EM``."""
    advances = (_FALLBACK_WIDE_EM if unicodedata.east_asian_width(ch) in ("F", "W") else _FALLBACK_EM for ch in line)
    return sum(advances) * size


def _line_width(line: str, query: FontQuery) -> float:
    font = _font(query)
    return font.getlength(line) if font is not None else _fallback_width(line, query.size)


def _line_height(query: FontQuery) -> float:
    font = _font(query)
    if font is None:
        return query.size * _FALLBACK_LINE_HEIGHT
    ascent, descent = font.getmetrics()
    return float(ascent + descent)


def _check_box(max_width: float, font: FontQuery) -> None:
    """Shared argument validation for the block-level helpers: a usable font and a positive box."""
    if font.size < 1:
        raise ValueError("font size must be at least 1")
    if max_width <= 0:
        raise ValueError("max_width must be positive")


def measure(text: str, font: FontQuery) -> TextMetrics:
    """Measure ``text`` as it is, without wrapping: explicit newlines split the lines."""
    lines = text.split("\n") if text else []
    return TextMetrics(
        width=max((_line_width(line, font) for line in lines), default=0.0),
        height=_line_height(font) * len(lines),
        line_count=len(lines),
        lines=lines,
    )


def _split_word(word: str, max_width: float, font: FontQuery) -> list[str]:
    """Cut an over-long word into the longest character runs that fit ``max_width``."""
    chunks: list[str] = []
    current = ""
    for ch in word:
        trial = current + ch
        if current and _line_width(trial, font) > max_width:
            chunks.append(current)
            current = ch
        else:
            current = trial
    chunks.append(current)
    return chunks


def break_lines(text: str, max_width: float, font: FontQuery) -> list[str]:
    """Greedy word wrap of ``text`` at ``max_width``; explicit newlines start a new line.

    A word moves to the next line whole; only a word that alone exceeds ``max_width`` is split,
    character run by character run, so no character is ever dropped.
    """
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    if not text:
        return []
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = ""
        for word in words:
            trial = f"{current} {word}" if current else word
            if _line_width(trial, font) <= max_width:
                current = trial
                continue
            if current:
                lines.append(current)
            if _line_width(word, font) <= max_width:
                current = word
                continue
            chunks = _split_word(word, max_width, font)
            lines.extend(chunks[:-1])
            current = chunks[-1]
        lines.append(current)
    return lines


def fit(text: str, max_width: float, max_height: float, font: FontQuery, *, min_size: int = 8) -> FontQuery:
    """Shrink ``font`` (never below ``min_size``) until ``text`` wrapped at ``max_width`` fits.

    Returns the largest size that fits both the width and the height, or a ``min_size`` query
    when even that does not fit.
    """
    if min_size < 1:
        raise ValueError("min_size must be at least 1")
    for size in range(max(font.size, min_size), min_size - 1, -1):
        candidate = FontQuery(font.family, size, font.path)
        metrics = measure("\n".join(break_lines(text, max_width, candidate)), candidate)
        if metrics.width <= max_width and metrics.height <= max_height:
            return candidate
    return FontQuery(font.family, min_size, font.path)


def ellipsis(text: str, max_width: float, font: FontQuery) -> str:
    """Truncate ``text`` to one line of at most ``max_width``, ending in ``…``.

    ``text`` is returned unchanged when it already fits, and ``""`` when not even the marker fits.
    """
    if _line_width(text, font) <= max_width:
        return text
    if _line_width(_ELLIPSIS, font) > max_width:
        return ""
    for end in range(len(text), 0, -1):
        candidate = text[:end].rstrip() + _ELLIPSIS
        if _line_width(candidate, font) <= max_width:
            return candidate
    return ""


def align(text: str, width: int, align: str = "left") -> str:
    """Pad ``text`` to ``width`` characters for ``"left"``, ``"center"`` or ``"right"`` alignment.

    Text at least ``width`` characters long is returned unchanged; an unknown mode raises.
    """
    if align == "left":
        return text.ljust(width)
    if align == "center":
        return text.center(width)
    if align == "right":
        return text.rjust(width)
    raise ValueError(f"unknown align {align!r}; use 'left', 'center' or 'right'")


def overflow(
    text: str,
    max_width: float,
    font: FontQuery,
    mode: TextOverflow = TextOverflow.ELLIPSIS,
    *,
    marker: str = _ELLIPSIS,
) -> str:
    """Truncate ``text`` to one line of at most ``max_width`` according to ``mode``.

    ``TextOverflow.ELLIPSIS`` delegates to :func:`ellipsis` (always ``…``);
    ``TextOverflow.CLIP`` keeps the longest prefix that fits, with no marker;
    ``TextOverflow.MARKER`` keeps the longest prefix plus ``marker`` -- ``…`` by
    default, pass e.g. ``"▶"`` for a play glyph -- and returns ``""`` when not even
    the marker fits (or ``marker`` is empty). Text that already fits is returned
    unchanged in every mode. ``max_width`` must be positive and the font size at
    least 1, else ``ValueError``.
    """
    _check_box(max_width, font)
    if _line_width(text, font) <= max_width:
        return text
    selected = TextOverflow(mode)
    if selected is TextOverflow.ELLIPSIS:
        return ellipsis(text, max_width, font)
    if selected is TextOverflow.CLIP:
        for end in range(len(text), 0, -1):
            if _line_width(text[:end], font) <= max_width:
                return text[:end]
        return ""
    if not marker or _line_width(marker, font) > max_width:
        return ""
    for end in range(len(text), 0, -1):
        candidate = text[:end].rstrip() + marker
        if _line_width(candidate, font) <= max_width:
            return candidate
    return ""


def _space_padding(line: str, max_width: float, font: FontQuery) -> int:
    """How many trailing spaces still fit after ``line`` inside ``max_width``."""
    if _line_width(" ", font) <= 0:
        return 0
    count = 0
    while _line_width(line + " " * (count + 1), font) <= max_width:
        count += 1
    return count


def _justify_line(line: str, max_width: float, font: FontQuery) -> str:
    """Spread the spare width between the words of ``line``; a lone word cannot stretch."""
    words = line.split()
    if len(words) < 2 or _line_width(" ", font) <= 0:
        return line
    gaps = [1] * (len(words) - 1)

    def build() -> str:
        parts = [words[0]]
        for gap, word in zip(gaps, words[1:], strict=True):
            parts.extend((" " * gap, word))
        return "".join(parts)

    grew = True
    while grew:
        grew = False
        for index in range(len(gaps)):
            gaps[index] += 1
            if _line_width(build(), font) <= max_width:
                grew = True
            else:
                gaps[index] -= 1
    return build()


def _align_line(line: str, max_width: float, font: FontQuery, mode: TextAlign, *, stretch: bool) -> str:
    """Pad one already-fitted line to ``mode`` without ever exceeding ``max_width``."""
    if mode is TextAlign.JUSTIFY:
        return _justify_line(line, max_width, font) if stretch else line
    if mode is TextAlign.LEFT:
        return line
    padding = _space_padding(line, max_width, font)
    return align(line, len(line) + padding, mode.value)


def layout_block(
    text: str,
    max_width: float,
    font: FontQuery,
    *,
    align: TextAlign = TextAlign.LEFT,
    overflow_mode: TextOverflow = TextOverflow.ELLIPSIS,
) -> TextMetrics:
    """Wrap, truncate and align ``text`` into a block at most ``max_width`` wide.

    Lines are wrapped with :func:`break_lines` (one paragraph per explicit newline),
    every over-wide line is passed through :func:`overflow` with ``overflow_mode``,
    then padded according to ``align``:

    * ``LEFT`` leaves each line as it is; ``CENTER`` and ``RIGHT`` pad it with as
      many spaces as still fit (measured, not counted in characters);
    * ``JUSTIFY`` spreads the spare width between words on every line except the
      last line of each paragraph (a one-word line stays left), never past
      ``max_width``.

    ``max_width`` must be positive and the font size at least 1, else ``ValueError``.
    The returned :class:`TextMetrics` describes the aligned lines and its ``width``
    never exceeds ``max_width``.
    """
    _check_box(max_width, font)
    alignment = TextAlign(align)
    overflow_mode = TextOverflow(overflow_mode)
    if not text:
        return TextMetrics(width=0.0, height=0.0, line_count=0, lines=[])
    lines: list[str] = []
    for paragraph in text.split("\n"):
        wrapped = break_lines(paragraph, max_width, font) or [""]
        for index, line in enumerate(wrapped):
            fitted = overflow(line, max_width, font, overflow_mode)
            is_last = index == len(wrapped) - 1
            lines.append(_align_line(fitted, max_width, font, alignment, stretch=not is_last))
    return TextMetrics(
        width=max((_line_width(line, font) for line in lines), default=0.0),
        height=_line_height(font) * len(lines),
        line_count=len(lines),
        lines=lines,
    )
