"""Text rendering with Pillow: font discovery by glyph coverage, right-to-left shaping, outline, glow, pill.

Lessons applied from real runs: Pillow's BASIC layout draws Arabic disconnected and reversed, so right-to-left
text is refused unless libraqm is available; a font subset that misses Latin letters or digits draws boxes, so
every string is checked against the font's character map before it is drawn.
"""

from __future__ import annotations

import functools
import math
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from .. import fonts
from ..cache import cached
from ..schemas import TextSource
from .colors import rgba

RAQM = features.check("raqm")
FontType = ImageFont.FreeTypeFont


def is_rtl(text: str) -> bool:
    """True when the first strongly directional character is right-to-left (Arabic, Hebrew, ...)."""
    for ch in text:
        bidi = unicodedata.bidirectional(ch)
        if bidi in ("R", "AL"):
            return True
        if bidi == "L":
            return False
    return False


@cached(namespace="fonts")
def _cmap(path: str) -> frozenset[int]:
    with TTFont(path, fontNumber=0, lazy=True) as font:
        return frozenset(font.getBestCmap() or {})


def _is_noncharacter(cp: int) -> bool:
    """Unicode noncharacters (U+FDD0-U+FDEF and any U+nFFFE/U+nFFFF): never renderable."""
    return 0xFDD0 <= cp <= 0xFDEF or (cp & 0xFFFF) in (0xFFFE, 0xFFFF)


def missing_glyphs(path: str, text: str) -> str:
    cmap = _cmap(path)
    return "".join(sorted({c for c in text if not c.isspace() and (_is_noncharacter(ord(c)) or ord(c) not in cmap)}))


@cached(namespace="fonts")
def _fc_list(pattern: str) -> tuple[str, ...]:
    if shutil.which("fc-list") is None:
        return ()
    out = subprocess.run(["fc-list", "--format", "%{file}\n", pattern], capture_output=True, text=True, check=False)
    return tuple(sorted(p for p in out.stdout.splitlines() if p.lower().endswith((".ttf", ".otf", ".ttc"))))


def _font_rank(path: str) -> tuple[int, int, str]:
    """Prefer plain sans faces (Noto, DejaVu, Fira) over serif, mono, condensed and light variants."""
    name = Path(path).name.lower()
    odd = any(k in name for k in ("serif", "mono", "condensed", "light", "thin", "italic", "oblique"))
    family = next((i for i, k in enumerate(("notosans", "dejavusans", "firasans")) if k in name), 9)
    return odd, family, name


def find_font(text: str, family: str | None = None) -> str:
    """Path of an installed font covering every character of ``text``, preferring ``family``.

    With no family (or ``"auto"``) the glyph-coverage index in :mod:`vicp.fonts` wins, so user uploads
    in ``Settings.fonts_dir`` are preferred; ``fc-list`` stays as the fallback when it finds nothing.
    """
    if family is None or family.lower() == "auto":
        covering = fonts.find_font(text)
        if covering is not None and not missing_glyphs(str(covering), text):
            return str(covering)
    charset = " ".join(f"{ord(c):x}" for c in sorted(set(text)) if not c.isspace())
    for pattern in ([f"{family}:charset={charset}"] if family else []) + [f":charset={charset}"]:
        found = _fc_list(pattern)
        if found:
            return min(found, key=_font_rank)
    raise ValueError(f"no installed font covers {text[:40]!r}; upload a .ttf/.otf/.ttc asset and set 'font'")


@functools.lru_cache(maxsize=64)
def load_font(path: str, size: int) -> FontType:
    engine = ImageFont.Layout.RAQM if RAQM else ImageFont.Layout.BASIC
    return ImageFont.truetype(path, size, layout_engine=engine)


def text_direction(text: str, direction: str = "auto") -> str | None:
    """'rtl' or 'ltr' for Pillow's RAQM layout; None (layout default) without libraqm, where RTL is refused."""
    rtl = direction == "rtl" or (direction == "auto" and is_rtl(text))
    if not RAQM:
        if rtl:
            raise RuntimeError("right-to-left text needs Pillow built with libraqm (it would render reversed)")
        return None
    return "rtl" if rtl else "ltr"


def _split_long(word: str, font: FontType, max_px: float, direction: str | None) -> list[str]:
    """Maximal character chunks of ``word`` fitting ``max_px``; a chunk is never empty (one character
    wider than ``max_px`` stays whole, since nothing narrower exists to emit)."""
    chunks: list[str] = []
    chunk = ""
    for char in word:
        trial = chunk + char
        if chunk and font.getlength(trial, direction=direction) > max_px:
            chunks.append(chunk)
            chunk = char
        else:
            chunk = trial
    chunks.append(chunk)
    return chunks


def _break_lines(text: str, font: FontType, max_px: float, direction: str | None, *, break_long: bool) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            trial = f"{line} {word}" if line else word
            if line and font.getlength(trial, direction=direction) > max_px:
                lines.append(line)
                line = word
            else:
                line = trial
            if break_long and font.getlength(line, direction=direction) > max_px:
                chunks = _split_long(line, font, max_px, direction)
                lines.extend(chunks[:-1])
                line = chunks[-1]
        lines.append(line)
    return lines


def wrap(text: str, font: FontType, max_px: float, direction: str | None) -> list[str]:
    """Greedy word wrap of already-loaded ``font``; a word wider than ``max_px`` keeps its own line whole."""
    return _break_lines(text, font, max_px, direction, break_long=False)


_WORD_STRIP = ".,!?;:()[]{}'\"\u00ab\u00bb\u2026-\u2013\u2014"


def word_key(word: str) -> str:
    """Normalized word used to match emphasis/highlight entries to rendered words."""
    return word.lower().strip(_WORD_STRIP)


def run_spans(lines: list[str], needle: str) -> list[tuple[int, int, int]]:
    """(line index, start column, end column) for every occurrence of ``needle``.

    Matching happens on the lines joined by single spaces, so a run that the
    wrapper split across two lines still paints its pieces on both. A needle
    copied from the source text may carry the explicit line break itself, so
    CRLF/CR/LF breaks map onto the joining space one-to-one (in that order,
    mirroring the source-text normalization in :func:`render_text`).
    """
    if not needle:
        return []
    needle = needle.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ")
    virtual = " ".join(lines)
    spans: list[tuple[int, int, int]] = []
    at = virtual.find(needle)
    while at >= 0:
        end = at + len(needle)
        cursor = 0
        for index, line in enumerate(lines):
            line_start, line_end = cursor, cursor + len(line)
            overlap_start, overlap_end = max(at, line_start), min(end, line_end)
            if overlap_start < overlap_end:
                spans.append((index, overlap_start - line_start, overlap_end - line_start))
            cursor = line_end + 1  # the joining space
        at = virtual.find(needle, at + 1)  # overlapping occurrences paint too
    return spans


def line_x(align: str, w: int, pad: int, line_w: float, indent: int) -> float:
    """Left edge of a line's text: align the whole item (indent included), then step past it.

    The item is bullet plus text, so aligning only the text and then adding the
    indent would push centered/right-aligned text past the image edge.
    """
    base = {"left": pad, "center": (w - line_w) / 2, "right": w - pad - line_w}[align]
    return base + indent


@dataclass(frozen=True)
class _Line:
    """One laid-out line: text, left indent in px, and whether it opens a bullet item."""

    text: str
    indent: int = 0
    bullet: bool = False


def layout_lines(
    text: str, font: FontType, max_width: float, direction: str | None, bullets: bool = False
) -> list[_Line]:
    """Wrapped lines plus hanging-indent metadata.

    Without ``bullets`` this is exactly :func:`wrap`. With it, each paragraph
    (split on newlines) is bulleted and every wrapped line is indented by the
    bullet width so continuation lines align under the item text
    (Manim BulletedList).
    """
    if not bullets:
        return [_Line(line) for line in wrap(text, font, max_width, direction)]
    bullet = "\u2022 "
    bullet_w = round(font.getlength(bullet))
    laid: list[_Line] = []
    for paragraph in text.split("\n"):
        wrapped = wrap(paragraph, font, max(1.0, max_width - bullet_w), direction)
        laid.extend(_Line(line, bullet_w, index == 0 and bool(line)) for index, line in enumerate(wrapped))
    return laid


def text_width(text: str, font: str, size: int, direction: str | None = None) -> float:
    """Advance width in px of ``text`` set in ``font`` (a path, see :func:`find_font`) at ``size`` px."""
    return load_font(font, size).getlength(text, direction=direction)


def text_break_lines(text: str, font: str, size: int, max_width: float, direction: str | None = None) -> list[str]:
    """Greedy word wrap at ``size`` px; unlike :func:`wrap`, a word wider than ``max_width`` is broken by
    characters, so no returned line exceeds ``max_width`` (except a single character wider than it)."""
    return _break_lines(text, load_font(font, size), max_width, direction, break_long=True)


def text_fit(
    text: str,
    font: str,
    size: int,
    max_width: float,
    max_lines: int,
    overflow: Literal["ellipsis", "clip", "shrink"],
    direction: str | None = None,
) -> tuple[list[str], int]:
    """Wrap ``text`` in ``font`` at ``size`` px to at most ``max_lines`` lines of ``max_width`` px.

    Returns ``(lines, chosen_size)``. ``overflow`` decides what happens when the text needs more
    lines: ``"shrink"`` reduces the size (one px at a time, floor 1) until it fits - at size 1 the
    lines are returned as-is even if they still overflow; ``"clip"`` hard-truncates to the first
    ``max_lines`` lines; ``"ellipsis"`` keeps the first ``max_lines`` lines and truncates the last
    of them with "…" until it fits ``max_width``. Lines come from :func:`text_break_lines`, so they
    fit ``max_width`` even in ``shrink``/``clip`` modes.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    if max_lines < 1:
        raise ValueError("max_lines must be at least 1")
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    mode: str = overflow  # widened: Literal is static-only, and mypy flags a wildcard after an exhaustive match
    match mode:
        case "shrink":
            chosen = size
            lines = text_break_lines(text, font, chosen, max_width, direction)
            while len(lines) > max_lines and chosen > 1:
                chosen -= 1
                lines = text_break_lines(text, font, chosen, max_width, direction)
            return lines, chosen
        case "clip":
            return text_break_lines(text, font, size, max_width, direction)[:max_lines], size
        case "ellipsis":
            lines = text_break_lines(text, font, size, max_width, direction)
            if len(lines) <= max_lines:
                return lines, size
            kept = lines[:max_lines]
            last = kept[-1].rstrip()
            while last and text_width(last + "…", font, size, direction) > max_width:
                last = last[:-1].rstrip()
            kept[-1] = f"{last}…" if text_width(f"{last}…", font, size, direction) <= max_width else ""
            return kept, size
        case _:
            raise ValueError(f"unknown overflow {overflow!r}: expected 'ellipsis', 'clip' or 'shrink'")


def render_text(spec: TextSource, frame_w: int, frame_h: int, font_path: str, chars: int | None = None) -> Image.Image:
    """Draw a text block as an RGBA image sized to its content."""
    # Line splitting assumes LF, and a raw tab draws a tofu box: normalize first.
    text = (spec.text if chars is None else spec.text[:chars]).replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
    if not text.strip():
        return Image.new("RGBA", (1, 1))
    missing = missing_glyphs(font_path, text + ("\u2022" if spec.bullets else ""))
    if missing:
        raise ValueError(f"font {Path(font_path).name} lacks {missing!r}")
    size = max(4, round(spec.size * frame_h))
    font = load_font(font_path, size)
    direction = text_direction(text, spec.direction)
    laid = layout_lines(text, font, spec.max_width * frame_w, direction, bullets=spec.bullets)
    lines = [line.text for line in laid]
    indents = [line.indent for line in laid]
    widths = [indent + font.getlength(line, direction=direction) for line, indent in zip(lines, indents, strict=True)]
    ascent, descent = font.getmetrics()
    line_h = max(round(size * spec.line_spacing), ascent + descent)
    stroke = round(spec.stroke * size)
    glow = round(spec.glow_radius * size) if spec.glow else 0
    pill = round(0.35 * size) if spec.background else 0
    pad = stroke + 2 * glow + pill + 2
    w = math.ceil(max(widths)) + 2 * pad
    h = line_h * (len(lines) - 1) + ascent + descent + 2 * pad
    img = Image.new("RGBA", (w, h))

    def draw_lines(layer: Image.Image, fill: tuple[int, ...], stroke_w: int, stroke_fill: tuple[int, ...]) -> None:
        d = ImageDraw.Draw(layer)
        for i, (line, lw) in enumerate(zip(lines, widths, strict=True)):
            x = line_x(spec.align, w, pad, lw, indents[i])
            if laid[i].bullet:
                # The bullet hangs left of the indented item text.
                d.text(
                    (x - indents[i], pad + i * line_h),
                    "\u2022 ",
                    font=font,
                    fill=fill,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_fill,
                    direction=direction,
                )
            d.text(
                (x, pad + i * line_h),
                line,
                font=font,
                fill=fill,
                stroke_width=stroke_w,
                stroke_fill=stroke_fill,
                direction=direction,
            )

    if spec.background:
        ImageDraw.Draw(img).rounded_rectangle(
            [glow, glow, w - 1 - glow, h - 1 - glow], radius=size // 2, fill=rgba(spec.background)
        )
    if spec.glow:
        halo = Image.new("RGBA", (w, h))
        draw_lines(halo, rgba(spec.glow), stroke + max(1, glow // 3), rgba(spec.glow))
        img.alpha_composite(halo.filter(ImageFilter.GaussianBlur(max(1, glow / 2))))
    draw_lines(img, rgba(spec.color), stroke, rgba(spec.stroke_color))
    if spec.emphasis or spec.highlight or spec.runs:
        # Manim's Text(t2c=...): repaint listed words in the accent colour at
        # their measured position; ``highlight`` is Manim's word -> colour map.
        # Right-to-left lines mirror the logical order (first word at the right
        # edge), so repaint positions mirror within the line's text width and
        # each fragment is drawn with the line direction. Spaces break Arabic
        # joining between words, so per-word shaping matches the full line.
        rtl = direction == "rtl"
        d = ImageDraw.Draw(img)
        accent = rgba(spec.emphasis_color)
        wanted = {word_key(word) for word in spec.emphasis}
        highlights = {word_key(word): rgba(color) for word, color in spec.highlight.items()}
        for index, line in enumerate(lines):
            start_x = line_x(spec.align, w, pad, widths[index], indents[index])
            text_w = widths[index] - indents[index]
            baseline = pad + index * line_h
            cursor = start_x
            for word in line.split(" "):
                key = word_key(word)
                word_color = highlights.get(key)
                if word_color is None and key in wanted:
                    word_color = accent
                if word_color is not None:
                    word_w = font.getlength(word, direction=direction)
                    paint_x = start_x + text_w - (cursor - start_x) - word_w if rtl else cursor
                    d.text((paint_x, baseline), word, font=font, fill=word_color, direction=direction)
                cursor += font.getlength(word + " ", direction=direction)
        for run in spec.runs:
            for index, start, end in run_spans(lines, run.text):
                run_x = line_x(spec.align, w, pad, widths[index], indents[index])
                if rtl:
                    text_w = widths[index] - indents[index]
                    prefix_w = font.getlength(lines[index][:start], direction=direction)
                    run_w = font.getlength(lines[index][start:end], direction=direction)
                    paint_x = run_x + text_w - prefix_w - run_w
                else:
                    paint_x = run_x + font.getlength(lines[index][:start], direction=direction)
                d.text(
                    (paint_x, pad + index * line_h),
                    lines[index][start:end],
                    font=font,
                    fill=rgba(run.color),
                    direction=direction,
                )
    if spec.underline or spec.strike:
        # Annotation lines follow each rendered line's own width and alignment.
        d = ImageDraw.Draw(img)
        line_color = rgba(spec.color)
        thickness = max(1, round(size * 0.06))
        for index, line_w in enumerate(widths):
            x = line_x(spec.align, w, pad, line_w, indents[index])
            text_w = line_w - indents[index]  # annotate the text, not the hanging indent
            baseline = pad + index * line_h + ascent
            if spec.underline:
                y = baseline + descent * 0.5
                d.rectangle((x, y, x + text_w, y + thickness), fill=line_color)
            if spec.strike:
                y = pad + index * line_h + ascent * 0.55
                d.rectangle((x, y, x + text_w, y + thickness), fill=line_color)
    return img
