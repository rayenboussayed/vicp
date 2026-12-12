"""Syntax-highlighted code blocks (Manim's ``Code`` mobject) as a layer.

Pygments lexes the code and a Pillow canvas draws it token by token with a
monospace font, an optional line-number gutter and a rounded background. The
renderer is deterministic and size-aware: the font shrinks (once) when the
longest line would overflow the frame, so a block never gets silently clipped.
"""

from __future__ import annotations

from typing import Protocol

from PIL import Image, ImageDraw
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound

from .media.colors import rgba
from .media.text import find_font, load_font, text_width
from .schemas import CodeSource

_MONOSPACE = "DejaVu Sans Mono"
_STYLE_NAME = "monokai"


class _Style(Protocol):
    """The slice of a Pygments style the renderer uses."""

    def style_for_token(self, token: object) -> dict[str, object]: ...


def _token_lines(code: str, language: str) -> list[list[tuple[str, object]]]:
    """Split the code into lines of (text, token_type) pairs via Pygments."""
    try:
        lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False)
    except ClassNotFound:
        lexer = TextLexer(stripnl=False, ensurenl=False)
    lines: list[list[tuple[str, object]]] = [[]]
    for token_type, value in lexer.get_tokens(code):
        for index, part in enumerate(value.split("\n")):
            if index:
                lines.append([])
            if part:
                lines[-1].append((part, token_type))
    # A trailing newline produces one empty final line; drop it.
    if lines and not lines[-1]:
        lines.pop()
    return lines or [[]]


def _token_color(style: _Style, token_type: object, fallback: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    hex_color = style.style_for_token(token_type).get("color")
    # Pygments colours are bare hex ("ff8000"); rgba() wants the CSS "#" form.
    return rgba(f"#{hex_color}") if isinstance(hex_color, str) and hex_color else fallback


def _line_texts(lines: list[list[tuple[str, object]]]) -> list[str]:
    return ["".join(text for text, _token in line) for line in lines]


def render_code(spec: CodeSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    lines = _token_lines(spec.code, spec.language)
    style = get_style_by_name(_STYLE_NAME)
    base_color = rgba(spec.color)
    size = max(4, round(spec.size * height))
    pad = max(1, round(spec.padding * height))
    font_path = find_font(spec.code, _MONOSPACE)
    texts = _line_texts(lines)

    def measure(candidate_size: int) -> tuple[int, float]:
        gutter = 0
        if spec.line_numbers:
            digits = len(str(len(lines)))
            gutter = round(digits * text_width("0", font_path, candidate_size) + pad)
        widest = max((text_width(line_text, font_path, candidate_size) for line_text in texts), default=0)
        return gutter, widest

    # One shrink pass so the widest line plus the gutter fits the width and
    # every line fits the height (never silently clipped).
    gutter, widest = measure(size)
    available = width - 2 * pad
    width_factor = available / (gutter + widest) if gutter + widest > available and gutter + widest > 0 else 1.0
    height_factor = (
        (height - 2 * pad) / (size * 1.4 * len(lines)) if size * 1.4 * len(lines) > height - 2 * pad else 1.0
    )
    factor = min(width_factor, height_factor)
    if factor < 1.0:
        size = max(4, round(size * factor))
        gutter, widest = measure(size)
    font = load_font(font_path, size)
    line_height = round(size * 1.4)
    block_w = min(width, gutter + widest + 2 * pad)
    block_h = min(height, line_height * len(lines) + 2 * pad)
    left = (width - block_w) / 2
    top = (height - block_h) / 2

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if spec.background is not None:
        draw.rounded_rectangle(
            (left, top, left + block_w, top + block_h), radius=max(2, pad // 2), fill=rgba(spec.background)
        )
    y = top + pad
    for index, line in enumerate(lines):
        x = left + pad
        if spec.line_numbers:
            number = str(index + 1)
            draw.text(
                (x + gutter - pad - text_width(number, font_path, size), y),
                number,
                font=font,
                fill=(150, 150, 160, 255),
            )
            x += gutter
        for text, token_type in line:
            draw.text((x, y), text, font=font, fill=_token_color(style, token_type, base_color))
            x += text_width(text, font_path, size)
        y += line_height
    return img
