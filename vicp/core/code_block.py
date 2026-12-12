"""Syntax-highlighted code blocks (Manim's ``Code`` mobject) as a layer.

Pygments lexes the code and a Pillow canvas draws it token by token with a
monospace font, an optional line-number gutter and a rounded background. The
renderer is deterministic and size-aware: the font shrinks (once) when the
longest line would overflow the frame, so a block never gets silently clipped.

Pygments is a small pure-Python dependency declared in ``pyproject.toml``; the
import stays inside the render function so importing this module is cheap.
"""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import find_font, load_font, text_width
from .schemas import CodeSource

_MONOSPACE = "DejaVu Sans Mono"
_STYLE_NAME = "monokai"
_DEFAULT_COLOR = "#e6e6e6"


def _token_lines(code: str, language: str) -> list[list[tuple[str, Any]]]:
    """Split the code into lines of (text, token_type) pairs via Pygments."""
    from pygments.lexers import TextLexer, get_lexer_by_name
    from pygments.util import ClassNotFound

    try:
        lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False)
    except ClassNotFound:
        lexer = TextLexer(stripnl=False, ensurenl=False)
    lines: list[list[tuple[str, Any]]] = [[]]
    for token_type, value in lexer.get_tokens(code):
        parts = value.split("\n")
        for index, part in enumerate(parts):
            if index:
                lines.append([])
            if part:
                lines[-1].append((part, token_type))
    # A trailing newline produces one empty final line; drop it.
    if lines and not lines[-1]:
        lines.pop()
    return lines or [[]]


def _token_color(style: Any, token_type: Any, fallback: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    entry = style.style_for_token(token_type)
    hex_color = entry.get("color")
    if not hex_color:
        return fallback
    return (int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16), 255)


def render_code(spec: CodeSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    from pygments.styles import get_style_by_name

    lines = _token_lines(spec.code, spec.language)
    style = get_style_by_name(_STYLE_NAME)
    base_color = rgba(spec.color)
    size = max(4, round(spec.size * height))
    pad = max(1, round(spec.padding * height))
    font_path = find_font(spec.code, _MONOSPACE)

    def measure(candidate_size: int) -> tuple[int, float]:
        gutter = 0
        if spec.line_numbers:
            digits = len(str(len(lines)))
            gutter = round(digits * text_width("0", font_path, candidate_size) + pad)
        widest = max((text_width(line_text, font_path, candidate_size) for line_text in _line_texts(lines)), default=0)
        return gutter, widest

    # One shrink pass so the widest line plus the gutter fits inside the frame.
    gutter, widest = measure(size)
    available = width - 2 * pad
    if gutter + widest > available and gutter + widest > 0:
        size = max(4, round(size * available / (gutter + widest)))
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


def _line_texts(lines: list[list[tuple[str, Any]]]) -> list[str]:
    return ["".join(text for text, _token in line) for line in lines]
