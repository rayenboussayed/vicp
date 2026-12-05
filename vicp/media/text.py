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
from pathlib import Path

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


def wrap(text: str, font: FontType, max_px: float, direction: str | None) -> list[str]:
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
        lines.append(line)
    return lines


def render_text(spec: TextSource, frame_w: int, frame_h: int, font_path: str, chars: int | None = None) -> Image.Image:
    """Draw a text block as an RGBA image sized to its content."""
    text = spec.text if chars is None else spec.text[:chars]
    if not text.strip():
        return Image.new("RGBA", (1, 1))
    missing = missing_glyphs(font_path, text)
    if missing:
        raise ValueError(f"font {Path(font_path).name} lacks {missing!r}")
    size = max(4, round(spec.size * frame_h))
    font = load_font(font_path, size)
    direction = text_direction(text, spec.direction)
    lines = wrap(text, font, spec.max_width * frame_w, direction)
    widths = [font.getlength(line, direction=direction) for line in lines]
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
            x = {"left": pad, "center": (w - lw) / 2, "right": w - pad - lw}[spec.align]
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
    return img
