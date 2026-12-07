"""Caption style presets (OpenFilm caption tracks): typography and ASS output.

A :class:`CaptionStyle` bundles the look of a burned-in caption track — font,
size as a fraction of frame height, colours, outline, optional box, words per
cue and vertical placement — so caption renderers, storyboards and export
tools share one vocabulary. :func:`resolve_size` and :func:`to_ass_header`
turn a preset into pixels and into an ASS ``Style:`` line for a target frame.

Colours are ``#RRGGBB``. ASS stores colours as ``&HAABBGGRR`` (alpha inverted,
``00`` opaque), so :func:`to_ass_header` converts them, puts the highlight
colour in the secondary slot karaoke fills from, and gives a style with a
``background`` ``BorderStyle=3``. ASS has no case transform, so ``uppercase``
is applied to the caption text by the renderer, not by the style line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Position = Literal["bottom", "center", "top"]

# ASS alignment codes: bottom centre, middle centre, top centre.
_ALIGNMENT: dict[Position, int] = {"bottom": 2, "center": 5, "top": 8}
_MARGIN_X_RATIO = 0.06
_MARGIN_Y_RATIO = 0.07
# ASS alpha for caption boxes: 00 opaque, FF transparent.
_BOX_ALPHA = 0x80
_SHADOW_ALPHA = 0x80


@dataclass(frozen=True)
class CaptionStyle:
    """One caption-track preset.

    ``size_ratio`` is the font size as a fraction of the frame height,
    ``color``/``highlight`` are ``#RRGGBB`` fills for normal and active words,
    ``stroke`` is the outline width in pixels, ``background`` is a
    ``#RRGGBB`` box colour or ``None`` for no box, ``max_words`` caps words per
    cue, ``position`` is where the track sits vertically and ``uppercase`` asks
    the renderer to upper-case the caption text.
    """

    name: str
    font: str
    size_ratio: float
    color: str
    highlight: str
    stroke: int
    background: str | None
    max_words: int
    position: Position
    uppercase: bool


STYLES: dict[str, CaptionStyle] = {
    "clean": CaptionStyle("clean", "Inter SemiBold", 0.045, "#FFFFFF", "#FFD54A", 3, None, 6, "bottom", False),
    "karaoke": CaptionStyle(
        "karaoke", "Montserrat ExtraBold", 0.058, "#FFFFFF", "#FFE066", 4, None, 3, "bottom", False
    ),
    "tiktok": CaptionStyle("tiktok", "Montserrat Black", 0.070, "#FFFFFF", "#FE2C55", 5, None, 3, "center", True),
    "documentary": CaptionStyle(
        "documentary", "Source Serif 4", 0.038, "#F5F1E8", "#D4A24C", 2, None, 8, "bottom", False
    ),
    "bold_yellow": CaptionStyle(
        "bold_yellow", "Montserrat Black", 0.065, "#FFD400", "#FFFFFF", 5, None, 4, "bottom", True
    ),
    "minimal": CaptionStyle("minimal", "Inter", 0.032, "#FFFFFF", "#FFFFFF", 0, None, 10, "bottom", False),
    "neon": CaptionStyle("neon", "Rajdhani Bold", 0.056, "#F0FFFF", "#00E5FF", 4, None, 4, "center", True),
    "boxed": CaptionStyle("boxed", "Roboto Bold", 0.048, "#FFFFFF", "#FFD54A", 0, "#111111", 5, "bottom", False),
}


def get_style(name: str) -> CaptionStyle | None:
    """Return the preset called ``name``, or ``None`` when it does not exist."""
    return STYLES.get(name)


def list_styles() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(STYLES)


def _ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert ``#RRGGBB`` to ASS ``&HAABBGGRR``; ``alpha`` is 0 opaque, 255 transparent."""
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"expected a #RRGGBB colour, got {hex_color!r}")
    red = int(value[0:2], 16)
    green = int(value[2:4], 16)
    blue = int(value[4:6], 16)
    return f"&H{alpha:02X}{blue:02X}{green:02X}{red:02X}"


def resolve_size(style: CaptionStyle, height: int) -> int:
    """Return the pixel font size for ``style`` on a frame ``height`` pixels tall.

    The result is at least 1 pixel so tiny thumbnails still render readable text.

    Raises:
        ValueError: if ``height`` is not positive.
    """
    if height <= 0:
        raise ValueError("height must be positive")
    return max(1, round(height * style.size_ratio))


def to_ass_header(style: CaptionStyle, width: int, height: int) -> str:
    """Return the ASS ``Style:`` line for ``style`` on a ``width`` x ``height`` frame.

    The line carries the style name, the resolved pixel size, the highlight
    colour in the secondary slot, a black outline, ``BorderStyle=3`` with a
    translucent box when ``style.background`` is set, and the alignment that
    matches ``style.position``.

    Raises:
        ValueError: if ``width``/``height`` is not positive or a colour is not
            ``#RRGGBB``.
    """
    if width <= 0:
        raise ValueError("width must be positive")
    size = resolve_size(style, height)
    border_style = 3 if style.background is not None else 1
    back_colour = (
        _ass_color(style.background, _BOX_ALPHA) if style.background is not None else f"&H{_SHADOW_ALPHA:02X}000000"
    )
    fields = [
        style.name,
        style.font,
        str(size),
        _ass_color(style.color),
        _ass_color(style.highlight),
        "&H00000000",
        back_colour,
        "0",
        "0",
        "0",
        "0",
        "100",
        "100",
        "0",
        "0",
        str(border_style),
        str(style.stroke),
        "0",
        str(_ALIGNMENT[style.position]),
        str(round(width * _MARGIN_X_RATIO)),
        str(round(width * _MARGIN_X_RATIO)),
        str(round(height * _MARGIN_Y_RATIO)),
        "1",
    ]
    return "Style: " + ",".join(fields)
