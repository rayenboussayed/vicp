"""Color palette presets (OpenFilm color system).

Pure data plus helpers: presets describe a background/foreground pair with an
accent, a muted tone and a highlight. Helpers validate hex strings, blend two
colors and translate a palette into CSS custom properties for web surfaces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")


@dataclass(frozen=True)
class Palette:
    """One named color theme; every field is a hex string (``#rgb``, ``#rrggbb`` or ``#rrggbbaa``)."""

    name: str
    background: str
    foreground: str
    accent: str
    muted: str
    highlight: str


PALETTES: dict[str, Palette] = {
    "suite": Palette("suite", "#0e0e12", "#f4f4f6", "#7c5cff", "#8b8b96", "#ffd166"),
    "midnight": Palette("midnight", "#0b1020", "#e6edf7", "#4f8cff", "#6b7a99", "#7ee787"),
    "paper": Palette("paper", "#f7f3ea", "#211f1b", "#b5451b", "#8a8377", "#f2b134"),
    "forest": Palette("forest", "#0f1f17", "#e8f2ea", "#4ade80", "#6b8f7a", "#fde68a"),
    "ember": Palette("ember", "#1a0f0d", "#f7ece8", "#ff6b35", "#9a7468", "#ffd166"),
    "ocean": Palette("ocean", "#061826", "#e6f4fb", "#22d3ee", "#5f8ba3", "#a7f3d0"),
    "mono": Palette("mono", "#111111", "#f2f2f2", "#ffffff", "#8a8a8a", "#d4d4d4"),
    "candy": Palette("candy", "#fff5fb", "#3b1d33", "#ff4d9d", "#a984a0", "#7c5cff"),
}


def get_palette(name: str) -> Palette | None:
    """Return the preset called ``name``, or ``None`` when it does not exist."""
    return PALETTES.get(name)


def list_palettes() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(PALETTES)


def validate_hex(value: str) -> bool:
    """Return whether ``value`` is a well-formed ``#rgb``, ``#rrggbb`` or ``#rrggbbaa`` color."""
    return _HEX_RE.fullmatch(value) is not None


def _to_rgb(value: str) -> tuple[int, int, int]:
    if not validate_hex(value):
        raise ValueError(f"invalid hex color: {value!r}")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)


def blend(a: str, b: str, t: float) -> str:
    """Blend color ``a`` toward ``b`` by ``t`` and return an ``#rrggbb`` color.

    ``t`` is clamped to ``[0, 1]``; alpha in an ``#rrggbbaa`` input is ignored.
    """
    ratio = max(0.0, min(1.0, t))
    ar, ag, ab = _to_rgb(a)
    br, bg, bb = _to_rgb(b)
    red = round(ar + (br - ar) * ratio)
    green = round(ag + (bg - ag) * ratio)
    blue = round(ab + (bb - ab) * ratio)
    return f"#{red:02x}{green:02x}{blue:02x}"


def to_css_vars(palette: Palette) -> dict[str, str]:
    """Return ``palette`` as CSS custom properties (``--color-bg``, ``--color-fg``, ...)."""
    return {
        "--color-bg": palette.background,
        "--color-fg": palette.foreground,
        "--color-accent": palette.accent,
        "--color-muted": palette.muted,
        "--color-highlight": palette.highlight,
    }
