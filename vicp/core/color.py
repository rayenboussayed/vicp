"""sRGB color value with linear-light conversion and keyframe animation (OpenFilm).

A :class:`Color` holds gamma-encoded sRGB channels in 0..1 (alpha included) and
converts to and from linear light with the exact sRGB transfer functions, so
blends and gradients can be computed physically. :func:`animated` maps a float
:class:`~vicp.core.keyframes.KeyframeTrack` onto a palette, the animatable-color
attribute of fframes' ``Color`` adapted to a keyframe model whose values are
scalars.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .keyframes import KeyframeTrack
from .palettes import validate_hex

_SRGB_LINEAR_CUTOFF = 0.04045
_SRGB_ENCODED_CUTOFF = 0.0031308


def _decode(channel: float) -> float:
    """sRGB EOTF: gamma-encoded channel to linear light."""
    if channel <= _SRGB_LINEAR_CUTOFF:
        return channel / 12.92
    return math.pow((channel + 0.055) / 1.055, 2.4)


def _encode(channel: float) -> float:
    """sRGB OETF: linear-light channel back to gamma encoding (the inverse of :func:`_decode`)."""
    if channel <= _SRGB_ENCODED_CUTOFF:
        return channel * 12.92
    return 1.055 * math.pow(channel, 1.0 / 2.4) - 0.055


def _to_byte(channel: float) -> int:
    """Quantise a 0..1 channel to an 8-bit integer."""
    return round(channel * 255.0)


def _validate_channel(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")


@dataclass(frozen=True)
class Color:
    """An sRGB color with alpha, each channel in 0..1.

    Attributes:
        r: Red channel, gamma-encoded sRGB.
        g: Green channel, gamma-encoded sRGB.
        b: Blue channel, gamma-encoded sRGB.
        a: Alpha, 0 (transparent) to 1 (opaque).

    Raises:
        ValueError: A channel is out of range or not a finite number.
    """

    r: float
    g: float
    b: float
    a: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (("r", self.r), ("g", self.g), ("b", self.b), ("a", self.a)):
            _validate_channel(name, value)

    @classmethod
    def from_hex(cls, value: str) -> Color:
        """Parse ``#rrggbb`` or ``#rrggbbaa``.

        Raises:
            ValueError: ``value`` is not a 6- or 8-digit hex color.
        """
        if not validate_hex(value) or len(value) not in (7, 9):
            raise ValueError(f"expected #rrggbb or #rrggbbaa, got {value!r}")
        digits = value[1:]
        red, green, blue = (int(digits[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        alpha = int(digits[6:8], 16) / 255.0 if len(digits) == 8 else 1.0
        return cls(red, green, blue, alpha)

    @classmethod
    def from_rgb8(cls, r: int, g: int, b: int) -> Color:
        """Build an opaque color from 8-bit channels.

        Raises:
            ValueError: A channel is outside 0..255.
        """
        for name, value in (("r", r), ("g", g), ("b", b)):
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be in [0, 255], got {value}")
        return cls(r / 255.0, g / 255.0, b / 255.0)

    @classmethod
    def from_linear(cls, r: float, g: float, b: float) -> Color:
        """Build an opaque color from linear-light channels, applying the sRGB OETF.

        Raises:
            ValueError: A channel encodes to a value outside 0..1 (input outside 0..1).
        """
        return cls(_encode(r), _encode(g), _encode(b))

    @classmethod
    def black(cls) -> Color:
        """Opaque black."""
        return cls(0.0, 0.0, 0.0)

    @classmethod
    def white(cls) -> Color:
        """Opaque white."""
        return cls(1.0, 1.0, 1.0)

    @classmethod
    def transparent(cls) -> Color:
        """Fully transparent black."""
        return cls(0.0, 0.0, 0.0, 0.0)

    def to_hex(self, include_alpha: bool = False) -> str:
        """``#rrggbb``, or ``#rrggbbaa`` when ``include_alpha`` is true."""
        red, green, blue = self.to_rgb8()
        text = f"#{red:02x}{green:02x}{blue:02x}"
        if include_alpha:
            text += f"{_to_byte(self.a):02x}"
        return text

    def to_rgb8(self) -> tuple[int, int, int]:
        """The color channels quantised to 8-bit integers."""
        return _to_byte(self.r), _to_byte(self.g), _to_byte(self.b)

    def to_linear(self) -> tuple[float, float, float]:
        """The color channels in linear light (sRGB EOTF applied)."""
        return _decode(self.r), _decode(self.g), _decode(self.b)

    def to_css(self) -> str:
        """``rgb(...)`` for an opaque color, ``rgba(...)`` otherwise."""
        red, green, blue = self.to_rgb8()
        if self.a == 1.0:
            return f"rgb({red}, {green}, {blue})"
        return f"rgba({red}, {green}, {blue}, {self.a:g})"

    def lerp(self, other: Color, t: float) -> Color:
        """Blend towards ``other`` by ``t``, clamped to [0, 1].

        The color channels are interpolated in linear light (so the midpoint is
        perceptually closer to the eye's response than an sRGB blend), then
        encoded back; alpha is interpolated directly. Interpolating in linear
        light is the standard for physically correct compositing and gradients.

        Raises:
            ValueError: ``t`` is not a finite number.
        """
        if not math.isfinite(t):
            raise ValueError(f"t must be finite, got {t!r}")
        u = max(0.0, min(1.0, t))
        r1, g1, b1 = self.to_linear()
        r2, g2, b2 = other.to_linear()
        blended = Color.from_linear(r1 + (r2 - r1) * u, g1 + (g2 - g1) * u, b1 + (b2 - b1) * u)
        return blended.with_alpha(self.a + (other.a - self.a) * u)

    def with_alpha(self, a: float) -> Color:
        """A copy of this color with alpha ``a``.

        Raises:
            ValueError: ``a`` is out of range or not finite.
        """
        return Color(self.r, self.g, self.b, a)

    @staticmethod
    def mix(a: Color, b: Color, t: float) -> Color:
        """Blend ``a`` towards ``b`` by ``t``; see :meth:`lerp`."""
        return a.lerp(b, t)


def animated(colors: list[Color], track: KeyframeTrack) -> list[Color]:
    """One color per keyframe of ``track``, in track order.

    ``KeyframeTrack`` values are floats, so each keyframe value is read as an
    index into ``colors``: rounded to the nearest entry and clamped to the
    palette's range. Times are the keyframes' own; the result lines up with
    ``track.keyframes`` one to one.

    Raises:
        ValueError: ``colors`` is empty, or a keyframe value is not finite.
    """
    if not colors:
        raise ValueError("animated needs at least one color")
    last = len(colors) - 1
    result: list[Color] = []
    for keyframe in track.keyframes:
        if not math.isfinite(keyframe.value):
            raise ValueError(f"keyframe value must be finite, got {keyframe.value!r}")
        result.append(colors[min(last, max(0, round(keyframe.value)))])
    return result
