"""Color scopes: histogram, waveform, vectorscope, curves, wheels (OpenFilm #43)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class Histogram:
    bins: list[int] = field(default_factory=list)
    red: list[int] = field(default_factory=list)
    green: list[int] = field(default_factory=list)
    blue: list[int] = field(default_factory=list)


def histogram(path: str, bins: int = 256) -> Histogram:
    """Compute luminance + per-channel histograms for an image."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.uint8)
    h, _ = np.histogram(lum, bins=bins, range=(0, 256))
    r, _ = np.histogram(arr[..., 0], bins=bins, range=(0, 256))
    g, _ = np.histogram(arr[..., 1], bins=bins, range=(0, 256))
    b, _ = np.histogram(arr[..., 2], bins=bins, range=(0, 256))
    return Histogram(bins=list(map(int, h)), red=list(map(int, r)), green=list(map(int, g)), blue=list(map(int, b)))


@dataclass
class Waveform:
    columns: int
    rows: int
    data: list[list[int]] = field(default_factory=list)


def waveform(path: str, columns: int = 256, rows: int = 256) -> Waveform:
    """Compute a luminance waveform (x = column, y = luma bucket)."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.uint8)
    h, w = lum.shape
    data = np.zeros((rows, columns), dtype=np.int64)
    # Map each source column to an output column, each luma value to a row.
    xs = (np.arange(w) * columns // max(w, 1)).clip(0, columns - 1)
    ys = (lum.astype(np.int64) * (rows - 1) // 255).clip(0, rows - 1)
    np.add.at(data, (ys.reshape(-1), np.tile(xs, h)), 1)
    return Waveform(columns=columns, rows=rows, data=data.tolist())


@dataclass
class Vectorscope:
    size: int
    data: list[list[int]] = field(default_factory=list)


def vectorscope(path: str, size: int = 256) -> Vectorscope:
    """Compute a Cb/Cr vectorscope density grid."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    xi = cb.astype(np.int64).clip(0, 255) * (size - 1) // 255
    yi = cr.astype(np.int64).clip(0, 255) * (size - 1) // 255
    data = np.zeros((size, size), dtype=np.int64)
    np.add.at(data, (yi.reshape(-1), xi.reshape(-1)), 1)
    return Vectorscope(size=size, data=data.tolist())


def curve_lut(points: list[tuple[float, float]]) -> list[int]:
    """Build a 256-entry LUT from control points (linear interpolation)."""
    if not points:
        return list(range(256))
    pts = sorted((max(0.0, min(1.0, x)), max(0.0, min(1.0, y))) for x, y in points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    lut: list[int] = []
    for i in range(256):
        x = i / 255.0
        if x <= xs[0]:
            y = ys[0]
        elif x >= xs[-1]:
            y = ys[-1]
        else:
            for j in range(len(xs) - 1):
                if xs[j] <= x <= xs[j + 1]:
                    span = xs[j + 1] - xs[j]
                    t = 0.0 if span == 0 else (x - xs[j]) / span
                    y = ys[j] + (ys[j + 1] - ys[j]) * t
                    break
            else:
                y = x
        lut.append(round(max(0.0, min(1.0, y)) * 255))
    return lut


def apply_curve(path: str, output: str, points: list[tuple[float, float]]) -> dict[str, Any]:
    """Apply a curve LUT to an image and save it."""
    lut = curve_lut(points)
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    out = np.stack([np.take(np.array(lut), arr[..., c]) for c in range(3)], axis=-1).astype(np.uint8)
    Image.fromarray(out).save(output)
    return {"ok": True, "output": output, "points": points}


@dataclass
class ColorWheel:
    """One colour wheel: a hue angle, a saturation radius and a level offset.

    Attributes:
        hue: The tint direction in degrees, 0 = red, 120 = green, 240 = blue.
        saturation: How far the puck sits from the centre, 0 (neutral) to 1.
        lift: A level offset added to every channel, -1 to 1.

    Raises:
        ValueError: A value is out of range or not a finite number.
    """

    hue: float = 0.0
    saturation: float = 0.0
    lift: float = 0.0

    def __post_init__(self) -> None:
        self.hue = float(self.hue)
        self.saturation = float(self.saturation)
        self.lift = float(self.lift)
        for name, value in (("hue", self.hue), ("saturation", self.saturation), ("lift", self.lift)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if not 0.0 <= self.hue <= 360.0:
            raise ValueError(f"hue must be in [0, 360], got {self.hue!r}")
        if not 0.0 <= self.saturation <= 1.0:
            raise ValueError(f"saturation must be in [0, 1], got {self.saturation!r}")
        if not -1.0 <= self.lift <= 1.0:
            raise ValueError(f"lift must be in [-1, 1], got {self.lift!r}")


def _hue_rgb(hue: float) -> tuple[float, float, float]:
    """The fully saturated, fully bright RGB for a hue angle (HSV with s = v = 1)."""
    sector = (hue % 360.0) / 60.0
    x = 1.0 - abs(sector % 2.0 - 1.0)
    return [
        (1.0, x, 0.0),
        (x, 1.0, 0.0),
        (0.0, 1.0, x),
        (0.0, x, 1.0),
        (x, 0.0, 1.0),
        (1.0, 0.0, x),
    ][int(sector) % 6]


def wheel_to_rgb_offset(wheel: ColorWheel) -> tuple[float, float, float]:
    """The wheel's RGB offset: a zero-sum colour tint plus its lift on every channel.

    Hue picks the tint direction and saturation scales it; the tint always sums
    to zero, so it shifts colour without changing overall brightness. The
    wheel's ``lift`` is then added to all three channels equally.
    """
    red, green, blue = _hue_rgb(wheel.hue)
    mean = (red + green + blue) / 3.0
    scale = wheel.saturation
    return (
        (red - mean) * scale + wheel.lift,
        (green - mean) * scale + wheel.lift,
        (blue - mean) * scale + wheel.lift,
    )


def apply_wheels(
    image: Image.Image,
    lift_wheel: ColorWheel,
    gamma_wheel: ColorWheel,
    gain_wheel: ColorWheel,
) -> Image.Image:
    """Grade an image with three colour wheels (lift / gamma / gain).

    Each wheel becomes an RGB offset with :func:`wheel_to_rgb_offset` and acts on
    its own tonal band:

    * **lift** adds to the shadows: ``v + offset * (1 - v)``, so black moves the
      most and white does not move;
    * **gamma** is a per-channel power: ``v ** 2 ** -offset``, so a positive
      offset brightens the midtones;
    * **gain** multiplies: ``v * (1 + offset)``, so a positive offset brightens
      the highlights.

    Channels are clamped to 0..1 after every band, so the result never wraps.
    The alpha channel and the image size are preserved; an image without alpha
    comes back as RGB.
    """
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3]
    lift = np.asarray(wheel_to_rgb_offset(lift_wheel), dtype=np.float32)
    gamma = np.asarray(wheel_to_rgb_offset(gamma_wheel), dtype=np.float32)
    gain = np.asarray(wheel_to_rgb_offset(gain_wheel), dtype=np.float32)

    lifted = np.clip(rgb + lift * (1.0 - rgb), 0.0, 1.0)
    exponent = np.clip(2.0 ** (-gamma), 0.25, 4.0)
    curved = lifted**exponent
    gained = np.clip(curved * np.clip(1.0 + gain, 0.0, 4.0), 0.0, 1.0)

    graded = np.concatenate([gained, rgba[..., 3:]], axis=-1)
    result = Image.fromarray(np.round(graded * 255.0).astype(np.uint8))
    return result if image.mode in ("RGBA", "LA", "PA") else result.convert("RGB")
