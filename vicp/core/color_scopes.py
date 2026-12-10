"""Color scopes: histogram, waveform, vectorscope, curves (OpenFilm #43)."""

from __future__ import annotations

import bisect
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
            # bisect_left lands on the first segment containing x (earlier
            # duplicate-x segments claim their endpoint first, matching a
            # linear scan); its span is always > 0 in this branch.
            j = bisect.bisect_left(xs, x) - 1
            span = xs[j + 1] - xs[j]
            y = ys[j] + (ys[j + 1] - ys[j]) * ((x - xs[j]) / span)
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
