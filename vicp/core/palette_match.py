"""Palette matching against an image (OpenFilm color #42).

Pure Python helpers: extract dominant colors from an image via PIL quantization,
match them to a named palette by Euclidean RGB distance, and measure the
distance between two color sets using min-cost matching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass
class PaletteMatch:
    """Result of matching an image to a palette."""

    palette_name: str
    distance: float
    dominant_colors: list[tuple[int, int, int]]
    confidence: float


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError(f"invalid hex color: {value!r}")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def _normalize_color(item: Any) -> tuple[int, int, int]:
    """Coerce a single color value into an ``(r, g, b)`` tuple."""
    if isinstance(item, str):
        return _hex_to_rgb(item)
    if isinstance(item, dict):
        for key in ("rgb", "color", "value", "hex"):
            if key in item:
                return _normalize_color(item[key])
        raise ValueError(f"cannot normalize color: {item!r}")
    if isinstance(item, (tuple, list)):
        if len(item) == 3 and all(isinstance(x, (int, float, str)) and not isinstance(x, bool) for x in item):
            # strings would have been handled above; here they are numbers
            try:
                return (int(item[0]), int(item[1]), int(item[2]))
            except (TypeError, ValueError):
                pass
        if len(item) == 1:
            return _normalize_color(item[0])
        raise ValueError(f"cannot normalize color: {item!r}")
    if hasattr(item, "background") and hasattr(item, "accent"):
        # Palette-like object: collect its hex color fields.
        collected: list[tuple[int, int, int]] = []
        for attr in ("background", "foreground", "accent", "muted", "highlight"):
            if hasattr(item, attr):
                collected.append(_normalize_color(getattr(item, attr)))
        if collected:
            return collected[0]
    raise ValueError(f"cannot normalize color: {item!r}")


def _as_colors(value: Any) -> list[tuple[int, int, int]]:
    """Coerce a palette value (list/tuple/dict/object) into a list of RGB tuples."""
    if hasattr(value, "background") and hasattr(value, "accent"):
        colors: list[tuple[int, int, int]] = []
        for attr in ("background", "foreground", "accent", "muted", "highlight"):
            if hasattr(value, attr):
                colors.append(_normalize_color(getattr(value, attr)))
        if colors:
            return colors
    if hasattr(value, "colors"):
        value = value.colors
    if isinstance(value, dict):
        if "colors" in value:
            return _as_colors(value["colors"])
        out: list[tuple[int, int, int]] = []
        for v in value.values():
            try:
                out.append(_normalize_color(v))
            except ValueError:
                out.extend(_as_colors(v))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            try:
                out.append(_normalize_color(item))
            except ValueError:
                out.extend(_as_colors(item))
        return out
    try:
        return [_normalize_color(value)]
    except ValueError:
        return []


def _rgb_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def distance(a: list[tuple[int, int, int]], b: list[tuple[int, int, int]]) -> float:
    """Euclidean distance between two color sets using min-cost matching.

    Each color in ``a`` is matched to its nearest neighbor in ``b``; the
    per-color distances are averaged. Identical sets yield ``0.0``.
    """
    if not a or not b:
        return 0.0
    total = 0.0
    for ca in a:
        total += min(_rgb_distance(ca, cb) for cb in b)
    return total / len(a)


def dominant_colors(path: str, k: int = 5) -> list[tuple[int, int, int]]:
    """Extract ``k`` dominant colors from the image at ``path`` via PIL quantization."""
    if k < 1:
        raise ValueError("k must be >= 1")
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    quantized = rgb.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    flat = quantized.getpalette() or []
    counts: list[int] = [0] * k
    for px in quantized.getdata():
        if isinstance(px, int) and 0 <= px < k:
            counts[px] += 1
    # order palette indices by frequency (descending)
    order = sorted(range(k), key=lambda i: counts[i], reverse=True)
    available: list[tuple[int, int, int]] = []
    for i in order:
        if counts[i] <= 0:
            continue
        idx = i * 3
        if idx + 2 < len(flat):
            available.append((int(flat[idx]), int(flat[idx + 1]), int(flat[idx + 2])))
    if not available:
        # Fallback for degenerate images: use the mean color.
        pixels = list(rgb.getdata())
        if pixels:
            n = len(pixels)
            available.append(
                (
                    sum(p[0] for p in pixels) // n,
                    sum(p[1] for p in pixels) // n,
                    sum(p[2] for p in pixels) // n,
                )
            )
        else:
            available.append((0, 0, 0))
    # Pad to exactly k colors by cycling the available (dominant) colors.
    result: list[tuple[int, int, int]] = list(available)
    while len(result) < k:
        result.append(available[len(result) % len(available)])
    return result[:k]


def match_palette(path: str, palettes: dict[str, Any]) -> PaletteMatch:
    """Return the palette whose colors are closest to the image's dominant colors.

    ``palettes`` maps a palette name to a list of RGB tuples (or any value
    accepted by :func:`_as_colors`). Distance is measured with :func:`distance`;
    confidence is ``1 / (1 + distance)``.
    """
    if not palettes:
        raise ValueError("palettes must not be empty")
    doms = dominant_colors(path)
    best_name: str | None = None
    best_distance = math.inf
    for name, value in palettes.items():
        colors = _as_colors(value)
        d = distance(doms, colors)
        if d < best_distance:
            best_distance = d
            best_name = name
    assert best_name is not None
    confidence = 1.0 / (1.0 + float(best_distance))
    return PaletteMatch(
        palette_name=best_name,
        distance=float(best_distance),
        dominant_colors=doms,
        confidence=confidence,
    )
