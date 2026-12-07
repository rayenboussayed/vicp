"""Color matching between clips (OpenFilm color #42): per-channel gains and luma offset."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

_LUMA_WEIGHTS: Final[dict[str, float]] = {"r": 0.2126, "g": 0.7152, "b": 0.0722}
_CHANNELS: Final[tuple[str, ...]] = ("r", "g", "b")
# A gain outside this range would mostly clip the channel, so the residual is left to the luma offset.
_MIN_GAIN: Final[float] = 0.25
_MAX_GAIN: Final[float] = 4.0


@dataclass
class ColorStats:
    """Mean RGB and luma values of a clip, plus the luma spread."""

    mean_r: float
    mean_g: float
    mean_b: float
    mean_luma: float
    std_luma: float


def _luma(r: float, g: float, b: float) -> float:
    """Rec.709 luma for one pixel (0..255 in, 0..255 out)."""
    return _LUMA_WEIGHTS["r"] * r + _LUMA_WEIGHTS["g"] * g + _LUMA_WEIGHTS["b"] * b


def stats_from_pixels(pixels: list[tuple[int, int, int]]) -> ColorStats:
    """Compute mean channel/luma values and the luma standard deviation."""
    if not pixels:
        raise ValueError("pixels must not be empty")
    count = len(pixels)
    mean_r = sum(p[0] for p in pixels) / count
    mean_g = sum(p[1] for p in pixels) / count
    mean_b = sum(p[2] for p in pixels) / count
    lumas = [_luma(r, g, b) for r, g, b in pixels]
    mean_luma = sum(lumas) / count
    variance = sum((value - mean_luma) ** 2 for value in lumas) / count
    return ColorStats(mean_r=mean_r, mean_g=mean_g, mean_b=mean_b, mean_luma=mean_luma, std_luma=math.sqrt(variance))


def match_gains(src: ColorStats, ref: ColorStats) -> dict[str, float]:
    """Per-channel gain multipliers (r, g, b) and a residual luma offset moving src toward ref.

    A channel gain is ref.mean / src.mean clamped to [0.25, 4.0]; a black channel keeps a
    neutral gain. The luma offset is the 0..255 shift left after the gains, so equal stats
    yield all-neutral values.
    """
    src_means = {"r": src.mean_r, "g": src.mean_g, "b": src.mean_b}
    ref_means = {"r": ref.mean_r, "g": ref.mean_g, "b": ref.mean_b}
    gains: dict[str, float] = {}
    for channel in _CHANNELS:
        src_mean = src_means[channel]
        gain = ref_means[channel] / src_mean if src_mean > 0 else 1.0
        gains[channel] = round(min(max(gain, _MIN_GAIN), _MAX_GAIN), 4)
    matched_luma = sum(_LUMA_WEIGHTS[channel] * src_means[channel] * gains[channel] for channel in _CHANNELS)
    gains["luma_offset"] = round(ref.mean_luma - matched_luma, 4)
    return gains


def ffmpeg_colorbalance(gains: dict[str, float]) -> str:
    """Build a `colorbalance` filter whose shadow shifts express the gains (rs/gs/bs)."""
    shifts = {channel: _gain_shift(gains.get(channel, 1.0)) for channel in _CHANNELS}
    return f"colorbalance=rs={shifts['r']:.3f}:gs={shifts['g']:.3f}:bs={shifts['b']:.3f}"


def summarize(gains: dict[str, float]) -> str:
    """One-line human-readable summary of a gain set."""
    r = gains.get("r", 1.0)
    g = gains.get("g", 1.0)
    b = gains.get("b", 1.0)
    offset = gains.get("luma_offset", 0.0)
    if all(abs(gain - 1.0) < 1e-3 for gain in (r, g, b)) and abs(offset) < 0.5:
        return "color match: neutral (source already matches reference)"
    return f"color match: r x{r:.3f}, g x{g:.3f}, b x{b:.3f}, luma {offset:+.1f}"


def _gain_shift(gain: float) -> float:
    """Map a gain to a colorbalance shift: +10% gain becomes +0.10, clamped to [-1, 1]."""
    return min(max(gain - 1.0, -1.0), 1.0)
