"""Music ducking automation (OpenMontage audio mixer #89).

Pure-planner companion to the numpy mixer in ``vicp.core.media.audio``: given the voice segments of a timeline
it returns dB gain automation for the music bed and the matching ffmpeg ``sidechaincompress`` filter for
pipelines that mix outside Python. Nothing here reads or writes audio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_DECIMALS = 3
_RATIO_SPAN_DB = 24.0
_MAX_RATIO = 20.0


@dataclass
class DuckConfig:
    """Shape of a music duck, shared by the automation planner and the ffmpeg filter.

    ``depth_db`` is the music gain while the voice is present (0 = no duck), ``attack_s`` the ramp that
    reaches ``depth_db`` exactly at the voice start, ``hold_s`` how long the duck stays down after the
    voice ends, ``release_s`` the ramp back to full level after the hold, and ``threshold_db`` the
    sidechain detector threshold used only by :func:`ffmpeg_sidechain_filter`.
    """

    depth_db: float = -12.0
    attack_s: float = 0.05
    release_s: float = 0.35
    hold_s: float = 0.0
    threshold_db: float = -30.0

    def __post_init__(self) -> None:
        if self.depth_db > 0.0:
            raise ValueError("depth_db must be zero or negative")
        if self.attack_s <= 0.0:
            raise ValueError("attack_s must be positive")
        if self.release_s <= 0.0:
            raise ValueError("release_s must be positive")
        if not math.isfinite(self.hold_s) or self.hold_s < 0.0:
            raise ValueError("hold_s must be finite and non-negative")
        if self.threshold_db >= 0.0:
            raise ValueError("threshold_db must be negative")


def _push(points: list[tuple[float, float]], t: float, value: float) -> None:
    """Append a breakpoint, replacing the previous one when both round to the same millisecond."""
    point = (round(t, _DECIMALS), round(value, _DECIMALS))
    if points and points[-1][0] == point[0]:
        points[-1] = point
    else:
        points.append(point)


def _clamp_and_sort(segments: list[tuple[float, float]], total_s: float) -> list[tuple[float, float]]:
    """Clip segments to the timeline and drop the empty ones, in timeline order."""
    spans: list[tuple[float, float]] = []
    for raw_start, raw_end in segments:
        start = min(max(float(raw_start), 0.0), total_s)
        end = min(max(float(raw_end), 0.0), total_s)
        if end > start:
            spans.append((start, end))
    spans.sort()
    return spans


def _merge_runs(spans: list[tuple[float, float]], gap_s: float) -> list[tuple[float, float]]:
    """Join overlapping spans and pauses shorter than ``gap_s`` so the bed does not pump."""
    runs: list[tuple[float, float]] = []
    for start, end in spans:
        if runs and start - runs[-1][1] < gap_s:
            runs[-1] = (runs[-1][0], max(runs[-1][1], end))
        else:
            runs.append((start, end))
    return runs


def _extend_runs(runs: list[tuple[float, float]], hold_s: float, total_s: float) -> list[tuple[float, float]]:
    """Keep each run down for ``hold_s`` longer, joining runs whose pause is no longer than the hold."""
    if hold_s <= 0.0:
        return runs
    held: list[tuple[float, float]] = []
    for start, end in runs:
        if held and start - held[-1][1] <= hold_s:
            held[-1] = (held[-1][0], max(held[-1][1], end))
        else:
            held.append((start, end))
    return [(start, min(total_s, end + hold_s)) for start, end in held]


def duck_envelope(segments: list[tuple[float, float]], config: DuckConfig, total_s: float) -> list[tuple[float, float]]:
    """Return ``(t, duck_db)`` breakpoints for the music bed over ``[0, total_s]``.

    ``duck_db`` is the amount added to the music gain: 0 at full level and ``config.depth_db`` while the
    voice speaks. Attack ramps finish at the voice start, so the bed is already down when speech begins;
    the duck stays down for ``config.hold_s`` after the voice ends and only then releases. Pauses no
    longer than ``hold_s`` are bridged, and overlapping segments or pauses shorter than
    ``attack_s + release_s`` are joined, so the bed holds instead of pumping. The envelope always spans
    the whole timeline and is empty when ``total_s <= 0``.
    """
    if total_s <= 0.0:
        return []
    ramp_s = config.attack_s + config.release_s
    runs = _merge_runs(_clamp_and_sort(segments, total_s), ramp_s)
    runs = _merge_runs(_extend_runs(runs, config.hold_s, total_s), ramp_s)
    points: list[tuple[float, float]] = []
    _push(points, 0.0, 0.0)
    for start, end in runs:
        _push(points, max(0.0, start - config.attack_s), 0.0)
        _push(points, start, config.depth_db)
        _push(points, end, config.depth_db)
        release_end = min(total_s, end + config.release_s)
        if release_end > end:
            _push(points, release_end, 0.0)
    if points[-1][0] < total_s:
        _push(points, total_s, points[-1][1])
    return points


def plan_ducking(
    voice_segments: list[tuple[float, float]],
    music_gain_db: float,
    config: DuckConfig,
    total_s: float,
) -> list[dict[str, float]]:
    """Return gain automation for the music bed: ``[{"t": s, "gain_db": db}, ...]``.

    Each point is the bed's base gain (``music_gain_db``) plus the duck envelope, from 0 to ``total_s``.
    An empty timeline yields an empty plan.
    """
    return [
        {"t": t, "gain_db": round(music_gain_db + duck_db, _DECIMALS)}
        for t, duck_db in duck_envelope(voice_segments, config, total_s)
    ]


def ffmpeg_sidechain_filter(config: DuckConfig) -> str:
    """Return a ``sidechaincompress`` filter that ducks a music input under a voice input.

    Use it between the two inputs and a ducked output label: ``[music][voice]sidechaincompress=...[ducked]``.
    ``threshold_db`` becomes the linear amplitude ffmpeg expects, ``depth_db`` sets the ratio so a sidechain
    24 dB above the threshold loses that much gain (deeper requests clamp at ffmpeg's maximum ratio), and
    attack/release convert to milliseconds. ``sidechaincompress`` has no hold control, so ``hold_s`` is
    honoured by :func:`duck_envelope`/:func:`plan_ducking` (the envelope points fed to a volume filter)
    and is documented here as having no effect on this filter string.
    """
    threshold = 10.0 ** (config.threshold_db / 20.0)
    reduction_db = min(abs(config.depth_db), _RATIO_SPAN_DB * 0.95)
    ratio = min(1.0 / (1.0 - reduction_db / _RATIO_SPAN_DB), _MAX_RATIO)
    return (
        "sidechaincompress="
        f"threshold={_format_number(threshold)}:"
        f"ratio={_format_number(ratio)}:"
        f"attack={_format_number(config.attack_s * 1000.0)}:"
        f"release={_format_number(config.release_s * 1000.0)}"
    )


def _format_number(value: float) -> str:
    """Render an ffmpeg option value without trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".")
