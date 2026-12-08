"""Waveform data overlays on the editor timeline.

:func:`from_audio_samples` wraps :func:`vicp.core.waveform.from_samples` into a
:class:`TrackWaveform` that remembers which track and asset it belongs to and where
it starts on the timeline, :func:`build_timeline_waveforms` does that for every
audio track of a :class:`~vicp.core.schemas.Timeline`, :func:`merge` folds all of
them into one max-abs envelope for the master strip, and :func:`to_svg_strip`
draws one coloured row per track with the :mod:`vicp.core.svg_scene` factories.
Pure data plus arithmetic: nothing here decodes audio or touches a file.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import Timeline
from .svg_scene import SvgNode, rect, render, svg
from .waveform import Peaks, from_samples
from .waveform import to_dict as peaks_to_dict

# One colour per row, cycled when there are more tracks than colours.
_COLORS = ("#4c8bf5", "#f5a623", "#50c878", "#e05c5c", "#9b59b6", "#00bcd4")


@dataclass
class TrackWaveform:
    """Waveform overlay of one audio track on the editor timeline.

    Attributes:
        track_id: Handle of the track within its timeline (``audio-<index>``).
        asset: Asset name the samples belong to.
        start_f: Timeline frame where the track starts.
        peaks: Per-bucket min/max envelope of the asset's samples.
    """

    track_id: str
    asset: str
    start_f: int
    peaks: Peaks


def from_audio_samples(
    samples: list[float] | list[int],
    track_id: str,
    asset: str,
    start_f: int,
    buckets: int = 100,
) -> TrackWaveform:
    """Reduce ``samples`` to at most ``buckets`` peaks and bind them to a track.

    Integers are treated as 16-bit PCM and floats as already in [-1, 1], exactly
    like :func:`vicp.core.waveform.from_samples`; ``track_id``, ``asset`` and
    ``start_f`` are copied onto the result unchanged.

    Raises:
        ValueError: if ``buckets`` is below 1.
    """
    return TrackWaveform(track_id, asset, start_f, from_samples(samples, buckets))


def build_timeline_waveforms(
    tl: Timeline,
    samples_by_asset: dict[str, list[float]],
    buckets: int = 100,
) -> list[TrackWaveform]:
    """One waveform per audio track whose asset has samples.

    An :class:`~vicp.core.schemas.AudioTrack` has no id of its own, so tracks are
    identified by position as ``audio-<index>`` (indices do not shift when an
    unknown asset is skipped), and each keeps its ``start_f``. Assets missing from
    ``samples_by_asset`` are skipped silently, so a track that was never decoded
    does not fail the whole strip.
    """
    waveforms: list[TrackWaveform] = []
    for index, track in enumerate(tl.audio):
        samples = samples_by_asset.get(track.asset)
        if samples is None:
            continue
        waveforms.append(from_audio_samples(samples, f"audio-{index}", track.asset, track.start_f, buckets))
    return waveforms


def merge(waveforms: list[TrackWaveform]) -> list[float]:
    """Combined max-abs envelope of ``waveforms`` for the master strip.

    The result is as long as the longest peaks list; bucket ``i`` is the largest
    absolute sample any waveform has at ``i`` (0 past the end of a shorter one),
    so overlapping tracks never cancel each other out. An empty input gives ``[]``.
    """
    merged = [0.0] * max((len(w.peaks.max_values) for w in waveforms), default=0)
    for w in waveforms:
        for i, (lo, hi) in enumerate(zip(w.peaks.min_values, w.peaks.max_values, strict=True)):
            merged[i] = max(merged[i], abs(lo), abs(hi))
    return merged


def to_dict(w: TrackWaveform) -> dict[str, object]:
    """Return ``w`` as plain JSON-serialisable data (the peaks lists are copied)."""
    return {"track_id": w.track_id, "asset": w.asset, "start_f": w.start_f, "peaks": peaks_to_dict(w.peaks)}


def to_svg_strip(waveforms: list[TrackWaveform], width: int = 1000, height: int = 80) -> str:
    """Draw ``waveforms`` as one coloured row each in a standalone SVG string.

    Rows are stacked top to bottom with ``height`` split evenly; within a row,
    one ``<rect>`` per bucket is centred on the row's midline, spans the bucket's
    min/max range and takes the row's colour from the repeating palette. Every
    row uses the whole ``width``, and coordinates are rounded to three decimals,
    so equal input always gives the same markup.
    """
    row_h = height / len(waveforms) if waveforms else float(height)
    children: list[SvgNode] = []
    for row, w in enumerate(waveforms):
        mid = row * row_h + row_h / 2.0
        half = row_h / 2.0
        count = len(w.peaks.max_values)
        slot = width / count if count else 0.0
        bar = slot * 0.8
        color = _COLORS[row % len(_COLORS)]
        for i, (low, high) in enumerate(zip(w.peaks.min_values, w.peaks.max_values, strict=True)):
            hi = min(max(high, -1.0), 1.0)
            lo = min(max(low, -1.0), 1.0)
            top = mid - hi * half
            children.append(
                rect(
                    round(i * slot + (slot - bar) / 2, 3),
                    round(top, 3),
                    round(bar, 3),
                    round((mid - lo * half) - top, 3),
                    fill=color,
                )
            )
    return render(svg(width, height, children))
