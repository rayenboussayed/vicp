"""Audio spectrum bars for visualisers (fframes audit P2 #19).

:func:`spectrum_bands` takes the Hann-windowed FFT magnitude of a PCM slice and
groups it into logarithmically spaced bands, :func:`frames` does that once per
video frame of a clip, and :func:`to_svg` draws one frame with the
:mod:`vicp.core.svg_scene` factories. Pure numpy arithmetic: no decoding and no
smoothing state carried between frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vicp.core.svg_scene import SvgNode, rect, render, svg


@dataclass
class SpectrumFrame:
    """One video frame of spectrum bars.

    Attributes:
        bars: Band magnitudes normalised to [0, 1], low to high frequency.
        freqs: Centre frequency in Hz of each band, same order as ``bars``.
        rms: Root-mean-square level of the raw samples this frame covers.
        timestamp_s: Start of the frame in seconds from the clip start.
    """

    bars: list[float]
    freqs: list[float]
    rms: float
    timestamp_s: float


def spectrum_bands(
    samples: list[float],
    rate: int,
    bands: int = 32,
    fmin: float = 40.0,
    fmax: float = 16000.0,
) -> tuple[list[float], list[float]]:
    """FFT magnitude of ``samples`` grouped into logarithmic bands.

    A Hann window is applied before the real FFT; each band takes the strongest
    bin between its edges (``fmin`` to ``fmax``, geometric spacing) and the values
    are divided by the strongest band, so the loudest band is 1.0 and silence is
    all zeros. Bands above Nyquist hold no bins and read 0, and very short input
    simply has coarse frequency resolution.

    Returns:
        ``(bars, freqs)``: ``bands`` values in [0, 1] and the geometric centre
        (Hz) of each band. Empty ``samples`` gives ``([], [])``.

    Raises:
        ValueError: if ``rate`` is not positive, ``bands`` is below 1, or
            ``fmin``/``fmax`` are not a positive, increasing range.
    """
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if bands < 1:
        raise ValueError(f"bands must be >= 1, got {bands}")
    if fmin <= 0.0 or fmax <= fmin:
        raise ValueError(f"need 0 < fmin < fmax, got fmin={fmin}, fmax={fmax}")
    values = np.asarray(samples, dtype=np.float64)
    if values.size == 0:
        return [], []
    # A Hann window of one or two samples is all zeros; keep those degenerate
    # slices rectangular so a two-sample frame still shows its energy.
    window = np.hanning(values.size) if values.size > 2 else np.ones(values.size)
    magnitudes = np.abs(np.fft.rfft(values * window))
    freqs = np.fft.rfftfreq(values.size, 1.0 / rate)
    edges = np.geomspace(fmin, fmax, bands + 1)
    centres = [round(float(c), 3) for c in np.sqrt(edges[:-1] * edges[1:])]
    bars: list[float] = []
    for i in range(bands):
        lo, hi = edges[i], edges[i + 1]
        # The last band includes its upper edge so a bin exactly at fmax is not dropped.
        mask = (freqs >= lo) & (freqs <= hi if i + 1 == bands else freqs < hi)
        segment = magnitudes[mask]
        bars.append(float(segment.max()) if segment.size else 0.0)
    peak = max(bars)
    if peak > 0.0:
        bars = [value / peak for value in bars]
    return bars, centres


def frames(samples: list[float], rate: int, fps: int = 30, bands: int = 32) -> list[SpectrumFrame]:
    """Slice ``samples`` into one :class:`SpectrumFrame` per video frame.

    Each frame covers ``rate / fps`` samples (at least one) and is normalised on
    its own, so quiet and loud stretches both fill the height; the last frame may
    be shorter than the rest. ``timestamp_s`` is the slice start, and ``rms`` is
    measured on the raw slice. Empty ``samples`` gives ``[]``.

    Raises:
        ValueError: if ``rate`` or ``fps`` is not positive, or for the
            :func:`spectrum_bands` argument errors.
    """
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    per_frame = max(1, round(rate / fps))
    result: list[SpectrumFrame] = []
    for start in range(0, len(samples), per_frame):
        chunk = np.asarray(samples[start : start + per_frame], dtype=np.float64)
        bars, freqs = spectrum_bands(samples[start : start + per_frame], rate, bands)
        result.append(SpectrumFrame(bars, freqs, float(np.sqrt(np.mean(chunk**2))), round(start / rate, 6)))
    return result


def to_svg(frame: SpectrumFrame, width: int = 1080, height: int = 320, color: str = "#4c8bf5") -> str:
    """Draw ``frame`` as mirrored bars in a standalone SVG string.

    One ``<rect>`` per band, centred on the vertical middle (the spectrum is
    mirrored around the midline) with the same 80 % slot width as
    :func:`vicp.core.waveform.to_svg`. Bar values are clamped to [0, 1] and
    coordinates rounded to three decimals, so equal frames give equal markup.
    """
    count = len(frame.bars)
    slot = width / count if count else 0.0
    bar = slot * 0.8
    mid = height / 2.0
    children: list[SvgNode] = []
    for i, value in enumerate(frame.bars):
        half = min(max(value, 0.0), 1.0) * mid
        children.append(
            rect(
                round(i * slot + (slot - bar) / 2, 3),
                round(mid - half, 3),
                round(bar, 3),
                round(half * 2, 3),
                fill=color,
            )
        )
    return render(svg(width, height, children))


def to_dict(frame: SpectrumFrame) -> dict[str, object]:
    """Return ``frame`` as plain JSON-serialisable data (the lists are copied)."""
    return {
        "bars": list(frame.bars),
        "freqs": list(frame.freqs),
        "rms": frame.rms,
        "timestamp_s": frame.timestamp_s,
    }
