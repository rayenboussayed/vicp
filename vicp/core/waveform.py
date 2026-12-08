"""Audio waveform peaks for the editor timeline display.

:func:`from_samples` reduces raw PCM to one min/max pair per horizontal bucket,
:func:`decode_peaks` gets those samples from any media file through ffmpeg, and
:func:`to_svg` draws the result as a symmetric bar overview. Everything is pure
data plus arithmetic; ffmpeg only runs when :func:`decode_peaks` is called.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

# Mono 8 kHz s16le is plenty of resolution for a timeline overview and keeps the
# decoded stream small even for long videos.
_DECODE_RATE = 8000
_S16_FULL_SCALE = 32768.0
_FFMPEG_TIMEOUT_S = 600


@dataclass
class Peaks:
    """Per-bucket waveform envelope.

    ``min_values[i]`` and ``max_values[i]`` are the lowest and highest sample of
    bucket ``i``, normalised to [-1, 1]; both lists have length ``buckets``.
    ``duration_s`` is the decoded audio length, or 0 when no sample rate was
    involved (:func:`from_samples`).
    """

    min_values: list[float]
    max_values: list[float]
    buckets: int
    duration_s: float


def _normalise(samples: np.ndarray) -> np.ndarray:
    """Map samples to float64 in [-1, 1]: integers are 16-bit PCM, floats are taken as-is."""
    values = samples.astype(np.float64)
    if np.issubdtype(samples.dtype, np.integer):
        values /= _S16_FULL_SCALE
    return np.clip(values, -1.0, 1.0)


def _bucket(values: np.ndarray, buckets: int) -> Peaks:
    """Reduce normalised ``values`` to at most ``buckets`` min/max pairs."""
    if buckets < 1:
        raise ValueError(f"buckets must be >= 1, got {buckets}")
    if values.size == 0:
        return Peaks([], [], 0, 0.0)
    count = min(buckets, values.size)
    starts = np.linspace(0, values.size, count + 1).astype(np.intp)[:-1]
    return Peaks(
        min_values=np.minimum.reduceat(values, starts).tolist(),
        max_values=np.maximum.reduceat(values, starts).tolist(),
        buckets=count,
        duration_s=0.0,
    )


def from_samples(samples: list[int] | list[float], buckets: int = 100) -> Peaks:
    """Reduce ``samples`` to at most ``buckets`` min/max pairs in [-1, 1].

    Integers are treated as 16-bit PCM (what ffmpeg's s16le output gives) and
    divided by 32768; floats are used as they are. Both are clamped to [-1, 1].
    Empty input gives empty peaks, and asking for more buckets than there are
    samples gives one bucket per sample. ``buckets`` must be positive.
    """
    return _bucket(_normalise(np.asarray(samples)), buckets)


def decode_peaks(path: str, buckets: int = 100, ffmpeg: str = "ffmpeg") -> Peaks:
    """Decode ``path`` with ffmpeg and return its waveform peaks.

    Audio is decoded to mono 8 kHz s16le on stdout, so any format ffmpeg can
    read works. ``ffmpeg`` is the executable name or path to use. Raises
    :class:`RuntimeError` when ffmpeg is not installed, cannot run, or fails to
    decode the file.
    """
    exe = shutil.which(ffmpeg)
    if exe is None:
        raise RuntimeError(f"ffmpeg executable not found: {ffmpeg!r}")
    cmd = [exe, "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(_DECODE_RATE), "-f", "s16le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=False, timeout=_FFMPEG_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"ffmpeg failed to decode {path!r}: {exc}") from exc
    if out.returncode != 0:
        detail = (out.stderr or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {path!r}: {detail or f'exit code {out.returncode}'}")
    samples = np.frombuffer(out.stdout, dtype=np.int16)
    peaks = _bucket(_normalise(samples), buckets)
    return Peaks(peaks.min_values, peaks.max_values, peaks.buckets, round(samples.size / _DECODE_RATE, 6))


def to_svg(peaks: Peaks, width: int = 1000, height: int = 80, color: str = "#888") -> str:
    """Draw ``peaks`` as symmetric min/max bars in a standalone SVG string.

    One ``<rect>`` per bucket, centred on the vertical middle, so a silent
    bucket is a zero-height bar and a full-scale one spans the whole height.
    Numbers are formatted to three decimals, so equal peaks always give the
    same string. ``color`` is inserted as given.
    """
    mid = height / 2.0
    count = len(peaks.max_values)
    slot = width / count if count else 0.0
    bar = slot * 0.8
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    ]
    for i, (lo, hi) in enumerate(zip(peaks.min_values, peaks.max_values, strict=True)):
        lines.append(
            f'<rect x="{i * slot + (slot - bar) / 2:.3f}" y="{mid - hi * mid:.3f}" '
            f'width="{bar:.3f}" height="{(hi - lo) * mid:.3f}" fill="{color}"/>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def to_dict(peaks: Peaks) -> dict[str, object]:
    """Return ``peaks`` as plain JSON-serialisable data (the lists are copied)."""
    return {
        "min_values": list(peaks.min_values),
        "max_values": list(peaks.max_values),
        "buckets": peaks.buckets,
        "duration_s": peaks.duration_s,
    }
