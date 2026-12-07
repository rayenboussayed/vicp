"""Beat and tempo detection for cut timing (OpenMontage/OpenFilm audio tooling).

Pure-numpy onset detection from a decoded WAV: energy flux over short frames,
peak picking, and a median inter-onset estimate. No external audio library.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class BeatGrid:
    bpm: float
    beats_s: list[float]
    confidence: float


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
    if width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def detect_beats(path: str | Path, *, hop_s: float = 0.01) -> BeatGrid:
    """Estimate tempo and beat positions from a WAV file."""
    p = Path(path)
    if not p.exists():
        return BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)
    try:
        audio, rate = _read_wav(p)
    except (wave.Error, OSError, EOFError):
        return BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)
    if audio.size == 0 or rate <= 0:
        return BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)
    hop = max(1, int(rate * hop_s))
    n = audio.size // hop
    if n < 4:
        return BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)
    energy = np.array([np.sum(audio[i * hop : (i + 1) * hop] ** 2) for i in range(n)], dtype=np.float32)
    flux = np.diff(energy)
    flux[flux < 0] = 0.0
    if flux.max() <= 0:
        return BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)
    thresh = flux.mean() + flux.std()
    peaks = [
        i for i in range(1, len(flux) - 1) if flux[i] > thresh and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]
    ]
    if len(peaks) < 2:
        return BeatGrid(bpm=0.0, beats_s=[p * hop_s for p in peaks], confidence=0.0)
    intervals = np.diff(peaks) * hop_s
    median_interval = float(np.median(intervals))
    bpm = 60.0 / median_interval if median_interval > 0 else 0.0
    # confidence: fraction of intervals close to the median
    close = np.abs(intervals - median_interval) < median_interval * 0.25
    confidence = float(close.mean()) if intervals.size else 0.0
    return BeatGrid(bpm=round(bpm, 2), beats_s=[round(p * hop_s, 3) for p in peaks], confidence=round(confidence, 3))


def nearest_beat(beats: list[float], t: float) -> float:
    if not beats:
        return t
    return min(beats, key=lambda b: abs(b - t))
