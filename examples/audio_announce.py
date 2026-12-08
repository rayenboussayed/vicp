"""Synthesise a speech-like announce and draw its waveform and spectrum bars.

Builds a short podcast-style announce from vowel formants - a pitch-carrying
carrier shaped by two resonant frequencies, wrapped in syllable envelopes with
pauses between them - and saves it as ``announce.wav`` with
:func:`vicp.core.media.ffmpeg.write_wav`. The same samples are drawn twice: the
whole waveform with :func:`vicp.core.waveform.from_samples` and
:func:`vicp.core.waveform.to_svg`, and the loudest slice's logarithmic bands
with :func:`vicp.core.spectrum.frames` and :func:`vicp.core.spectrum.to_svg`.

Run from the repository root::

    python examples/audio_announce.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vicp.core.media.ffmpeg import write_wav
from vicp.core.spectrum import frames as spectrum_frames
from vicp.core.spectrum import to_svg as spectrum_svg
from vicp.core.waveform import from_samples
from vicp.core.waveform import to_svg as waveform_svg

OUT_DIR = Path(__file__).resolve().parent / "out"
RATE = 22050
PITCH = 120.0
# Two formants per vowel (F1, F2 in Hz) give each syllable its own colour.
FORMANTS = {"a": (800.0, 1200.0), "o": (450.0, 800.0), "e": (500.0, 1800.0), "i": (300.0, 2300.0)}
# One syllable per entry: vowel and stress, with a short breath after each.
SYLLABLES = [("a", 0.9), ("o", 0.6), ("e", 0.8), ("i", 0.5), ("a", 0.85), ("o", 0.55)]


def _syllable(vowel: str, gain: float, duration: float = 0.2) -> NDArray[np.float64]:
    """One voiced syllable: a vibrato carrier resonating at two formants, enveloped."""
    count = int(duration * RATE)
    t: NDArray[np.float64] = np.arange(count, dtype=np.float64) / RATE
    f1, f2 = FORMANTS[vowel]
    pitch = PITCH + 3.0 * np.sin(2.0 * np.pi * 5.0 * t)  # vibrato
    carrier: NDArray[np.float64] = np.sin(2.0 * np.pi * np.cumsum(pitch) / RATE)
    voice: NDArray[np.float64] = carrier * (0.6 + 0.4 * np.sin(2.0 * np.pi * f1 * t)) + 0.25 * carrier * np.sin(
        2.0 * np.pi * f2 * t
    )
    envelope: NDArray[np.float64] = np.minimum(1.0, t / 0.02) * np.exp(-4.0 * t)
    return gain * voice * envelope


def _announce() -> NDArray[np.float64]:
    """The syllables in order with breaths between them, normalised to peak 1."""
    silence = np.zeros(int(0.05 * RATE), dtype=np.float64)
    pieces: list[NDArray[np.float64]] = []
    for vowel, gain in SYLLABLES:
        pieces.extend((_syllable(vowel, gain), silence))
    mixed: NDArray[np.float64] = np.concatenate(pieces)
    return mixed / max(1.0, float(np.max(np.abs(mixed))))


def main(out_dir: Path | None = None) -> None:
    """Write ``announce.wav``, ``announce_waveform.svg`` and ``announce_spectrum.svg``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    mono = _announce()
    seconds = mono.size / RATE

    wav_path = target / "announce.wav"
    stereo: NDArray[np.float32] = np.repeat(mono[:, None], 2, axis=1).astype(np.float32)
    write_wav("ffmpeg", wav_path, stereo, RATE)
    print(f"wrote {wav_path} ({seconds:.2f}s, {len(SYLLABLES)} syllables at {RATE} Hz)")

    peaks = from_samples(mono.tolist(), buckets=160)
    waveform_path = target / "announce_waveform.svg"
    waveform_path.write_text(waveform_svg(peaks, width=1080, height=180, color="#ff5a36"), encoding="utf-8")
    print(f"wrote {waveform_path} ({peaks.buckets} waveform buckets)")

    per_frame = spectrum_frames(mono.tolist(), RATE, fps=8, bands=48)
    loudest = max(per_frame, key=lambda frame: frame.rms)
    spectrum_path = target / "announce_spectrum.svg"
    spectrum_path.write_text(spectrum_svg(loudest, width=1080, height=360, color="#4c8bf5"), encoding="utf-8")
    print(f"wrote {spectrum_path} ({len(per_frame)} frames, loudest at {loudest.timestamp_s:.2f}s)")


if __name__ == "__main__":
    main()
