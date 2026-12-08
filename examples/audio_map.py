"""Build a MixPlan with pan, width, offset, rate and ducking, then mix it in numpy.

Prints the ffmpeg filter graph of a three-track plan (a voice, music ducked
under it and an effect panned right), then renders the same tracks with
:meth:`vicp.core.audio_mixer.MixPlan.mix_numpy` and writes the result as
``mix.wav``. Ducking is ffmpeg-only - a sidechain needs two live streams - so
the numpy mix is the sum of the other track settings (its ``rate`` also shifts
pitch, while the ffmpeg plan uses atempo).

Run from the repository root::

    python examples/audio_map.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vicp.core.audio_mixer import MixPlan, Track
from vicp.core.media.ffmpeg import write_wav

OUT_DIR = Path(__file__).resolve().parent / "out"
RATE = 48000
SECONDS = 0.5


def _tone(hz: float, gain: float) -> NDArray[np.float32]:
    """A stereo sine at ``hz``, ``SECONDS`` long."""
    t = np.arange(int(SECONDS * RATE), dtype=np.float64) / RATE
    mono = gain * np.sin(2.0 * np.pi * hz * t)
    return np.repeat(mono[:, None], 2, axis=1).astype(np.float32)


def _plan() -> MixPlan:
    """A voice, music ducked under it and a right-panned effect."""
    return MixPlan(
        output="mix.wav",
        sample_rate=RATE,
        tracks=[
            Track(path="voice.wav", id="voice", gain_db=-3.0, fade_in_s=0.02),
            Track(
                path="music.wav",
                id="music",
                gain_db=-12.0,
                pan=-0.3,
                width=1.4,
                offset_s=0.1,
                rate=1.25,
                fade_in_s=0.1,
                fade_out_s=0.1,
                duck_under="voice",
                duck_amount_db=-9.0,
            ),
            Track(path="fx.wav", id="fx", pan=0.6, offset_s=0.2),
        ],
    )


def main(out_dir: Path | None = None) -> None:
    """Write ``ffmpeg_filter.txt`` and ``mix.wav`` into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    plan = _plan()
    graph = plan.ffmpeg_filter()
    print("ffmpeg filter_complex:")
    print(graph)
    filter_path = target / "ffmpeg_filter.txt"
    filter_path.write_text(graph + "\n", encoding="utf-8")

    mixed = plan.mix_numpy([_tone(220.0, 0.4), _tone(330.0, 0.3), _tone(880.0, 0.15)])
    peak = float(np.max(np.abs(mixed)))
    print(f"mixed {mixed.shape[0]} samples at {RATE} Hz, peak {peak:.3f} (ducking is ffmpeg-only)")
    wav_path = target / "mix.wav"
    write_wav("ffmpeg", wav_path, mixed / max(1.0, peak))
    print(f"wrote {filter_path} and {wav_path}")


if __name__ == "__main__":
    main()
