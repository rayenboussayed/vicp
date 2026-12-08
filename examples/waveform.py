"""Synthesise a two-tone signal and save its waveform as a PNG.

Mixes a 220 Hz tone with its 440 Hz octave under a decaying envelope (a plucked
feel), then draws it with :func:`vicp.core.audio_analysis.waveform_png`: one
min/max bar per pixel column, centred on the image midline.

Run from the repository root::

    python examples/waveform.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vicp.core.audio_analysis import waveform_png

OUT_DIR = Path(__file__).resolve().parent / "out"
RATE = 22050
SECONDS = 1.0


def _pluck() -> NDArray[np.float64]:
    """A decaying two-tone signal, roughly in [-1, 1]."""
    t = np.arange(int(SECONDS * RATE), dtype=np.float64) / RATE
    tone = 0.6 * np.sin(2.0 * np.pi * 220.0 * t) + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    return tone * np.exp(-2.0 * t)


def main(out_dir: Path | None = None) -> None:
    """Write ``waveform.png`` into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    samples = _pluck()
    png_path = target / "waveform.png"
    waveform_png(samples, str(png_path), width=1000, height=200, color="#4c8bf5")
    print(f"wrote {png_path} (peak {float(np.max(np.abs(samples))):.2f}, {SECONDS:.0f}s at {RATE} Hz)")


if __name__ == "__main__":
    main()
