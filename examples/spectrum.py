"""Synthesise a chord and draw its spectrum as SVG bars.

Adds three sine partials into one chord, groups its FFT into logarithmic bands
with :func:`vicp.core.spectrum.spectrum_bands`, slices the clip into video
frames with :func:`vicp.core.spectrum.frames` and serialises the first frame's
mirrored bars with :func:`vicp.core.spectrum.to_svg`.

Run from the repository root::

    python examples/spectrum.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vicp.core.spectrum import frames, spectrum_bands, to_svg

OUT_DIR = Path(__file__).resolve().parent / "out"
RATE = 22050
CHORD_HZ = (220.0, 277.18, 329.63)  # A3, C#4, E4: A major
BANDS = 32


def _chord(seconds: float = 0.5) -> NDArray[np.float64]:
    """A major chord as mono float samples at ``RATE``."""
    t = np.arange(int(seconds * RATE), dtype=np.float64) / RATE
    mix = np.zeros_like(t)
    for hz in CHORD_HZ:
        mix += np.sin(2.0 * np.pi * hz * t)
    return mix / len(CHORD_HZ)


def main(out_dir: Path | None = None) -> None:
    """Write ``spectrum.svg`` (one frame of bars) into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    samples = _chord().tolist()
    bars, freqs = spectrum_bands(samples, RATE, bands=BANDS)
    peak = bars.index(max(bars))
    print(f"{BANDS} bands, loudest at {freqs[peak]:.0f} Hz ({max(bars):.3f})")
    first = frames(samples, RATE, fps=4, bands=BANDS)[0]
    svg_path = target / "spectrum.svg"
    svg_path.write_text(to_svg(first), encoding="utf-8")
    print(f"wrote {svg_path}")


if __name__ == "__main__":
    main()
