"""Scrub a fake compositor through the Previewer and save its frames as one strip.

Builds a :class:`~vicp.core.previewer.Previewer` with a four-frame LRU over a
stand-in compositor, walks the range with :meth:`Previewer.frames`, revisits
recent frames to show cache hits and prints :meth:`Previewer.stats` plus every
frame the compositor actually rendered. The frames are pasted left to right
into ``preview_strip.png``.

Run from the repository root::

    python examples/preview_frames.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from vicp.core.media.compositor import Compositor
from vicp.core.previewer import Previewer, PreviewOptions
from vicp.core.schemas import Timeline

OUT_DIR = Path(__file__).resolve().parent / "out"
WIDTH, HEIGHT = 96, 54
DURATION_F = 12
CACHE_FRAMES = 4


class SolidCompositor(Compositor):
    """Compositor stand-in: solid frames tagged with their frame number, no layers."""

    def __init__(self, tl: Timeline) -> None:
        # Skip Compositor.__init__: a stand-in never resolves assets or draws layers.
        self.tl = tl
        self.rendered: list[int] = []

    def frame(self, f: int, boxes: dict[str, tuple[int, int, int, int]] | None = None) -> NDArray[np.uint8]:
        self.rendered.append(f)
        if boxes is not None:
            boxes["solid"] = (0, 0, WIDTH, HEIGHT)
        shade = 40 + (f * 16) % 200
        return np.full((HEIGHT, WIDTH, 3), shade, np.uint8)


def main(out_dir: Path | None = None) -> None:
    """Write ``preview_strip.png`` into ``out_dir`` and print the preview stats."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    tl = Timeline(fps=10, width=WIDTH, height=HEIGHT, duration_f=DURATION_F)
    compositor = SolidCompositor(tl)
    previewer = Previewer(compositor, PreviewOptions(end_f=DURATION_F - 1, cache_frames=CACHE_FRAMES))
    frames = list(previewer.frames())
    for f in (10, 11, 10):  # the last frames are still cached: hits, not re-renders
        previewer.seek(f)
    print(f"compositor rendered: {compositor.rendered}")
    print(f"preview stats: {previewer.stats()}")

    strip = Image.new("RGB", (WIDTH * len(frames), HEIGHT), "#000000")
    for index, frame in enumerate(frames):
        strip.paste(frame.convert("RGB"), (index * WIDTH, 0))
        ImageDraw.Draw(strip).text((index * WIDTH + 4, 4), f"{index:02d}", fill="#ff5a36")
    strip_path = target / "preview_strip.png"
    strip.save(strip_path)
    print(f"wrote {strip_path} ({strip.width}x{strip.height})")


if __name__ == "__main__":
    main()
