"""Animate a headline with a keyframe track and save one SVG per sampled frame.

A :class:`~vicp.core.keyframes.KeyframeTrack` slides the text across the frame
with an ease; :func:`~vicp.core.keyframes.animate` samples it once per frame and
:func:`~vicp.core.keyframes.animate_loop` reads the same track as a seamless
loop. Every sampled value is printed and drawn into its own SVG file.

Run from the repository root::

    python examples/kinetic_type.py
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.keyframes import Keyframe, animate, animate_loop, track
from vicp.core.svg_scene import rect, render, svg, text

OUT_DIR = Path(__file__).resolve().parent / "out"
WIDTH, HEIGHT = 1080, 480
FPS = 4
DURATION_S = 2.0


def main(out_dir: Path | None = None) -> None:
    """Sample the slide track and write ``frame_NN.svg`` files into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    slide = track("x", [Keyframe(0.0, 0.12, "ease_in_out"), Keyframe(1.5, 0.88)])
    for frame, x in animate(slide, DURATION_S, fps=FPS):
        t = frame / FPS
        looped = animate_loop(slide, t)
        print(f"frame {frame:02d} t={t:.2f}s x={x:.3f} loop={looped:.3f}")
        scene = svg(
            WIDTH,
            HEIGHT,
            [
                rect(0, 0, WIDTH, HEIGHT, fill="#101418"),
                text(round(x * WIDTH, 1), HEIGHT / 2, "kinetic type", size=96, fill="#f5f7fa", anchor="middle"),
            ],
        )
        (target / f"frame_{frame:02d}.svg").write_text(render(scene), encoding="utf-8")


if __name__ == "__main__":
    main()
