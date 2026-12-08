"""Render a tiny inline Lottie animation to one SVG per frame.

Parses a minimal Lottie document - one shape layer, an orange rounded square
whose position is keyframed - with :func:`vicp.core.lottie.parse_lottie`,
evaluates every frame of its range with :func:`vicp.core.lottie.render_frame`
and serialises the resulting :mod:`vicp.core.svg_scene` tree.

Run from the repository root::

    python examples/lottie_frame.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vicp.core.lottie import duration_s, parse_lottie, render_frame
from vicp.core.svg_scene import render

OUT_DIR = Path(__file__).resolve().parent / "out"

# A 320x180 document at 12 fps: the square slides right over its eight frames.
ANIMATION: dict[str, Any] = {
    "v": "5.7.4",
    "fr": 12,
    "ip": 0,
    "op": 8,
    "w": 320,
    "h": 180,
    "nm": "slide",
    "layers": [
        {
            "ty": 4,
            "nm": "square",
            "ip": 0,
            "op": 8,
            "ks": {
                "p": {
                    "a": 1,
                    "k": [
                        {"t": 0, "s": [48.0, 90.0], "e": [272.0, 90.0]},
                        {"t": 8, "s": [272.0, 90.0]},
                    ],
                },
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 45},
            },
            "shapes": [
                {
                    "ty": "gr",
                    "it": [
                        {"ty": "rc", "p": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [48, 48]}, "r": {"a": 0, "k": 6}},
                        {"ty": "fl", "c": {"a": 0, "k": [1.0, 0.45, 0.2, 1.0]}},
                    ],
                }
            ],
        }
    ],
}


def main(out_dir: Path | None = None) -> None:
    """Write ``lottie_NN.svg`` for every frame into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    anim = parse_lottie(ANIMATION)
    print(f"{anim.width}x{anim.height} at {anim.fps:g} fps, {duration_s(anim):.2f}s, {len(anim.layers)} layer(s)")
    for frame in range(anim.in_frame, anim.out_frame):
        svg_path = target / f"lottie_{frame:02d}.svg"
        svg_path.write_text(render(render_frame(anim, frame)), encoding="utf-8")
        print(f"frame {frame:02d} -> {svg_path.name}")


if __name__ == "__main__":
    main()
