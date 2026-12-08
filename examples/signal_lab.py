"""Explain a sine wave frame by frame: animated axes, a travelling curve and labels.

Samples two cycles of a sine into an SVG path while the axes grow in, the
curve is revealed left to right and the labels fade in - all driven by
:class:`~vicp.core.keyframes.TimelineBuilder` tracks read with
:func:`~vicp.core.keyframes.interpolate` - then writes one
:func:`vicp.core.svg_scene.render` frame per sampled time.

Run from the repository root::

    python examples/signal_lab.py
"""

from __future__ import annotations

import math
from pathlib import Path

from vicp.core.keyframes import KeyframeTrack, TimelineBuilder, animate, interpolate
from vicp.core.svg_scene import SvgNode, circle, group, path, rect, render, svg, text

OUT_DIR = Path(__file__).resolve().parent / "out"
WIDTH, HEIGHT = 1280, 720
FPS = 6
DURATION_S = 2.0
MARGIN = 140.0
MID = HEIGHT / 2.0
AMP = 210.0
CYCLES = 2.0
STEPS = 160
TICK_LABELS = ("0", "π", "2π", "3π", "4π")


def _tracks() -> dict[str, KeyframeTrack]:
    """Axes growth, curve reveal, label fade and wave phase over two seconds."""
    return (
        TimelineBuilder()
        .at(0.0, duration=0.6)
        .animate("axes", 0.0, 1.0, easing="ease_out")
        .at(0.0, duration=1.2)
        .animate("reveal", 0.0, 1.0, easing="ease_in_out")
        .at(0.4, duration=0.5)
        .animate("labels", 0.0, 1.0, easing="ease_out")
        .at(0.0, duration=DURATION_S)
        .animate("phase", 0.0, 0.5)
        .build()
    )


def _wave_path(reveal: float, phase: float) -> str:
    """The sine up to ``reveal`` of the axis, shifted by ``phase`` cycles."""
    left = MARGIN
    span = WIDTH - 2 * MARGIN
    points: list[str] = []
    for step in range(STEPS + 1):
        u = step / STEPS
        if u > reveal:
            break
        x = left + span * u
        y = MID - AMP * math.sin(2.0 * math.pi * (CYCLES * u + phase))
        points.append(f"{x:.1f} {y:.1f}")
    return "M " + " L ".join(points) if points else "M 0 0"


def _frame(axes: float, reveal: float, labels: float, phase: float) -> SvgNode:
    """One explainer frame with axes sized by ``axes`` and labels at ``labels`` opacity."""
    left = MARGIN
    right = WIDTH - MARGIN
    children: list[SvgNode] = [
        rect(0, 0, WIDTH, HEIGHT, fill="#0f1220"),
        text(left, 70, "signal lab", size=40, fill="#f5f7fa"),
    ]
    # Axes grow out from their origin at (left, MID).
    x_axis = f"M {left:.1f} {MID:.1f} L {left + (right - left) * axes:.1f} {MID:.1f}"
    children.append(path(x_axis, stroke="#9aa4b2", stroke_width=2))
    children.append(
        path(
            f"M {left:.1f} {MID + AMP * 1.3 * axes:.1f} L {left:.1f} {MID - AMP * 1.3 * axes:.1f}",
            stroke="#9aa4b2",
            stroke_width=2,
        )
    )
    for index, label in enumerate(TICK_LABELS):
        fraction = index / (len(TICK_LABELS) - 1)
        if axes < fraction:
            continue
        x = left + (right - left) * fraction
        children.append(path(f"M {x:.1f} {MID - 6:.1f} L {x:.1f} {MID + 6:.1f}", stroke="#9aa4b2", stroke_width=2))
        children.append(group([text(x, MID + 40, label, size=28, fill="#9aa4b2", anchor="middle")], opacity=labels))
    # The curve, its leading dot and the labels that name what is on screen.
    children.append(path(_wave_path(reveal, phase), stroke="#4c8bf5", stroke_width=4))
    if reveal > 0.0:
        head_x = left + (right - left) * reveal
        head_y = MID - AMP * math.sin(2.0 * math.pi * (CYCLES * reveal + phase))
        children.append(circle(head_x, head_y, 8, fill="#ff5a36"))
    children.append(
        group(
            [text(right - 320, MID - AMP - 30, "sin(2π f t)", size=32, fill="#ff5a36")],
            opacity=labels,
        )
    )
    children.append(
        group(
            [text(left + 20, MID - AMP * 1.1, "amplitude", size=26, fill="#9aa4b2")],
            opacity=labels,
        )
    )
    children.append(group([text(right - 40, MID + 80, "t →", size=28, fill="#9aa4b2", anchor="end")], opacity=labels))
    return svg(WIDTH, HEIGHT, children)


def main(out_dir: Path | None = None) -> None:
    """Write ``signal_lab_NN.svg`` frames into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    tracks = _tracks()
    axes_track = tracks["axes"]
    reveal_track = tracks["reveal"]
    labels_track = tracks["labels"]
    phase_track = tracks["phase"]
    for frame, _ in animate(axes_track, DURATION_S, fps=FPS):
        t = frame / FPS
        scene = _frame(
            interpolate(axes_track, t),
            interpolate(reveal_track, t),
            interpolate(labels_track, t),
            interpolate(phase_track, t),
        )
        (target / f"signal_lab_{frame:02d}.svg").write_text(render(scene), encoding="utf-8")
    print(f"wrote {round(DURATION_S * FPS)} frames at {FPS} fps ({CYCLES:g} cycles, amplitude {AMP:g})")


if __name__ == "__main__":
    main()
