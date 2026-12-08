"""Find the beat of a click track and animate a four-second launch intro.

Writes a 120 BPM click track to WAV, reads its tempo and onsets back with
:func:`vicp.core.beats.detect_beats`, snaps a few planned cuts onto the grid
with :func:`vicp.core.music_sync.snap_cuts_to_beats`, then samples scale,
opacity and position tracks built by
:class:`vicp.core.keyframes.TimelineBuilder` and saves one SVG per frame - the
logo springs in and the ring pulses on every beat.

Run from the repository root::

    python examples/intro.py
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vicp.core.beats import detect_beats, nearest_beat
from vicp.core.keyframes import KeyframeTrack, TimelineBuilder, animate, interpolate
from vicp.core.media.ffmpeg import write_wav
from vicp.core.music_sync import snap_cuts_to_beats
from vicp.core.svg_scene import SvgNode, circle, group, rect, render, svg, text

OUT_DIR = Path(__file__).resolve().parent / "out"
WIDTH, HEIGHT = 1920, 1080
FPS = 10
DURATION_S = 4.0
BPM = 120.0
RATE = 22050
PLANNED_CUTS = [0.4, 1.1, 1.6, 2.4, 3.1]


def _click_track(bpm: float = BPM, seconds: float = DURATION_S) -> NDArray[np.float32]:
    """A stereo click at every beat: a short decaying 1 kHz tick."""
    samples = np.zeros(int(seconds * RATE), dtype=np.float64)
    period = 60.0 / bpm
    click_len = int(0.03 * RATE)
    t: NDArray[np.float64] = np.arange(click_len, dtype=np.float64) / RATE
    click = np.sin(2.0 * np.pi * 1000.0 * t) * np.exp(-t * 120.0)
    for index in range(int(seconds / period) + 1):
        start = int(index * period * RATE)
        end = min(start + click_len, samples.size)
        samples[start:end] += click[: end - start]
    return np.repeat(samples[:, None], 2, axis=1).astype(np.float32)


def _tracks() -> dict[str, KeyframeTrack]:
    """Scale, opacity and vertical position as keyframe tracks."""
    return (
        TimelineBuilder()
        .at(0.0, duration=0.5)
        .animate("opacity", 0.0, 1.0, easing="ease_out")
        .at(0.0, duration=0.6)
        .animate("scale", 0.2, 1.0, easing="spring")
        .at(0.1, duration=0.7)
        .animate("y", 0.62, 0.5, easing="ease_out")
        .at(3.2, duration=0.6)
        .animate("scale", 1.0, 1.15, easing="ease_in")
        .build()
    )


def _pulse(beats: list[float], t: float) -> float:
    """1 on a beat, fading to 0 within 0.22 s of it."""
    if not beats:
        return 0.0
    return max(0.0, 1.0 - abs(nearest_beat(beats, t) - t) / 0.22)


def _frame(t: float, scale: float, opacity: float, y: float, pulse: float) -> SvgNode:
    """One intro frame: a pulsing ring behind the springy logo and its subtitle."""
    cx, cy = WIDTH / 2, HEIGHT / 2
    ring = circle(cx, cy, 200 + 70 * pulse, fill="none", stroke="#ff5a36", stroke_width=6)
    title = text(cx, HEIGHT * y, "vicp", size=round(170 * scale), fill="#f5f7fa", anchor="middle")
    subtitle = text(cx, HEIGHT * y + 100, "code your video", size=44, fill="#9aa4b2", anchor="middle")
    return svg(
        WIDTH,
        HEIGHT,
        [
            rect(0, 0, WIDTH, HEIGHT, fill="#0f1220"),
            group([ring], opacity=round(0.25 + 0.75 * pulse, 3)),
            group([title], opacity=opacity),
            group([subtitle], opacity=min(opacity, max(0.0, (t - 0.6) / 0.6))),
        ],
    )


def main(out_dir: Path | None = None) -> None:
    """Write ``intro_click.wav``, ``intro_beats.json`` and ``intro_NN.svg`` frames."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)

    wav_path = target / "intro_click.wav"
    write_wav("ffmpeg", wav_path, _click_track(), RATE)
    grid = detect_beats(wav_path)
    print(f"click track: {len(grid.beats_s)} beats, {grid.bpm} BPM, confidence {grid.confidence}")
    cut_plan = snap_cuts_to_beats(PLANNED_CUTS, grid.beats_s)
    print(f"cuts {PLANNED_CUTS} -> {cut_plan.cuts_s} (snapped {cut_plan.snapped})")

    beats_path = target / "intro_beats.json"
    beats_path.write_text(
        json.dumps(
            {"bpm": grid.bpm, "confidence": grid.confidence, "beats_s": grid.beats_s, "cuts": asdict(cut_plan)},
            indent=2,
        ),
        encoding="utf-8",
    )

    tracks = _tracks()
    scale_track = tracks["scale"]
    opacity_track = tracks["opacity"]
    y_track = tracks["y"]
    for frame, _ in animate(scale_track, DURATION_S, fps=FPS):
        t = frame / FPS
        scene = _frame(
            t,
            interpolate(scale_track, t),
            interpolate(opacity_track, t),
            interpolate(y_track, t),
            _pulse(grid.beats_s, t),
        )
        (target / f"intro_{frame:02d}.svg").write_text(render(scene), encoding="utf-8")
    print(f"wrote {beats_path} and {round(DURATION_S * FPS)} frames at {FPS} fps")


if __name__ == "__main__":
    main()
