"""Remotion-style JSON composition import: sequences -> vicp Timeline.

Remotion compositions are React/TS code, which a Python-only studio cannot
run. The data half is importable: a composition described as JSON (fps,
size, durationInFrames and sequences with text/image/video/audio elements)
maps onto the Timeline interchange format. Element types the renderer cannot
express are reported, never dropped silently.
"""

from __future__ import annotations

from typing import Any

from .schemas import (
    AudioTrack,
    ColorSource,
    ImageSource,
    Layer,
    ShapeSource,
    TextSource,
    Timeline,
    Transform,
    VideoSource,
)


def _layer_from(element: dict[str, Any], index: int, start_f: int, end_f: int, fps: int) -> Layer:
    """Map one non-audio sequence element to a layer."""
    kind = str(element.get("type", ""))
    if kind == "text":
        return Layer(
            id=f"text-{index}",
            start_f=start_f,
            end_f=end_f,
            source=TextSource(
                text=str(element.get("text", "")),
                size=float(element.get("size", 0.08)),
                color=element.get("color", "#ffffff"),
            ),
            transform=Transform(x=float(element.get("x", 0.5)), y=float(element.get("y", 0.5))),
        )
    if kind == "image":
        return Layer(
            id=f"image-{index}",
            start_f=start_f,
            end_f=end_f,
            source=ImageSource(asset=str(element.get("src", ""))),
        )
    if kind == "solid":
        return Layer(
            id=f"solid-{index}",
            start_f=start_f,
            end_f=end_f,
            source=ColorSource(color=element.get("color", "#000000")),
        )
    if kind == "shape":
        return Layer(
            id=f"shape-{index}",
            start_f=start_f,
            end_f=end_f,
            source=ShapeSource(
                shape=element.get("shape", "rect"),
                width=float(element.get("width", 0.2)),
                height=float(element.get("height", 0.2)),
                color=element.get("color", "#ffffff"),
            ),
            transform=Transform(x=float(element.get("x", 0.5)), y=float(element.get("y", 0.5))),
        )
    if kind == "video":
        start_from = int(element.get("startFrom", 0))
        return Layer(
            id=f"video-{index}",
            start_f=start_f,
            end_f=end_f,
            source=VideoSource(
                asset=str(element.get("src", "")),
                start_s=round(start_from / fps, 6),
                end_s=round((start_from + end_f - start_f) / fps, 6),
                audio=not bool(element.get("muted", False)),
            ),
        )
    raise ValueError(f"sequence {index}: unsupported element type {kind!r}")


def _audio_from(element: dict[str, Any], start_f: int, duration_f: int, fps: int) -> AudioTrack:
    """Map an audio sequence element to an audio track."""
    return AudioTrack(
        asset=str(element.get("src", "")),
        start_f=start_f,
        role=element.get("role", "sfx"),
        volume_db=float(element.get("volumeDb", 0.0)),
        duration_s=round(duration_f / fps, 6),
    )


def composition_to_timeline(comp: dict[str, Any]) -> Timeline:
    """Map a Remotion-style composition dict onto a vicp Timeline.

    ``sequences`` place elements at ``from`` for ``durationInFrames``; audio
    elements become audio tracks, the rest become layers. The timeline lasts
    the composition's own duration, extended when a sequence runs past it.
    """
    fps = int(comp.get("fps", 30))
    duration_f = int(comp.get("durationInFrames", 0))
    if duration_f < 1:
        raise ValueError("composition needs durationInFrames >= 1")
    layers: list[Layer] = []
    audio: list[AudioTrack] = []
    for index, sequence in enumerate(comp.get("sequences", []) or []):
        if not isinstance(sequence, dict):
            raise ValueError(f"sequence {index}: not an object")
        from_f = int(sequence.get("from", 0))
        length_f = int(sequence.get("durationInFrames", 0))
        if from_f < 0 or length_f < 1:
            raise ValueError(f"sequence {index}: from >= 0 and durationInFrames >= 1 are required")
        element = sequence.get("element") or {}
        if not isinstance(element, dict):
            raise ValueError(f"sequence {index}: element must be an object")
        if element.get("type") == "audio":
            audio.append(_audio_from(element, from_f, length_f, fps))
        else:
            layers.append(_layer_from(element, index, from_f, from_f + length_f, fps))
    ends = [layer.end_f for layer in layers]
    ends += [track.start_f + round((track.duration_s or 0.0) * fps) for track in audio]
    return Timeline(
        fps=fps,
        width=int(comp.get("width", 1920)),
        height=int(comp.get("height", 1080)),
        duration_f=max([duration_f, *ends]),
        background=comp.get("backgroundColor", "#101018"),
        layers=layers,
        audio=audio,
    )
