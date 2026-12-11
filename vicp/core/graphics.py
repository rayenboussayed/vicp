"""Motion-graphics templates as ordinary timeline layers (ffmpeg-skill graphics).

Each template renders to text/shape layers with keyframed motion, so the
existing compositor draws them and every editor can edit the result (no
baked-in pixels, no image assets). Brand colours come from a small mapping
(``primary``, ``accent``, ``text``, ``muted``) with a default palette.

Templates: title, lower-third, chapter, progress, countdown, bug, sticker,
hook, meme. Positions use the same nine anchors as the ffmpeg-skill overlay.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .media.colors import rgba
from .schemas import Keyframe, Layer, ShapeSource, TextSource, Transform

GraphicsTemplate = Literal["title", "lower-third", "chapter", "progress", "countdown", "bug", "sticker", "hook", "meme"]
Position = Literal["top-left", "top", "top-right", "left", "center", "right", "bottom-left", "bottom", "bottom-right"]

DEFAULT_BRAND: dict[str, str] = {"primary": "#111827", "accent": "#f59e0b", "text": "#ffffff", "muted": "#d1d5db"}

_ANCHORS: dict[Position, tuple[float, float]] = {
    "top-left": (0.06, 0.08),
    "top": (0.5, 0.08),
    "top-right": (0.94, 0.08),
    "left": (0.06, 0.5),
    "center": (0.5, 0.5),
    "right": (0.94, 0.5),
    "bottom-left": (0.06, 0.92),
    "bottom": (0.5, 0.92),
    "bottom-right": (0.94, 0.92),
}


class GraphicsSpec(BaseModel):
    """One template instance: where it runs, what it says and how it looks."""

    template: GraphicsTemplate
    start_f: int = Field(ge=0)
    end_f: int = Field(gt=0)
    title: str = Field("", max_length=500)
    subtitle: str = Field("", max_length=500)
    name: str = Field("", max_length=200)
    position: Position = "center"
    brand: dict[str, str] | None = None
    count_from: int = Field(5, ge=1, le=60)
    progress_segments: int = Field(12, ge=1, le=60)

    @model_validator(mode="after")
    def _order(self) -> GraphicsSpec:
        if self.end_f <= self.start_f:
            raise ValueError("end_f must be greater than start_f")
        return self


# --------------------------------------------------------------------------------------------- builders


def _text(
    layer_id: str,
    start_f: int,
    end_f: int,
    text: str,
    *,
    size: float,
    color: str,
    x: float,
    y: float,
    anchor: tuple[float, float] = (0.5, 0.5),
    align: Literal["left", "center", "right"] = "center",
    stroke: float = 0.0,
    stroke_color: str = "#000000",
    z: int = 11,
    keyframes: list[Keyframe] | None = None,
    typewriter_frames: int | None = None,
) -> Layer:
    return Layer(
        id=layer_id,
        start_f=start_f,
        end_f=end_f,
        z=z,
        source=TextSource(
            text=text,
            size=size,
            color=color,
            align=align,
            stroke=stroke,
            stroke_color=stroke_color,
            typewriter_frames=typewriter_frames,
        ),
        transform=Transform(x=x, y=y, anchor=anchor),
        keyframes=keyframes or [],
    )


def _bar(
    layer_id: str,
    start_f: int,
    end_f: int,
    *,
    width: float,
    height: float,
    color: str,
    x: float,
    y: float,
    anchor: tuple[float, float] = (0.5, 0.5),
    radius: float = 0.3,
    z: int = 10,
    keyframes: list[Keyframe] | None = None,
) -> Layer:
    return Layer(
        id=layer_id,
        start_f=start_f,
        end_f=end_f,
        z=z,
        source=ShapeSource(shape="rounded", width=width, height=height, color=color, radius=radius),
        transform=Transform(x=x, y=y, anchor=anchor),
        keyframes=keyframes or [],
    )


def _fade(frames: int) -> list[Keyframe]:
    """Fade in over the first frames, hold, fade out over the last ones (strictly increasing)."""
    edge = max(1, min(8, frames // 4))
    keyframes = [Keyframe(f=0, opacity=0.0, ease="outCubic"), Keyframe(f=edge, opacity=1.0, ease="outCubic")]
    out_start = frames - edge
    if out_start > edge:
        keyframes.append(Keyframe(f=out_start, opacity=1.0, ease="inCubic"))
    keyframes.append(Keyframe(f=max(frames - 1, out_start + 1), opacity=0.0, ease="inCubic"))
    return keyframes


def _slide_fade(frames: int, target_x: float) -> list[Keyframe]:
    """Slide in from the left, hold, fade out (strictly increasing frames)."""
    slide = min(10, max(1, frames // 3))
    out_start = max(frames - 8, slide + 1)
    return [
        Keyframe(f=0, x=target_x - 0.4, opacity=0.0, ease="outCubic"),
        Keyframe(f=slide, x=target_x, opacity=1.0, ease="outCubic"),
        Keyframe(f=out_start, x=target_x, opacity=1.0, ease="inCubic"),
        Keyframe(f=max(frames - 1, out_start + 1), x=target_x, opacity=0.0, ease="inCubic"),
    ]


def _pop(frames: int) -> list[Keyframe]:
    """Scale pop-in with a slight overshoot, strictly increasing frames."""
    first = min(6, max(2, frames // 3))
    second = min(first + 4, max(frames - 1, first + 1))
    return [
        Keyframe(f=0, scale=0.6, opacity=0.0, ease="outCubic"),
        Keyframe(f=first, scale=1.08, opacity=1.0, ease="outCubic"),
        Keyframe(f=second, scale=1.0, opacity=1.0, ease="inOutCubic"),
    ]


def _brand(spec: GraphicsSpec) -> dict[str, str]:
    merged = {**DEFAULT_BRAND, **(spec.brand or {})}
    for value in merged.values():
        rgba(value)  # fail fast on a malformed colour instead of at render time
    return merged


def _require(spec: GraphicsSpec, field: str, value: str) -> str:
    if not value.strip():
        raise ValueError(f"{spec.template} needs {field} text")
    return value


# --------------------------------------------------------------------------------------------- templates


def _title_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    title = _require(spec, "title", spec.title)
    layers = [
        _text(
            "title-main",
            spec.start_f,
            spec.end_f,
            title,
            size=0.1,
            color=brand["text"],
            x=0.5,
            y=0.44,
            keyframes=_fade(frames),
        )
    ]
    if spec.subtitle:
        layers.append(
            _text(
                "title-sub",
                spec.start_f,
                spec.end_f,
                spec.subtitle,
                size=0.045,
                color=brand["muted"],
                x=0.5,
                y=0.55,
                keyframes=_fade(frames),
            )
        )
    return layers


def _lower_third_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    name = _require(spec, "name", spec.name)
    x, y = 0.06, 0.84
    layers = [
        _bar(
            "lower-third-bar",
            spec.start_f,
            spec.end_f,
            width=0.52,
            height=0.14,
            color=brand["primary"],
            x=x,
            y=y,
            anchor=(0.0, 0.5),
            keyframes=_slide_fade(frames, x),
        ),
        _text(
            "lower-third-name",
            spec.start_f,
            spec.end_f,
            name,
            size=0.055,
            color=brand["text"],
            x=x + 0.02,
            y=y - 0.02,
            anchor=(0.0, 0.5),
            align="left",
            keyframes=_fade(frames),
        ),
    ]
    if spec.subtitle:
        layers.append(
            _text(
                "lower-third-role",
                spec.start_f,
                spec.end_f,
                spec.subtitle,
                size=0.032,
                color=brand["muted"],
                x=x + 0.02,
                y=y + 0.03,
                anchor=(0.0, 0.5),
                align="left",
                keyframes=_fade(frames),
            )
        )
    return layers


def _chapter_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    title = _require(spec, "title", spec.title)
    x, y = _ANCHORS[spec.position]
    return [
        _bar(
            "chapter-chip",
            spec.start_f,
            spec.end_f,
            width=0.3,
            height=0.07,
            color=brand["primary"],
            x=x,
            y=y,
            keyframes=_fade(frames),
        ),
        _text(
            "chapter-text",
            spec.start_f,
            spec.end_f,
            title,
            size=0.036,
            color=brand["text"],
            x=x,
            y=y,
            keyframes=_fade(frames),
        ),
    ]


def _progress_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    segments = spec.progress_segments
    # Typewriter reveals the filled blocks first, so the bar grows left to right.
    return [
        _text(
            "progress-bar",
            spec.start_f,
            spec.end_f,
            "▰" * segments + "▱" * segments,
            size=0.028,
            color=brand["accent"],
            x=0.5,
            y=0.96,
            typewriter_frames=frames,
        )
    ]


def _countdown_layers(spec: GraphicsSpec, _frames: int, brand: Mapping[str, str]) -> list[Layer]:
    total = spec.count_from + 1
    span = spec.end_f - spec.start_f
    step = max(1, span // total)
    layers: list[Layer] = []
    for index, number in enumerate(range(spec.count_from, -1, -1)):
        start = spec.start_f + index * step
        end = spec.end_f if index == total - 1 else min(start + step, spec.end_f)
        if end <= start:
            continue  # the window is shorter than the number of steps
        layers.append(
            _text(
                f"countdown-{number}",
                start,
                end,
                str(number),
                size=0.3,
                color=brand["text"],
                x=0.5,
                y=0.5,
                stroke=0.04,
                stroke_color=brand["primary"],
            )
        )
    return layers


def _bug_layers(spec: GraphicsSpec, _frames: int, brand: Mapping[str, str]) -> list[Layer]:
    title = _require(spec, "title", spec.title)
    x, y = _ANCHORS[spec.position]
    return [_text("bug-text", spec.start_f, spec.end_f, title, size=0.032, color=brand["text"], x=x, y=y, stroke=0.01)]


def _sticker_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    text = _require(spec, "title", spec.title)
    x, y = _ANCHORS[spec.position]
    width = min(0.5, max(0.1, 0.02 * len(text) + 0.08))
    return [
        _bar(
            "sticker-chip",
            spec.start_f,
            spec.end_f,
            width=width,
            height=0.09,
            color=brand["accent"],
            x=x,
            y=y,
            keyframes=_pop(frames),
        ),
        _text(
            "sticker-text",
            spec.start_f,
            spec.end_f,
            text,
            size=0.036,
            color=brand["primary"],
            x=x,
            y=y,
            keyframes=_pop(frames),
        ),
    ]


def _hook_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    title = _require(spec, "title", spec.title)
    return [
        _text(
            "hook-title",
            spec.start_f,
            spec.end_f,
            title,
            size=0.075,
            color=brand["text"],
            x=0.5,
            y=0.12,
            stroke=0.02,
            keyframes=_fade(frames),
        ),
        _bar(
            "hook-line",
            spec.start_f,
            spec.end_f,
            width=0.9,
            height=0.006,
            color=brand["accent"],
            x=0.5,
            y=0.2,
            keyframes=_fade(frames),
        ),
    ]


def _meme_layers(spec: GraphicsSpec, frames: int, brand: Mapping[str, str]) -> list[Layer]:
    layers: list[Layer] = []
    if spec.title.strip():
        layers.append(
            _text(
                "meme-top",
                spec.start_f,
                spec.end_f,
                spec.title.upper(),
                size=0.09,
                color=brand["text"],
                x=0.5,
                y=0.1,
                stroke=0.12,
                keyframes=_fade(frames),
            )
        )
    if spec.subtitle.strip():
        layers.append(
            _text(
                "meme-bottom",
                spec.start_f,
                spec.end_f,
                spec.subtitle.upper(),
                size=0.09,
                color=brand["text"],
                x=0.5,
                y=0.9,
                stroke=0.12,
                keyframes=_fade(frames),
            )
        )
    if not layers:
        raise ValueError("meme needs top or bottom text")
    return layers


_BUILDERS: dict[GraphicsTemplate, Callable[[GraphicsSpec, int, Mapping[str, str]], list[Layer]]] = {
    "title": _title_layers,
    "lower-third": _lower_third_layers,
    "chapter": _chapter_layers,
    "progress": _progress_layers,
    "countdown": _countdown_layers,
    "bug": _bug_layers,
    "sticker": _sticker_layers,
    "hook": _hook_layers,
    "meme": _meme_layers,
}


def template_layers(spec: GraphicsSpec) -> list[Layer]:
    """Layers for one template instance (countdown spans several layers)."""
    return _BUILDERS[spec.template](spec, spec.end_f - spec.start_f, _brand(spec))


def unique_layers(layers: list[Layer], existing: Collection[str]) -> list[Layer]:
    """Rename layers that collide with existing ids (``-2``, ``-3`` ...), keeping ids <= 64 chars."""
    taken = set(existing)
    result: list[Layer] = []
    for layer in layers:
        candidate = layer.id
        suffix = 2
        while candidate in taken:
            candidate = f"{layer.id[:56]}-{suffix}"
            suffix += 1
        taken.add(candidate)
        result.append(layer.model_copy(update={"id": candidate}))
    return result
