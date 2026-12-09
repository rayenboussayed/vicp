"""Timeline edit operations (OpenFilm Edit/Cut #20): trim, split, reorder, disable, gain, speed, fades.

Pure functions over :class:`vicp.core.schemas.Timeline`; no I/O. Every function
returns a new Timeline so callers can keep undo history cheaply.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from vicp.core.overrides import apply_overrides
from vicp.core.schemas import (
    AudioSource,
    AudioTrack,
    Captions,
    Layer,
    Timeline,
    TimelineScene,
    VideoSource,
    Word,
)


def find_layer(tl: Timeline, layer_id: str) -> Layer:
    for layer in tl.layers:
        if layer.id == layer_id:
            return layer
    raise KeyError(layer_id)


def _replace_layers(tl: Timeline, layers: list[Layer]) -> Timeline:
    return tl.model_copy(update={"layers": layers})


def trim(tl: Timeline, layer_id: str, start_f: int, end_f: int) -> Timeline:
    """Set a layer's frame range (clamped to the timeline)."""
    layer = find_layer(tl, layer_id)
    s = max(0, min(start_f, tl.duration_f - 1))
    e = max(s + 1, min(end_f, tl.duration_f))
    updated = layer.model_copy(update={"start_f": s, "end_f": e})
    return _replace_layers(tl, [updated if item.id == layer_id else item for item in tl.layers])


def split(tl: Timeline, layer_id: str, at_f: int) -> Timeline:
    """Split a layer at a frame into two layers (left keeps the id, right gets ``id_b``)."""
    layer = find_layer(tl, layer_id)
    if not (layer.start_f < at_f < layer.end_f):
        raise ValueError("split frame must be inside the layer")
    left = layer.model_copy(update={"end_f": at_f})
    right = layer.model_copy(update={"id": f"{layer.id}_b", "start_f": at_f})
    layers: list[Layer] = []
    for item in tl.layers:
        if item.id == layer_id:
            layers.extend([left, right])
        else:
            layers.append(item)
    return _replace_layers(tl, layers)


def reorder(tl: Timeline, order: list[str]) -> Timeline:
    """Reorder layers by id; ids not listed are appended in their original order."""
    by_id = {layer.id: layer for layer in tl.layers}
    seen: set[str] = set()
    out: list[Layer] = []
    for lid in order:
        if lid in by_id and lid not in seen:
            out.append(by_id[lid])
            seen.add(lid)
    out.extend(layer for layer in tl.layers if layer.id not in seen)
    return _replace_layers(tl, out)


def set_enabled(tl: Timeline, layer_id: str, enabled: bool) -> Timeline:
    """Enable/disable a layer using the sign of ``z`` as a reversible marker.

    Timelines have no explicit enabled flag, so a disabled layer is pushed to a
    negative ``z``; the renderer skips negative-z layers while timing is kept.
    """
    layer = find_layer(tl, layer_id)
    z = abs(layer.z) if enabled else -abs(layer.z) - 1
    updated = layer.model_copy(update={"z": z})
    return _replace_layers(tl, [updated if item.id == layer_id else item for item in tl.layers])


def set_audio_gain(tl: Timeline, index: int, volume_db: float) -> Timeline:
    """Set the gain of an audio track by index."""
    if not 0 <= index < len(tl.audio):
        raise IndexError(index)
    clamped = max(-60.0, min(24.0, volume_db))
    audio = [
        track.model_copy(update={"volume_db": clamped}) if i == index else track for i, track in enumerate(tl.audio)
    ]
    return tl.model_copy(update={"audio": audio})


def add_fade(tl: Timeline, index: int, fade_in_s: float = 0.0, fade_out_s: float = 0.0) -> Timeline:
    """Set fade in/out seconds on an audio track."""
    if not 0 <= index < len(tl.audio):
        raise IndexError(index)
    audio = [
        track.model_copy(update={"fade_in_s": max(0.0, fade_in_s), "fade_out_s": max(0.0, fade_out_s)})
        if i == index
        else track
        for i, track in enumerate(tl.audio)
    ]
    return tl.model_copy(update={"audio": audio})


def set_source_gain(tl: Timeline, layer_id: str, gain: float) -> Timeline:
    """Set a clip's source volume from a linear gain, clamped to ``0..2`` (1 keeps the level).

    The gain is stored as ``volume_db`` like the override volume mapping: ``0`` mutes to the
    audio floor (-60 dB) and ``2`` is about +6 dB. Only sources that carry a volume field
    (video, audio) accept a gain.

    Raises:
        ValueError: the layer's source has no volume.
    """
    layer = find_layer(tl, layer_id)
    source = layer.source
    if not isinstance(source, (VideoSource, AudioSource)):
        raise ValueError(f"layer {layer_id} has no volume (kind {source.kind})")
    clamped = max(0.0, min(2.0, gain))
    volume_db = -60.0 if clamped <= 0 else max(-60.0, min(24.0, 20 * math.log10(clamped)))
    updated = layer.model_copy(update={"source": source.model_copy(update={"volume_db": volume_db})})
    return _replace_layers(tl, [updated if item.id == layer_id else item for item in tl.layers])


def set_speed(tl: Timeline, layer_id: str, speed: float) -> Timeline:
    """Set a video clip's playback speed in ``0.1..100``; :class:`VideoSource` validates the value.

    Raises:
        ValueError: the layer is not a video clip, or the speed is outside the range.
    """
    layer = find_layer(tl, layer_id)
    if not isinstance(layer.source, VideoSource):
        raise ValueError(f"layer {layer_id} is not a video clip (kind {layer.source.kind})")
    if not 0.1 <= speed <= 100:
        raise ValueError(f"speed must be within 0.1..100, got {speed:g}")
    source = VideoSource.model_validate({**layer.source.model_dump(), "speed": speed})
    updated = layer.model_copy(update={"source": source})
    return _replace_layers(tl, [updated if item.id == layer_id else item for item in tl.layers])


def set_fades(tl: Timeline, layer_id: str, fade_in_s: float | None = None, fade_out_s: float | None = None) -> Timeline:
    """Set fade seconds on a layer's enter/exit motions (``0`` clears a fade, ``None`` keeps it).

    The seconds become ``Motion(type="fade")`` frames at the timeline's fps (capped at the
    motion's 600-frame limit), so the picture fades without changing the layer's timing - the
    same mapping hand-edit overrides use.
    """
    find_layer(tl, layer_id)
    fade: dict[str, Any] = {}
    if fade_in_s is not None:
        fade["in"] = fade_in_s
    if fade_out_s is not None:
        fade["out"] = fade_out_s
    return apply_overrides(tl, {layer_id: {"fade": fade}})


def append_audio(tl: Timeline, track: AudioTrack) -> Timeline:
    return tl.model_copy(update={"audio": [*tl.audio, track]})


def crop_to_box(tl: Timeline, layer_id: str, x: float, y: float, w: float, h: float) -> Timeline:
    """Place a layer inside a pixel rectangle of the frame - its crop box.

    The rectangle becomes the layer's transform box: ``width``/``height`` are the
    rectangle as fractions of the frame, and ``x``/``y`` put the layer's anchor at the
    matching point inside it (the centre for the default 0.5 anchor). ``fit`` still
    decides how the source fills that box, so the layer keeps its own aspect rule.

    Raises:
        ValueError: a non-positive size, or a rectangle outside the frame.
    """
    layer = find_layer(tl, layer_id)
    if w <= 0 or h <= 0:
        raise ValueError(f"crop: width and height must be positive, got {w:g}x{h:g}")
    if x < 0 or y < 0 or x + w > tl.width or y + h > tl.height:
        raise ValueError(
            f"crop: rectangle x={x:g} y={y:g} w={w:g} h={h:g} does not fit the {tl.width}x{tl.height} frame"
        )
    anchor_x, anchor_y = layer.transform.anchor
    transform = layer.transform.model_copy(
        update={
            "x": (x + w * anchor_x) / tl.width,
            "y": (y + h * anchor_y) / tl.height,
            "width": w / tl.width,
            "height": h / tl.height,
        }
    )
    updated = layer.model_copy(update={"transform": transform})
    return _replace_layers(tl, [updated if item.id == layer_id else item for item in tl.layers])


def replace_captions(tl: Timeline, words: list[Word]) -> Timeline:
    """Replace the caption words, keeping the timeline's caption style when it has one.

    Raises:
        ValueError: no words - an empty caption track has nothing to show.
    """
    if not words:
        raise ValueError("captions: no words parsed from the text")
    style = tl.captions.model_dump(exclude={"words"}) if tl.captions is not None else {}
    return tl.model_copy(update={"captions": Captions(words=words, **style)})


def set_grade(tl: Timeline, lut_path: str | None) -> Timeline:
    """Set (or clear, with ``None``) the LUT the render applies to the picture after encoding.

    The LUT is stored on the timeline itself, so the render path reads it and
    :func:`vicp.core.color_grade.apply_lut` grades the encoded video.

    Raises:
        ValueError: the LUT file does not exist.
    """
    if lut_path is not None and not Path(lut_path).is_file():
        raise ValueError(f"grade LUT not found: {lut_path}")
    return tl.model_copy(update={"grade": lut_path})


def derived_scenes(tl: Timeline, gap_s: float = 1.0) -> list[TimelineScene]:
    """Scene ranges of a timeline: the explicit ``tl.scenes`` when set, else layer activity.

    Layer intervals are merged while the gap between them is at most ``gap_s`` seconds, so every
    longer hole in the timeline starts a new scene. Intervals are clamped to ``[0, duration_f]``.
    """
    if tl.scenes:
        return list(tl.scenes)
    spans = sorted(
        (max(0, layer.start_f), min(tl.duration_f, layer.end_f))
        for layer in tl.layers
        if layer.start_f < tl.duration_f and layer.end_f > 0
    )
    threshold_f = max(0, round(gap_s * tl.fps))
    scenes: list[TimelineScene] = []
    for start_f, end_f in spans:
        if scenes and start_f - scenes[-1].end_f <= threshold_f:
            scenes[-1].end_f = max(scenes[-1].end_f, end_f)
        else:
            scenes.append(TimelineScene(start_f, end_f))
    return scenes


def scene_ranges(tl: Timeline) -> list[tuple[int, int]]:
    """``(start_f, end_f)`` pairs of :func:`derived_scenes`."""
    return [(scene.start_f, scene.end_f) for scene in derived_scenes(tl)]


def summary(tl: Timeline) -> dict[str, Any]:
    """Small structural summary for the editor UI."""
    return {
        "fps": tl.fps,
        "size": [tl.width, tl.height],
        "duration_f": tl.duration_f,
        "duration_s": round(tl.duration_s, 3),
        "scene_count": len(derived_scenes(tl)),
        "layers": [
            {"id": layer.id, "start_f": layer.start_f, "end_f": layer.end_f, "z": layer.z, "kind": layer.source.kind}
            for layer in tl.layers
        ],
        "audio": [
            {"asset": track.asset, "start_f": track.start_f, "role": track.role, "volume_db": track.volume_db}
            for track in tl.audio
        ],
    }
