"""Timeline edit operations (OpenFilm Edit/Cut #20): trim, split, reorder, disable, fades.

Pure functions over :class:`vicp.core.schemas.Timeline`; no I/O. Every function
returns a new Timeline so callers can keep undo history cheaply.
"""

from __future__ import annotations

from typing import Any

from vicp.core.schemas import AudioTrack, Layer, Timeline, TimelineScene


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


def append_audio(tl: Timeline, track: AudioTrack) -> Timeline:
    return tl.model_copy(update={"audio": [*tl.audio, track]})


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
