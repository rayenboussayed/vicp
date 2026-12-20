"""NLE interchange import: map an OpenTimelineIO composition back to a vicp Timeline.

The inverse of :mod:`vicp.core.export_nle` for what OTIO can carry: media
clips, generator sources recorded in ``clip.metadata["vicp"]``, audio tracks,
sections (stack markers), transitions and timeline settings. What the export
flattens stays flattened: disabled layers arrived as gaps and cannot be
restored, and per-layer effects/keyframes are not reconstructed.

OpenTimelineIO is an optional extra (``vicp[nle]``) imported lazily, so
importing this module never requires it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from .engines.models import optional
from .schemas import (
    AudioTrack,
    Effect,
    ImageSource,
    Layer,
    Section,
    Source,
    Timeline,
    Transform,
    Transition,
    VideoSource,
)

_SOURCE = TypeAdapter(Source)
_STILL_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})


def _otio() -> Any:
    """Import OpenTimelineIO, naming the ``nle`` extra when it is missing."""
    return optional("opentimelineio", "nle")


def _seconds(time: Any) -> float:
    return round(float(time.to_seconds()), 6)


def _duration_f(item: Any, fps: int) -> int:
    return round(_seconds(item.source_range.duration) * fps) if item.source_range else 0


def _meta(item: Any) -> dict[str, Any]:
    """The item's ``vicp`` metadata block (empty when absent)."""
    return dict((getattr(item, "metadata", None) or {}).get("vicp", {}) or {})


def _media_name(clip: Any) -> str:
    """The media file's basename from the clip's external reference (empty when none)."""
    target = getattr(getattr(clip, "media_reference", None), "target_url", None) or ""
    return Path(target).name


def _layer_source(clip: Any) -> Source | None:
    """Recover a layer source: the generator metadata first, then the media reference."""
    meta = _meta(clip)
    if "source" in meta:
        return _SOURCE.validate_python(meta["source"])
    asset = _media_name(clip)
    if not asset:
        return None
    if Path(asset).suffix.lower() in _STILL_SUFFIXES:
        return ImageSource(asset=asset)
    start_s = _seconds(clip.source_range.start_time) if clip.source_range else 0.0
    duration_s = _seconds(clip.source_range.duration) if clip.source_range else 0.0
    video = meta.get("video", {}) or {}
    return VideoSource(
        asset=asset,
        start_s=start_s,
        end_s=round(start_s + duration_s, 6) if duration_s else None,
        speed=video.get("speed", 1.0),
        reverse=video.get("reverse", False),
        loop=video.get("loop", False),
        audio=video.get("audio", True),
        volume_db=video.get("volume_db", 0.0),
    )


def _first_clip(track: Any, fps: int) -> tuple[int, Any] | None:
    """First clip on a track and the frames of leading gap before it."""
    cursor_f = 0
    for child in track:
        if child.schema_name() == "Gap":
            cursor_f += _duration_f(child, fps)
        elif child.schema_name() == "Clip":
            return cursor_f, child
    return None


def _audio_track(clip: Any, asset: str, start_f: int, fps: int) -> AudioTrack:
    meta = _meta(clip)
    duration_f = _duration_f(clip, fps)
    return AudioTrack(
        asset=asset,
        start_f=start_f,
        role=meta.get("role", "sfx"),
        volume_db=meta.get("gain_db", 0.0),
        fade_in_s=meta.get("fade_in_s", 0.0),
        fade_out_s=meta.get("fade_out_s", 0.0),
        trim_start_s=_seconds(clip.source_range.start_time) if clip.source_range else 0.0,
        duration_s=round(duration_f / fps, 6) or None,
        loop=meta.get("loop", False),
        effects=[Effect.model_validate(effect) for effect in meta.get("effects", [])],
    )


def otio_to_timeline(composition: Any, fps: int | None = None) -> Timeline:
    """Convert an OTIO composition (Timeline or Stack) back to a vicp Timeline.

    One layer per video track (the track's first clip, positioned after its
    leading gap), one audio track per audio clip, sections from stack markers.
    """
    otio = _otio()
    if isinstance(composition, otio.schema.Timeline):
        stack = composition.tracks
        timeline_meta = _meta(composition)
        rate = composition.global_start_time.rate if composition.global_start_time else None
    else:
        stack = composition
        timeline_meta = _meta(composition)
        rate = None
    tl_fps = int(fps or timeline_meta.get("fps") or (round(float(rate)) if rate else 0) or 30)

    layers: list[Layer] = []
    audio: list[AudioTrack] = []
    for track_index, track in enumerate(stack):
        placed = _first_clip(track, tl_fps)
        if placed is None:
            continue
        start_f, clip = placed
        if track.kind == otio.schema.TrackKind.Audio:
            name = _media_name(clip)
            if name:
                audio.append(_audio_track(clip, name, start_f, tl_fps))
            continue
        source = _layer_source(clip)
        if source is None:
            continue
        track_meta = _meta(track)
        layers.append(
            Layer(
                id=str(track.name or clip.name or f"layer-{track_index}")[:64],
                start_f=start_f,
                end_f=start_f + max(1, _duration_f(clip, tl_fps)),
                z=int(track_meta.get("z", track_index)),
                source=source,
                transform=Transform.model_validate(track_meta.get("transform") or {}),
                blend=track_meta.get("blend", "normal"),
            )
        )

    ends = [layer.end_f for layer in layers]
    ends += [track.start_f + round((track.duration_s or 0.0) * tl_fps) for track in audio]
    duration_f = int(timeline_meta.get("duration_f") or max(ends, default=1) or 1)
    sections = [
        Section(
            name=str(marker.name or "section")[:64],
            start_f=round(_seconds(marker.marked_range.start_time) * tl_fps),
        )
        for marker in getattr(stack, "markers", []) or []
    ]
    return Timeline(
        fps=tl_fps,
        width=int(timeline_meta.get("width") or 1920),
        height=int(timeline_meta.get("height") or 1080),
        duration_f=duration_f,
        background=timeline_meta.get("background", "#101018"),
        layers=layers,
        transitions=[Transition.model_validate(transition) for transition in timeline_meta.get("transitions", [])],
        audio=audio,
        sections=sections,
    )


def import_otio_json(path: str | Path) -> Timeline:
    """Read an OTIO JSON file (``.otio``) into a vicp Timeline."""
    otio = _otio()
    return otio_to_timeline(otio.adapters.read_from_file(str(path), adapter_name="otio_json"))
