"""Timeline interchange export (OpenFilm): CMX3600 EDL and FCPXML for NLEs.

A :class:`~vicp.core.schemas.Timeline` is flattened into the two formats an
editor can import: a CMX3600 EDL (Final Cut Pro, Premiere Pro, DaVinci Resolve)
and an FCPXML 1.10 document (Final Cut Pro). Times are non-drop timecode at the
timeline's frame rate, and FCPXML times are exact rationals of a frame.
"""

from __future__ import annotations

import math
from xml.etree import ElementTree

from .schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

_NAME_MAX = 60


def _validated_fps(fps: float) -> float:
    """Return ``fps`` when it is a positive finite rate, else raise ``ValueError``."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be a positive finite number, got {fps!r}")
    return fps


def _nominal_fps(fps: float) -> int:
    """Integer rate used to count frames of ``fps`` (29.97 counts at 30, non-drop)."""
    return max(1, round(_validated_fps(fps)))


def _source_in(layer: Layer, fps: float) -> int:
    """First source frame a layer uses: a video's trim offset, otherwise 0."""
    if isinstance(layer.source, VideoSource):
        return round(layer.source.start_s * fps)
    return 0


def _source_duration(layer: Layer, fps: float) -> int:
    """Source frames a layer reads: its timeline length, capped by a video's out point."""
    duration_f = layer.end_f - layer.start_f
    if isinstance(layer.source, VideoSource):
        return round(layer.source.clamped_duration(duration_f / fps) * fps)
    return duration_f


def _source_out(layer: Layer, fps: float) -> int:
    """Exclusive source frame a layer ends on: its trim offset plus the capped duration."""
    return _source_in(layer, fps) + _source_duration(layer, fps)


def _clip_name(layer: Layer) -> str:
    """Short, NLE-friendly name of a layer's media: asset, text, or source kind."""
    source = layer.source
    if isinstance(source, VideoSource | ImageSource):
        return source.asset
    if isinstance(source, TextSource):
        text = " ".join(source.text.split())
        return text if len(text) <= _NAME_MAX else f"{text[:_NAME_MAX]}..."
    return source.kind


def _ordered(timeline: Timeline) -> list[Layer]:
    """Layers by start frame, then stacking order and id, so exports are deterministic."""
    return sorted(timeline.layers, key=lambda layer: (layer.start_f, layer.z, layer.id))


def timecode(frame: int, fps: float) -> str:
    """Format ``frame`` as non-drop ``HH:MM:SS:FF`` timecode at ``fps``.

    Fractional rates count at their rounded nominal rate (29.97 -> 30), which is
    what non-drop timecode does; hours do not wrap at 24. Negative frames are
    rejected.
    """
    if frame < 0:
        raise ValueError(f"frame must be >= 0, got {frame}")
    rate = _nominal_fps(fps)
    seconds, frames = divmod(frame, rate)
    minutes, secs = divmod(seconds, 60)
    hours, mins = divmod(minutes, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


def frames_to_rational(frame: int, fps: float) -> str:
    """Format ``frame`` as an FCPXML rational time such as ``"100/3000s"``.

    The denominator is the frame rate in hundredths, so one frame at 30 fps is
    exactly ``100/3000s``; zero is the canonical ``"0s"``. Negative frames are
    rejected.
    """
    if frame < 0:
        raise ValueError(f"frame must be >= 0, got {frame}")
    denominator = round(_validated_fps(fps) * 100)
    return "0s" if frame == 0 else f"{frame * 100}/{denominator}s"


def to_edl(timeline: Timeline, *, title: str = "vicp", reel: str = "AX") -> str:
    """Render ``timeline`` as a CMX3600 EDL string.

    One video event per layer, ordered by start frame, then ``z`` and id. Each
    event records the layer's range on the timeline, its source range (honouring
    a video source's trim offset), and a ``FROM CLIP NAME:`` comment. Layers can
    overlap on the timeline: they are emitted as separate events on one track,
    in timeline order. ``reel`` names the source reel (at most 8 characters);
    ``title`` is the EDL title line.
    """
    fps = timeline.fps
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    for index, layer in enumerate(_ordered(timeline), start=1):
        source_in = _source_in(layer, fps)
        source_out = _source_out(layer, fps)
        lines.append(
            f"{index:03d}  {reel[:8]:<8} V     C        "
            f"{timecode(source_in, fps)} {timecode(source_out, fps)} "
            f"{timecode(layer.start_f, fps)} {timecode(layer.end_f, fps)}"
        )
        lines.append(f"* FROM CLIP NAME: {_clip_name(layer)}")
    return "\n".join(lines) + "\n"


def to_fcpxml(timeline: Timeline, *, project_name: str = "vicp") -> str:
    """Render ``timeline`` as a minimal FCPXML 1.10 document.

    ``resources`` holds one video format plus one asset per layer; the
    ``library > event > project > sequence`` spine holds one ``asset-clip`` per
    layer with its absolute ``offset``, its source ``start`` and its
    ``duration``, all as rationals from :func:`frames_to_rational`. Layers are
    ordered like the EDL; overlapping layers keep their absolute offsets on a
    single flat spine.
    """
    fps = timeline.fps
    root = ElementTree.Element("fcpxml", {"version": "1.10"})
    resources = ElementTree.SubElement(root, "resources")
    ElementTree.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{timeline.height}p{fps}",
            "frameDuration": frames_to_rational(1, fps),
            "width": str(timeline.width),
            "height": str(timeline.height),
        },
    )
    layers = _ordered(timeline)
    refs: dict[str, str] = {}
    for index, layer in enumerate(layers):
        ref = f"r{index + 2}"
        refs[layer.id] = ref
        ElementTree.SubElement(
            resources,
            "asset",
            {
                "id": ref,
                "name": _clip_name(layer),
                "start": "0s",
                "duration": frames_to_rational(_source_out(layer, fps), fps),
                "hasVideo": "1",
                "format": "r1",
            },
        )
    event = ElementTree.SubElement(ElementTree.SubElement(root, "library"), "event", {"name": project_name})
    sequence = ElementTree.SubElement(
        ElementTree.SubElement(event, "project", {"name": project_name}),
        "sequence",
        {
            "format": "r1",
            "duration": frames_to_rational(timeline.duration_f, fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ElementTree.SubElement(sequence, "spine")
    for layer in layers:
        source_in = _source_in(layer, fps)
        ElementTree.SubElement(
            spine,
            "asset-clip",
            {
                "ref": refs[layer.id],
                "offset": frames_to_rational(layer.start_f, fps),
                "start": frames_to_rational(source_in, fps),
                "duration": frames_to_rational(layer.end_f - layer.start_f, fps),
                "name": _clip_name(layer),
            },
        )
    ElementTree.indent(root, space="  ")
    body = ElementTree.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{body}\n'


def validate_export(text: str) -> list[str]:
    """Return every problem with an export made by :func:`to_edl` or :func:`to_fcpxml`.

    Empty output is reported as such. A document containing ``<fcpxml`` is
    checked for the FCPXML 1.10 root version and the ``resources`` and
    ``sequence`` elements; anything else is checked as a CMX3600 EDL for its
    ``TITLE:`` and ``FCM:`` header lines. An empty list means no problem was
    found.
    """
    if not text.strip():
        return ["export is empty"]
    if "<fcpxml" in text:
        errors: list[str] = []
        if 'version="1.10"' not in text:
            errors.append('FCPXML is missing version="1.10"')
        for tag in ("resources", "sequence"):
            if f"<{tag}" not in text:
                errors.append(f"FCPXML is missing the <{tag}> element")
        return errors
    lines = [line.strip() for line in text.splitlines()]
    errors = []
    if not any(line.startswith("TITLE:") for line in lines):
        errors.append("EDL is missing the TITLE: header")
    if not any(line.startswith("FCM:") for line in lines):
        errors.append("EDL is missing the FCM: header")
    return errors
