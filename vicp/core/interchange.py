"""Timeline interchange (OpenFilm): CMX3600 EDL and FCPXML in and out of NLEs.

A :class:`~vicp.core.schemas.Timeline` is flattened into the two formats an
editor can import: a CMX3600 EDL (Final Cut Pro, Premiere Pro, DaVinci Resolve)
and an FCPXML 1.10 document (Final Cut Pro), and both formats are parsed back
into a Timeline. Times are non-drop timecode at the timeline's frame rate, and
FCPXML times are exact rationals of a frame.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from xml.etree import ElementTree

from .schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

_NAME_MAX = 60
_ID_MAX = 64
_ASSET_MAX = 200
_CLIP_PREFIX = "* FROM CLIP NAME:"
_EDL_TIMECODE = re.compile(r"(\d{2}):(\d{2}):(\d{2}):(\d{2})")
_RATIONAL_TIME = re.compile(r"([+-]?\d+(?:\.\d+)?)(?:/(\d+))?s")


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


def _timeline_rate(fps: float) -> int:
    """Integer Timeline rate of ``fps`` (1..120); fractional rates round (29.97 -> 30)."""
    rate = max(1, round(_validated_fps(fps)))
    if rate > 120:
        raise ValueError(f"fps must round to a rate in 1..120, got {fps!r}")
    return rate


def _validated_size(width: int, height: int, what: str) -> None:
    """Raise ``ValueError`` unless ``width`` x ``height`` fits an even 16..7680 Timeline."""
    if width < 16 or height < 16 or width > 7680 or height > 7680 or width % 2 or height % 2:
        raise ValueError(f"{what} size must be even and within 16..7680, got {width}x{height}")


def _truncated(value: str, limit: int) -> str:
    """``value`` stripped and cut to ``limit`` characters (NLE names can be long)."""
    return value.strip()[:limit]


def _unique_id(base: str, used: set[str]) -> str:
    """A Layer id from ``base``, made unique against ``used`` with a ``-2``, ``-3``... suffix."""
    candidate = _truncated(base, _ID_MAX)
    index = 2
    while candidate in used:
        suffix = f"-{index}"
        candidate = f"{_truncated(base, _ID_MAX - len(suffix))}{suffix}"
        index += 1
    used.add(candidate)
    return candidate


def _timecode_frames(match: re.Match[str], rate: int) -> int:
    """Frames of a non-drop ``HH:MM:SS:FF`` timecode matched at ``rate``."""
    parts = [int(part) for part in match.groups()]
    hours, minutes, seconds, frames = parts
    if minutes >= 60 or seconds >= 60 or frames >= rate:
        raise ValueError(f"invalid timecode {match.group(0)!r} at {rate} fps")
    return ((hours * 60 + minutes) * 60 + seconds) * rate + frames


@dataclass
class _EdlEvent:
    """One CMX3600 event, in frames, before it becomes a Layer."""

    reel: str
    source_in: int
    source_out: int
    record_in: int
    record_out: int
    clip_name: str | None = None


def from_edl(text: str, *, fps: float = 30.0, width: int = 1920, height: int = 1080) -> Timeline:
    """Parse a CMX3600 EDL into a Timeline of video layers.

    Reads the ``TITLE:`` and ``FCM:`` headers and every event line (``001  AX  V
    C  <src in> <src out> <rec in> <rec out>``); a ``* FROM CLIP NAME:`` comment
    names the event before it. Each event becomes a Layer spanning its record
    in/out, with a :class:`~vicp.core.schemas.VideoSource` named by the clip
    name (or the reel) and trimmed to its source in/out points. Timecode is
    non-drop, counted at the rounded ``fps``; the Timeline lasts until the last
    record out (one frame when there are no events).

    Raises:
        ValueError: the text is empty, lacks a ``TITLE:`` or ``FCM:`` header,
            or holds an event with bad timecode or an inverted range.
    """
    rate = _timeline_rate(fps)
    _validated_size(width, height, "timeline")
    if not text.strip():
        raise ValueError("EDL is empty")
    lines = text.splitlines()
    headers = [line.strip().upper() for line in lines]
    if not any(line.startswith("TITLE:") for line in headers):
        raise ValueError("EDL is missing the TITLE: header")
    if not any(line.startswith("FCM:") for line in headers):
        raise ValueError("EDL is missing the FCM: header")
    events: list[_EdlEvent] = []
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("*"):
            if events and line.upper().startswith(_CLIP_PREFIX):
                events[-1].clip_name = line[len(_CLIP_PREFIX) :].strip()
            continue
        tokens = line.split()
        if not tokens[0].isdigit():
            continue
        matches = list(_EDL_TIMECODE.finditer(line))
        if len(matches) != 4:
            raise ValueError(f"EDL line {number}: an event needs 4 timecodes, got {line!r}")
        reel = tokens[1]
        source_in, source_out, record_in, record_out = (_timecode_frames(match, rate) for match in matches)
        if record_out <= record_in:
            raise ValueError(f"EDL line {number}: record out must be after record in")
        if source_out < source_in:
            raise ValueError(f"EDL line {number}: source out must not precede source in")
        events.append(_EdlEvent(reel, source_in, source_out, record_in, record_out))
    layers: list[Layer] = []
    used: set[str] = set()
    for event in events:
        name = event.clip_name or event.reel
        asset = _truncated(name, _ASSET_MAX)
        source = VideoSource(
            asset=asset,
            start_s=event.source_in / rate,
            end_s=event.source_out / rate if event.source_out > event.source_in else None,
        )
        layers.append(Layer(id=_unique_id(name, used), start_f=event.record_in, end_f=event.record_out, source=source))
    duration = max((layer.end_f for layer in layers), default=1)
    return Timeline(fps=rate, width=width, height=height, duration_f=duration, layers=layers)


def _rational_seconds(value: str, what: str) -> float:
    """Seconds of an FCPXML rational time such as ``"100/3000s"`` or ``"2s"``."""
    match = _RATIONAL_TIME.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"FCPXML {what} is not a rational time: {value!r}")
    denominator = 1 if match.group(2) is None else int(match.group(2))
    if denominator == 0:
        raise ValueError(f"FCPXML {what} has a zero denominator: {value!r}")
    return float(match.group(1)) / denominator


def _int_attribute(element: ElementTree.Element, name: str, default: int) -> int:
    """Integer attribute ``name`` of ``element``, or ``default`` when absent."""
    raw = element.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"FCPXML format {name} is not an integer: {raw!r}") from exc


def from_fcpxml(text: str) -> Timeline:
    """Parse an FCPXML 1.x document into a Timeline of video layers.

    The sequence's ``format`` supplies the frame rate (from ``frameDuration``)
    and the frame size; the sequence ``duration`` sets the timeline length.
    Every ``asset-clip`` on the spine becomes a Layer: ``offset`` is its start,
    ``duration`` its length and ``start`` the in-point of its VideoSource,
    whose asset is the ``resources`` entry its ``ref`` points to (a media path
    when the asset has a ``media-rep``, else its name). The layer id is the
    clip's ``name``. An empty but valid document yields a layerless Timeline.

    Raises:
        ValueError: the text is not well-formed FCPXML 1.x, or lacks a
            resources, format or sequence element, a valid time, or a clip
            with a positive duration.
    """
    if "<!ENTITY" in text:
        raise ValueError("FCPXML must not declare XML entities")
    try:
        # S314: ElementTree resolves no external entities, and ENTITY declarations are rejected above.
        root = ElementTree.fromstring(text)  # noqa: S314
    except ElementTree.ParseError as exc:
        raise ValueError(f"FCPXML is not well-formed XML: {exc}") from exc
    if root.tag != "fcpxml":
        raise ValueError(f"FCPXML root element must be <fcpxml>, got <{root.tag}>")
    version = root.get("version", "")
    if not version.startswith("1."):
        raise ValueError(f"FCPXML version must be 1.x, got {version!r}")
    resources = root.find("resources")
    if resources is None:
        raise ValueError("FCPXML is missing the <resources> element")
    sequence = root.find(".//sequence")
    if sequence is None:
        raise ValueError("FCPXML is missing a <sequence> element")
    formats: dict[str, ElementTree.Element] = {}
    for element in resources.findall("format"):
        format_id = element.get("id")
        if format_id is not None:
            formats[format_id] = element
    sequence_format = sequence.get("format")
    format_element = formats.get(sequence_format) if sequence_format is not None else None
    if format_element is None and formats:
        format_element = next(iter(formats.values()))
    if format_element is None:
        raise ValueError("FCPXML is missing a <format> element for the sequence")
    frame_duration = format_element.get("frameDuration")
    if frame_duration is None:
        raise ValueError("FCPXML <format> is missing frameDuration")
    frame_seconds = _rational_seconds(frame_duration, "frameDuration")
    if frame_seconds <= 0:
        raise ValueError(f"FCPXML frameDuration must be positive, got {frame_duration!r}")
    rate = round(1 / frame_seconds)
    if not 1 <= rate <= 120:
        raise ValueError(f"FCPXML frameDuration {frame_duration!r} implies {1 / frame_seconds:g} fps, outside 1..120")
    width = _int_attribute(format_element, "width", 1920)
    height = _int_attribute(format_element, "height", 1080)
    _validated_size(width, height, "FCPXML format")
    duration = sequence.get("duration")
    duration_f = 0 if duration is None else round(_rational_seconds(duration, "sequence duration") * rate)
    if duration_f < 0:
        raise ValueError(f"FCPXML sequence duration must not be negative, got {duration!r}")
    assets: dict[str, str] = {}
    for asset_element in resources.findall("asset"):
        ref = asset_element.get("id")
        if ref is None:
            continue
        media = asset_element.find("media-rep")
        path = media.get("src") if media is not None else None
        assets[ref] = _truncated(path or asset_element.get("name") or ref, _ASSET_MAX)
    spine = sequence.find("spine")
    if spine is None:
        raise ValueError("FCPXML <sequence> is missing a <spine> element")
    layers: list[Layer] = []
    used: set[str] = set()
    for index, clip in enumerate(spine.iter("asset-clip"), start=1):
        label = f"asset-clip {index}"
        offset = _rational_seconds(clip.get("offset", "0s"), f"{label} offset")
        start = _rational_seconds(clip.get("start", "0s"), f"{label} start")
        clip_duration = clip.get("duration")
        if clip_duration is None:
            raise ValueError(f"FCPXML {label} is missing duration")
        length = _rational_seconds(clip_duration, f"{label} duration")
        if offset < 0:
            raise ValueError(f"FCPXML {label} offset must not be negative")
        if start < 0:
            raise ValueError(f"FCPXML {label} start must not be negative")
        start_f = round(offset * rate)
        end_f = start_f + round(length * rate)
        if end_f <= start_f:
            raise ValueError(f"FCPXML {label} duration must be at least one frame")
        ref = clip.get("ref")
        asset = assets.get(ref) if ref is not None else None
        name = clip.get("name") or asset or ref or f"clip{index}"
        layers.append(
            Layer(
                id=_unique_id(name, used),
                start_f=start_f,
                end_f=end_f,
                source=VideoSource(asset=asset or _truncated(name, _ASSET_MAX), start_s=start, end_s=start + length),
            )
        )
    max_end = max((layer.end_f for layer in layers), default=0)
    return Timeline(
        fps=rate,
        width=width,
        height=height,
        duration_f=max(1, duration_f, max_end),
        layers=layers,
    )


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
