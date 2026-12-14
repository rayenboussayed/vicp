"""NLE interchange export: map a vicp Timeline onto OpenTimelineIO for FCP7 XML.

Premiere Pro and DaVinci Resolve both import FCP7 XML (xmeml), so the timeline
is converted to an OpenTimelineIO (OTIO) composition here and serialized with
the FCP7 adapter (``fcp_xml``) from OpenTimelineIO-Plugins. Conversion is a pure
mapping (:func:`timeline_to_otio`); serialization is a thin wrapper around it.

Lossy aspects, by design (an NLE round-trip cannot represent vicp concepts):

* Generator layers (text, shape, gradient, particles, solid color) have no
  media file, so they become media-less OTIO clips whose full generator
  parameters survive only in ``clip.metadata["vicp"]`` (visible in OTIO JSON,
  dropped by the FCP7 adapter). They do not re-render in the NLE.
* Motion, keyframes, idle animation, blends and per-layer effects are recorded
  in clip metadata only; OTIO adapters drop effects, so FCP7 XML carries none.
* Disabled layers (``enabled=False``) become gaps of the same duration so
  timing on that track is preserved; the original clip is not referenced.
* Audio gain, fades, trim, loop and effects are kept in clip metadata; the
  FCP7 adapter emits trimmed clips but no gain automation or effects.
* Transitions are recorded in timeline metadata only (no OTIO transition is
  emitted): FCP7 XML has no direct equivalent for vicp's frame-centred
  transition model.
* No EDL export: OTIO's ``cmx_3600`` adapter supports a single video track
  only (it raises ``NotSupportedError`` otherwise), and flattening vicp's
  overlapping layers into one sequential track would misrepresent the edit.
  FCP7 XML above is the interchange path.

OpenTimelineIO is an optional extra (``vicp[nle]``) imported lazily inside the
functions, so importing this module never requires it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .engines.models import optional
from .schemas import AudioTrack, ImageSource, Layer, Timeline, VideoSource

if TYPE_CHECKING:
    import opentimelineio


def _otio() -> Any:
    """Import OpenTimelineIO, naming the ``nle`` extra when it is missing."""
    return optional("opentimelineio", "nle")


def _media_url(media_dir: Path, asset: str) -> str:
    """Absolute file URL for ``asset`` under ``media_dir`` (Premiere/DaVinci need absolute paths)."""
    return (media_dir / asset).resolve().as_uri()


def _time(otio: Any, frames: int, fps: int) -> Any:
    return otio.opentime.RationalTime(int(frames), fps)


def _range(otio: Any, start_f: int, duration_f: int, fps: int) -> Any:
    return otio.opentime.TimeRange(_time(otio, start_f, fps), _time(otio, duration_f, fps))


def _gap(otio: Any, name: str, duration_f: int, fps: int) -> Any:
    """A gap item spanning ``duration_f`` frames (callers skip zero durations)."""
    return otio.schema.Gap(name=name, source_range=_range(otio, 0, duration_f, fps))


def _layer_metadata(layer: Layer) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "source_kind": layer.source.kind,
        "layer_id": layer.id,
        "z": layer.z,
        "transform": layer.transform.model_dump(mode="json"),
    }
    if layer.effects:
        meta["effects"] = [effect.model_dump(mode="json") for effect in layer.effects]
    if layer.blend != "normal":
        meta["blend"] = layer.blend
    return meta


def _layer_clip(otio: Any, layer: Layer, fps: int, media_dir: Path) -> Any:
    """Map one enabled layer to an OTIO clip (media-less for generator sources)."""
    duration_f = layer.end_f - layer.start_f
    meta = _layer_metadata(layer)
    source = layer.source
    media_reference: Any = None
    if isinstance(source, ImageSource):
        # A still lasts exactly its layer length; Premiere shows it as a still clip.
        media_reference = otio.schema.ExternalReference(
            target_url=_media_url(media_dir, source.asset),
            available_range=_range(otio, 0, duration_f, fps),
        )
        source_range = _range(otio, 0, duration_f, fps)
    elif isinstance(source, VideoSource):
        start_f = round(source.start_s * fps)
        # available_range spans the file from 0 to the end of the used window (adapters
        # derive the clip in/out points from source_range relative to it); without
        # end_s the known-good window end is the layer end within the source.
        end_f = round(source.end_s * fps) if source.end_s is not None else start_f + duration_f
        media_reference = otio.schema.ExternalReference(
            target_url=_media_url(media_dir, source.asset),
            available_range=_range(otio, 0, end_f, fps),
        )
        # The clip always occupies exactly the layer span on the timeline; speed,
        # reverse and loop are metadata-only (adapters drop time-warp effects).
        source_range = _range(otio, start_f, duration_f, fps)
        meta["video"] = {
            "speed": source.speed,
            "reverse": source.reverse,
            "loop": source.loop,
            "audio": source.audio,
            "volume_db": source.volume_db,
        }
    else:
        # Generator (text/shape/gradient/particles/color): no media file exists, so the
        # clip carries no reference and the parameters live only in metadata.
        source_range = _range(otio, 0, duration_f, fps)
        meta["source"] = source.model_dump(mode="json")
    clip = otio.schema.Clip(name=layer.id, media_reference=media_reference, source_range=source_range)
    clip.metadata["vicp"] = meta
    return clip


def _layer_track(otio: Any, layer: Layer, tl: Timeline, media_dir: Path) -> Any:
    """One video track per layer, padded with gaps so the layer starts at its frame."""
    fps = tl.fps
    duration_f = layer.end_f - layer.start_f
    children: list[Any] = []
    if layer.start_f > 0:
        children.append(_gap(otio, f"{layer.id}-pre", layer.start_f, fps))
    if layer.enabled:
        children.append(_layer_clip(otio, layer, fps, media_dir))
    else:
        # Disabled layers keep their timing slot as a gap (see module docstring).
        gap = _gap(otio, layer.id, duration_f, fps)
        gap.metadata["vicp"] = {"layer_id": layer.id, "enabled": False, "source_kind": layer.source.kind}
        children.append(gap)
    trailing_f = tl.duration_f - layer.end_f
    if trailing_f > 0:
        children.append(_gap(otio, f"{layer.id}-post", trailing_f, fps))
    track = otio.schema.Track(name=layer.id, kind=otio.schema.TrackKind.Video, children=children)
    track.metadata["vicp"] = {"z": layer.z, "enabled": layer.enabled}
    return track


def _audio_track(otio: Any, audio: AudioTrack, index: int, tl: Timeline, media_dir: Path) -> Any:
    """One audio track per AudioTrack, padded with gaps to its start frame."""
    fps = tl.fps
    if audio.duration_s is not None:
        clip_f = max(1, round(audio.duration_s * fps))
    else:
        # Length unknown without probing the asset: play from the start frame to the
        # end of the timeline (the common music/voice-underlay case).
        clip_f = max(1, tl.duration_f - audio.start_f)
    trim_f = round(audio.trim_start_s * fps)
    media_reference = otio.schema.ExternalReference(
        target_url=_media_url(media_dir, audio.asset),
        available_range=_range(otio, 0, trim_f + clip_f, fps),
    )
    clip = otio.schema.Clip(
        name=Path(audio.asset).name,
        media_reference=media_reference,
        source_range=_range(otio, trim_f, clip_f, fps),
    )
    # Gain/fades/loop/effects have no FCP7/EDL representation; keep them in metadata
    # so an OTIO JSON round-trip (or a human reader) still sees the mix intent.
    clip.metadata["vicp"] = {
        "role": audio.role,
        "gain_db": audio.volume_db,
        "fade_in_s": audio.fade_in_s,
        "fade_out_s": audio.fade_out_s,
        "trim_start_s": audio.trim_start_s,
        "duration_s": audio.duration_s,
        "loop": audio.loop,
        "effects": [effect.model_dump(mode="json") for effect in audio.effects],
    }
    children: list[Any] = []
    if audio.start_f > 0:
        children.append(_gap(otio, f"audio-{index}-pre", audio.start_f, fps))
    children.append(clip)
    trailing_f = tl.duration_f - (audio.start_f + clip_f)
    if trailing_f > 0:
        children.append(_gap(otio, f"audio-{index}-post", trailing_f, fps))
    return otio.schema.Track(name=f"audio-{index}-{audio.role}", kind=otio.schema.TrackKind.Audio, children=children)


def timeline_to_otio(tl: Timeline, media_dir: str | Path = ".") -> opentimelineio.core.Composition:
    """Convert a vicp timeline to an OpenTimelineIO composition (pure mapping).

    One video track per layer in ascending ``z`` order (later tracks stack on
    top), then one audio track per ``AudioTrack``. Every track is padded with
    gaps so its single clip sits at the layer's start frame and each track's
    duration matches the timeline duration (layers extending past the timeline
    end simply run long). Media clips reference ``media_dir / asset`` as an
    absolute file URL; see the module docstring for the lossy mappings.
    """
    otio = _otio()
    base = Path(media_dir)
    layers = sorted(tl.layers, key=lambda layer: layer.z)
    tracks: list[Any] = [_layer_track(otio, layer, tl, base) for layer in layers]
    tracks.extend(_audio_track(otio, audio, index, tl, base) for index, audio in enumerate(tl.audio))
    timeline = otio.schema.Timeline(name="vicp", global_start_time=_time(otio, 0, tl.fps))
    # Assign the stack after construction: passing it to Timeline(tracks=...) would
    # try to re-parent tracks that already belong to the stack.
    timeline.tracks = otio.schema.Stack(name="vicp", children=tracks)
    # Scene sections become markers on the top stack (OTIO has no timeline-level
    # markers), so the editor shows the same parts.
    for index, section in enumerate(tl.sections):
        following = tl.sections[index + 1].start_f if index + 1 < len(tl.sections) else tl.duration_f
        timeline.tracks.markers.append(
            otio.schema.Marker(
                name=section.name,
                marked_range=_range(otio, section.start_f, max(1, following - section.start_f), tl.fps),
                color="RED",
            )
        )
    timeline.metadata["vicp"] = {
        "fps": tl.fps,
        "width": tl.width,
        "height": tl.height,
        "duration_f": tl.duration_f,
        "background": tl.background,
        "transitions": [transition.model_dump(mode="json") for transition in tl.transitions],
        "sections": [section.model_dump(mode="json") for section in tl.sections],
    }
    return cast("opentimelineio.core.Composition", timeline)


def _load_fcp7_adapter(otio: Any) -> None:
    """Ensure the FCP7 XML adapter is available (provided by the ``nle`` extra's plugin package).

    The plugin registers the adapter under the name ``fcp_xml`` (its module is
    ``otio_fcp_adapter``); OTIO discovers it from the plugin manifest on import.
    """
    optional("otio_fcp_adapter", "nle")
    try:
        otio.adapters.from_name("fcp_xml")
    except Exception as exc:
        raise RuntimeError(
            "the FCP7 XML OpenTimelineIO adapter ('fcp_xml') is not registered: pip install 'vicp[nle]'"
        ) from exc


def export_otio_json(tl: Timeline, out_path: str | Path, media_dir: str | Path = ".") -> Path:
    """Write ``tl`` as OTIO JSON (``.otio``), which Resolve and Premiere also import.

    Unlike FCP7 XML this keeps every vicp metadata field (generator parameters,
    effect lists, audio mix intent), so it is the lossless interchange format.
    It is the closest writable neighbour of Resolve's binary ``.drt`` project
    format, which has no library support.
    """
    otio = _otio()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(timeline_to_otio(tl, media_dir), str(out), adapter_name="otio_json")
    return out


def export_fcp7_xml(tl: Timeline, out_path: str | Path, media_dir: str | Path = ".") -> Path:
    """Write ``tl`` as FCP7 XML (xmeml) that Premiere and DaVinci Resolve import."""
    otio = _otio()
    _load_fcp7_adapter(otio)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(timeline_to_otio(tl, media_dir), str(out), adapter_name="fcp_xml")
    return out
