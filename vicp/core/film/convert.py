"""Convert a parsed OpenFilm ``Film`` into a vicp :class:`Timeline`.

Mapping: tracks become layer groups (``z`` = track index, later tracks on
top), clips become layers at frame times ``round(at * fps)`` for
``round(duration_on_film * fps)`` frames. ``video`` clips become
:class:`VideoSource` layers (fragment ``#t=in,out`` -> ``start_s``/``end_s``,
plus speed/reverse/muted/volume), ``img`` clips become ``ImageSource``
layers, ``audio`` clips become :class:`AudioTrack` entries and ``iframe``
clips carrying text become ``TextSource`` layers. Pixel placement
(``left``/``top``/``width``/``height``) becomes centre/size fractions of the
stage and ``rotate`` becomes the transform rotation. A hidden track or a
disabled clip disables its layers; a muted track/clip mutes its audio
(``volume_db = -60``, the schema's mute representation, and ``audio=False``
on video sources).

Conversion is total: unconvertible clips (unknown tags, iframe pages with
no text, missing/blank assets, malformed values) are skipped rather than
raising, so an odd film still yields a usable timeline. ``assets`` maps a
film ``src`` to the timeline asset name to use instead.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

from vicp.core.film.models import Clip, Film, Track
from vicp.core.schemas import AudioTrack, ImageSource, Layer, TextSource, Timeline, Transform, VideoSource


def _even(value: int) -> int:
    n = max(16, int(value))
    return n if n % 2 == 0 else n - 1


def _speed(value: float) -> float:
    return min(16.0, max(0.05, value)) if value > 0 else 1.0


def _volume_db(volume: float, muted: bool = False) -> float:
    if muted or volume <= 0:
        return -60.0
    return max(-60.0, min(24.0, 20.0 * math.log10(volume)))


def _asset_ref(src: str, assets: Mapping[str, str] | None) -> str | None:
    asset = (assets.get(src, src) if assets is not None else src).strip()
    if len(asset) > 200:  # AssetRef cap; fall back to the file name
        asset = asset.rsplit("/", 1)[-1][:200]
    return asset or None


def _unique_id(raw: str, used: set[str], fallback: str) -> str:
    candidate = raw.strip()[:64] or fallback
    stem, n = candidate, 2
    while candidate in used:
        suffix = f"_{n}"
        candidate = f"{stem[: 64 - len(suffix)]}{suffix}"
        n += 1
    used.add(candidate)
    return candidate


def _clip_text(clip: Clip) -> str | None:
    # Programmatic clips may carry a dynamic ``text`` attr; parsed films keep
    # their text in the title attr (see film/writer.py).
    value = getattr(clip, "text", None)
    if isinstance(value, str) and value.strip():
        return value
    if clip.title and clip.title.strip():
        return clip.title
    return None


def _clip_seconds(clip: Clip, track: Track) -> float:
    """Seconds the clip occupies on the film; fragment-less clips fill their track."""
    if clip.dur is not None and clip.dur > 0:
        return clip.dur
    base = clip.fragment.duration()
    if base is not None:
        return base / _speed(clip.speed)
    remaining = track.total_duration() - clip.at
    return remaining if remaining > 0 else 1.0


def _transform(clip: Clip, stage_w: int, stage_h: int) -> Transform:
    width_frac = clip.width / stage_w if clip.width and clip.width > 0 else None
    height_frac = clip.height / stage_h if clip.height and clip.height > 0 else None
    x = (clip.left + (clip.width or 0.0) / 2) / stage_w if clip.left is not None else 0.5
    y = (clip.top + (clip.height or 0.0) / 2) / stage_h if clip.top is not None else 0.5
    return Transform(x=x, y=y, width=width_frac, height=height_frac, rotation=clip.rotate or 0.0)


def film_to_timeline(film: Film, assets: Mapping[str, str] | None = None, fps: int = 30) -> Timeline:
    """Build a Timeline from a parsed film; never raises on odd clips."""
    fps = max(1, min(120, int(fps)))
    stage_w, stage_h = film.stage_size
    stage_w, stage_h = max(1, stage_w), max(1, stage_h)
    layers: list[Layer] = []
    audio_tracks: list[AudioTrack] = []
    used_ids: set[str] = set()
    duration_f = 1
    for track_idx, track in enumerate(film.tracks):
        for clip_idx, clip in enumerate(track.clips):
            try:
                start_f = max(0, round(clip.at * fps))
                end_f = start_f + max(1, round(_clip_seconds(clip, track) * fps))
                enabled = not track.hidden and not clip.disabled
                muted = clip.muted or track.muted
                layer_id = _unique_id(clip.clip_id, used_ids, f"clip{track_idx}_{clip_idx}")
                transform = _transform(clip, stage_w, stage_h)
                asset = _asset_ref(clip.src, assets)
                if clip.tag == "audio":
                    if asset is None:
                        continue
                    # Disabled/hidden audio clips stay silent (no track); the
                    # clip still occupies timeline time via duration_f below.
                    if enabled:
                        audio_tracks.append(
                            AudioTrack(
                                asset=asset,
                                start_f=start_f,
                                volume_db=_volume_db(clip.volume, muted),
                                trim_start_s=max(0.0, clip.fragment.start or 0.0),
                                duration_s=max(_clip_seconds(clip, track), 1.0 / fps),
                            )
                        )
                elif clip.tag == "video":
                    if asset is None:
                        continue
                    start_s = max(0.0, clip.fragment.start or 0.0)
                    end_raw = clip.fragment.end
                    layers.append(
                        Layer(
                            id=layer_id,
                            start_f=start_f,
                            end_f=end_f,
                            z=track_idx,
                            enabled=enabled,
                            transform=transform,
                            source=VideoSource(
                                asset=asset,
                                start_s=start_s,
                                end_s=end_raw if end_raw is not None and end_raw > start_s else None,
                                speed=_speed(clip.speed),
                                reverse=bool(clip.reverse),
                                loop=bool(clip.loop),
                                audio=not muted,
                                volume_db=_volume_db(clip.volume, muted),
                            ),
                        )
                    )
                elif clip.tag == "img":
                    if asset is None:
                        continue
                    layers.append(
                        Layer(
                            id=layer_id,
                            start_f=start_f,
                            end_f=end_f,
                            z=track_idx,
                            enabled=enabled,
                            transform=transform,
                            source=ImageSource(asset=asset),
                        )
                    )
                elif clip.tag == "iframe":
                    text = _clip_text(clip)
                    if text is None:
                        continue
                    layers.append(
                        Layer(
                            id=layer_id,
                            start_f=start_f,
                            end_f=end_f,
                            z=track_idx,
                            enabled=enabled,
                            transform=transform,
                            source=TextSource(text=text[:2000]),
                        )
                    )
                else:
                    continue
                duration_f = max(duration_f, end_f)
            except Exception as exc:  # a single bad clip must not abort the conversion
                logging.getLogger(__name__).debug("skipping unconvertible film clip: %s", exc)
                continue
    return Timeline(
        fps=fps,
        width=_even(stage_w),
        height=_even(stage_h),
        duration_f=duration_f,
        layers=layers,
        audio=audio_tracks,
    )
