"""Serialize a vicp :class:`Timeline` back to film.html (OpenFilm subset).

One ``<section>`` holds every representable layer, in a deterministic
order (``z``, start frame, id; audio tracks by start frame and asset):
``video`` layers get ``#t=in,out`` fragments from their source range,
``img`` layers a ``#t=0,duration`` fragment, text layers an ``iframe``
whose ``title`` carries the text, and audio tracks ``<audio>`` elements
with ``volume``. Every clip also carries ``dur`` - its explicit on-film
layer duration in seconds - so durations the fragment cannot express
(looping/frozen video longer than its source range, text at any length)
survive a film round trip. Placement is emitted as unitless pixel values
in the inline style (the parser reads plain numbers there).
Colour/gradient/shape/particle/lottie layers and audio-track roles have
no film representation and are skipped (each skipped layer leaves a
``<!-- vicp: skipped ... -->`` comment); ``z`` collapses into the single
track on the way back, and a muted video's ``volume_db`` is dropped
(the film format has only the muted flag for it).
"""

from __future__ import annotations

from html import escape

from vicp.core.schemas import AudioTrack, ImageSource, Layer, TextSource, Timeline, VideoSource


def _num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _time(value: float) -> str:
    return f"{value:.3f}"


def _linear(volume_db: float) -> float:
    return 10 ** (volume_db / 20)


def _style(layer: Layer, tl: Timeline) -> str:
    tr = layer.transform
    width_px = tr.width * tl.width if tr.width else None
    height_px = tr.height * tl.height if tr.height else None
    left = tr.x * tl.width - (tr.anchor[0] * width_px if width_px else 0.0)
    top = tr.y * tl.height - (tr.anchor[1] * height_px if height_px else 0.0)
    parts = [f"left:{_num(left)}", f"top:{_num(top)}"]
    if width_px is not None:
        parts.append(f"width:{_num(width_px)}")
    if height_px is not None:
        parts.append(f"height:{_num(height_px)}")
    if tr.rotation:
        parts.append(f"rotate:{_num(tr.rotation)}")
    return "; ".join(parts)


def _attrs(pairs: list[tuple[str, str]]) -> str:
    return "".join(f' {key}="{escape(value, quote=True)}"' for key, value in pairs)


def _video_tag(layer: Layer, src: VideoSource, tl: Timeline) -> str:
    dur_s = (layer.end_f - layer.start_f) / tl.fps
    out_s = src.end_s if src.end_s is not None else src.start_s + dur_s * src.speed
    pairs = [
        ("id", layer.id),
        ("src", f"{src.asset}#t={_time(src.start_s)},{_time(out_s)}"),
        ("at", _time(layer.start_f / tl.fps)),
        ("dur", _time(dur_s)),
        ("style", _style(layer, tl)),
    ]
    if src.speed != 1:
        pairs.append(("speed", _num(src.speed)))
    if src.reverse:
        pairs.append(("reverse", "1"))
    if src.loop:
        pairs.append(("loop", "1"))
    if not src.audio:
        pairs.append(("muted", ""))
    elif src.volume_db:
        pairs.append(("volume", _num(_linear(src.volume_db))))
    if not layer.enabled:
        pairs.append(("disabled", ""))
    return f"<video{_attrs(pairs)}></video>"


def _image_tag(layer: Layer, src: ImageSource, tl: Timeline) -> str:
    dur_s = (layer.end_f - layer.start_f) / tl.fps
    pairs = [
        ("id", layer.id),
        ("src", f"{src.asset}#t=0.000,{_time(dur_s)}"),
        ("at", _time(layer.start_f / tl.fps)),
        ("dur", _time(dur_s)),
        ("style", _style(layer, tl)),
    ]
    if not layer.enabled:
        pairs.append(("disabled", ""))
    return f"<img{_attrs(pairs)}>"


def _text_tag(layer: Layer, src: TextSource, tl: Timeline) -> str:
    pairs = [
        ("id", layer.id),
        ("src", ""),
        ("at", _time(layer.start_f / tl.fps)),
        ("dur", _time((layer.end_f - layer.start_f) / tl.fps)),
        ("style", _style(layer, tl)),
        ("title", src.text),
    ]
    if not layer.enabled:
        pairs.append(("disabled", ""))
    return f"<iframe{_attrs(pairs)}></iframe>"


def _audio_tag(track: AudioTrack, index: int, tl: Timeline) -> str:
    start_s = track.start_f / tl.fps
    span_s = track.duration_s if track.duration_s is not None else max(tl.duration_s - start_s, 0.0)
    end_s = track.trim_start_s + span_s
    pairs = [
        ("id", f"audio{index}"),
        ("src", f"{track.asset}#t={_time(track.trim_start_s)},{_time(end_s)}"),
        ("at", _time(start_s)),
        ("dur", _time(span_s)),
    ]
    if track.volume_db:
        pairs.append(("volume", _num(_linear(track.volume_db))))
    if track.volume_db <= -60:
        pairs.append(("muted", ""))
    return f"<audio{_attrs(pairs)}></audio>"


def timeline_to_film(tl: Timeline) -> str:
    """Serialize ``tl`` to deterministic film.html text."""
    lines = [
        "<!doctype html>",
        "<html><head>",
        '<meta charset="utf-8">',
        f'<meta name="viewport" content="width={tl.width}, height={tl.height}">',
        "<style></style></head><body>",
        "<section>",
    ]
    for layer in sorted(tl.layers, key=lambda item: (item.z, item.start_f, item.id)):
        src = layer.source
        if isinstance(src, VideoSource):
            lines.append("  " + _video_tag(layer, src, tl))
        elif isinstance(src, ImageSource):
            lines.append("  " + _image_tag(layer, src, tl))
        elif isinstance(src, TextSource):
            lines.append("  " + _text_tag(layer, src, tl))
        else:
            # No film representation: leave a trace so the drop is visible in the
            # file (the parser ignores comments, so round trips are unaffected).
            safe_id = layer.id.replace("--", "-")
            lines.append(f"  <!-- vicp: skipped {src.kind} layer {safe_id} -->")
    for index, track in enumerate(sorted(tl.audio, key=lambda item: (item.start_f, item.asset))):
        lines.append("  " + _audio_tag(track, index, tl))
    lines.extend(["</section>", "</body></html>"])
    return "\n".join(lines) + "\n"
