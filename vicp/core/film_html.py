"""film.html import/export (OpenFilm #1): portable edit format.

A film.html is a self-contained HTML document with a viewport stage, tracks as
``<section>`` elements, clips as ``<iframe>/<video>/<img>/<audio>``, CSS for
placement/look, and an ``overrides`` JSON block for hand edits. This module
provides a minimal parser (reusing film/parser.py) and a renderer that emits a
film.html from a Timeline.
"""

from __future__ import annotations

import json
from typing import Any

from vicp.core.film.parser import parse_film
from vicp.core.schemas import Timeline

_OVERRIDES_MARKER = '<script id="overrides" type="application/json">'
_OVERRIDES_KEYS = frozenset({"version", "edits"})


def timeline_to_film_html(tl: Timeline, title: str = "film") -> str:
    """Render a Timeline to a minimal film.html document."""
    width, height, fps = tl.width, tl.height, tl.fps
    clips_html: list[str] = []
    for track in tl.layers:
        clips_html.append(f'  <section data-track="{track.id}" data-kind="visual">')
        for layer in tl.layers:
            left = int(layer.transform.x * width) if hasattr(layer.transform, "x") else 0
            top = int(layer.transform.y * height) if hasattr(layer.transform, "y") else 0
            w = int(layer.transform.w * width) if hasattr(layer.transform, "w") else width
            h = int(layer.transform.h * height) if hasattr(layer.transform, "h") else height
            start = layer.start_f / fps
            end = layer.end_f / fps
            clips_html.append(
                f'    <div class="clip" data-at="{start:.3f}" data-end="{end:.3f}" '
                f'style="left:{left}px;top:{top}px;width:{w}px;height:{h}px">{layer.id}</div>'
            )
        clips_html.append("  </section>")
    overrides = json.dumps({"version": 1, "edits": {}}, indent=2)
    return (
        f"<!doctype html>\n<html><head><title>{title}</title>\n"
        f'<meta name="viewport" content="width={width},height={height}">\n'
        f"<style>body{{margin:0;background:#101018;color:#fff;font-family:sans-serif}} "
        f".stage{{position:relative;width:{width}px;height:{height}px;overflow:hidden}} "
        f".clip{{position:absolute;border:1px solid #444;background:rgba(255,255,255,.08)}} "
        f".overrides{{display:none}}</style>\n"
        f'<script id="overrides" type="application/json">{overrides}</script>\n'
        f"</head><body>\n"
        f'<div class="stage">\n' + "\n".join(clips_html) + "\n</div>\n"
        "</body></html>\n"
    )


def parse_film_html(html: str) -> dict[str, Any]:
    """Parse a film.html into a dict with width/height/duration/clips (delegates to film parser)."""
    film = parse_film(html)
    result: dict[str, Any] = {
        "width": film.width,
        "height": film.height,
        "duration": film.duration(),
        "tracks": len(film.tracks),
        "clips": sum(len(t.clips) for t in film.tracks),
    }
    return result


def _overrides_bounds(html: str) -> tuple[int, int] | None:
    """Return the (start, end) span of the overrides JSON text, or None when absent."""
    idx = html.find(_OVERRIDES_MARKER)
    if idx < 0:
        return None
    start = idx + len(_OVERRIDES_MARKER)
    end = html.find("</script>", start)
    if end < 0:
        return None
    return start, end


def _serialize_overrides(overrides: dict[str, Any]) -> str:
    """Serialize the overrides block; ``</`` is escaped so a value cannot close the script tag."""
    return json.dumps(overrides, indent=2).replace("</", "<\\/")


def _write_overrides(html: str, overrides: dict[str, Any]) -> str:
    """Replace the overrides block (inserting one before ``</head>`` when missing)."""
    payload = _serialize_overrides(overrides)
    bounds = _overrides_bounds(html)
    if bounds is not None:
        start, end = bounds
        return html[:start] + payload + html[end:]
    block = f"{_OVERRIDES_MARKER}{payload}</script>"
    head_end = html.find("</head>")
    if head_end >= 0:
        return html[:head_end] + block + "\n" + html[head_end:]
    return html + ("\n" if html and not html.endswith("\n") else "") + block + "\n"


def _merge_overrides(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge two override documents: ``extra`` wins, and per-clip entries merge key by key."""
    merged = dict(base)
    for key, value in extra.items():
        current = merged.get(key)
        if key == "edits" and isinstance(current, dict) and isinstance(value, dict):
            edits = dict(current)
            for clip_id, clip_values in value.items():
                existing = edits.get(clip_id)
                if isinstance(existing, dict) and isinstance(clip_values, dict):
                    edits[clip_id] = {**existing, **clip_values}
                else:
                    edits[clip_id] = clip_values
            merged[key] = edits
        else:
            merged[key] = value
    return merged


def extract_overrides(html: str) -> dict[str, Any]:
    """Pull the overrides JSON block out of a film.html."""
    bounds = _overrides_bounds(html)
    if bounds is None:
        return {}
    start, end = bounds
    try:
        result = json.loads(html[start:end])
        return result if isinstance(result, dict) else {}
    except json.JSONDecodeError:
        return {}


def apply_overrides(html: str, overrides: dict[str, Any]) -> str:
    """Merge ``overrides`` into the document's block and re-serialise it.

    Values already in the block survive where ``overrides`` omits them;
    ``overrides`` wins on conflict, clip by clip.
    """
    return _write_overrides(html, _merge_overrides(extract_overrides(html), overrides))


def override_for(html: str, clip_id: str) -> dict[str, Any]:
    """Return the overrides stored for one clip (empty when there are none)."""
    edits = extract_overrides(html).get("edits")
    if not isinstance(edits, dict):
        return {}
    values = edits.get(clip_id)
    return dict(values) if isinstance(values, dict) else {}


def set_override(html: str, clip_id: str, values: dict[str, Any]) -> str:
    """Merge ``values`` into one clip's overrides and return the new document."""
    overrides = extract_overrides(html)
    edits = overrides.get("edits")
    if not isinstance(edits, dict):
        edits = {}
    current = edits.get(clip_id)
    edits[clip_id] = {**current, **values} if isinstance(current, dict) else dict(values)
    overrides["edits"] = edits
    overrides.setdefault("version", 1)
    return _write_overrides(html, overrides)


def remove_override(html: str, clip_id: str) -> str:
    """Drop one clip's overrides and return the new document (a no-op without a block)."""
    if _overrides_bounds(html) is None:
        return html
    overrides = extract_overrides(html)
    edits = overrides.get("edits")
    if isinstance(edits, dict):
        edits.pop(clip_id, None)
        overrides["edits"] = edits
    return _write_overrides(html, overrides)


def validate_overrides(overrides: dict[str, Any]) -> list[str]:
    """Check an overrides document, returning readable errors (empty when valid)."""
    errors: list[str] = []
    for key in overrides:
        if key not in _OVERRIDES_KEYS:
            errors.append(f"unknown top-level key {key!r} (allowed: version, edits)")
    version = overrides.get("version")
    if version is not None and not isinstance(version, int):
        errors.append(f"'version' must be an integer, got {type(version).__name__}")
    edits = overrides.get("edits")
    if edits is None:
        return errors
    if not isinstance(edits, dict):
        errors.append(f"'edits' must be an object, got {type(edits).__name__}")
        return errors
    for clip_id, values in edits.items():
        if not isinstance(clip_id, str):
            errors.append(f"clip id must be a string, got {type(clip_id).__name__}")
        if not isinstance(values, dict):
            errors.append(f"clip {clip_id!r} overrides must be an object, got {type(values).__name__}")
            continue
        try:
            json.dumps(values)
        except (TypeError, ValueError) as exc:
            errors.append(f"clip {clip_id!r} overrides are not JSON-serialisable: {exc}")
    return errors
