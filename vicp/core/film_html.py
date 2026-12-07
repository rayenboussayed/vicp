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


def extract_overrides(html: str) -> dict[str, Any]:
    """Pull the overrides JSON block out of a film.html."""
    marker = '<script id="overrides" type="application/json">'
    idx = html.find(marker)
    if idx < 0:
        return {}
    start = idx + len(marker)
    end = html.find("</script>", start)
    if end < 0:
        return {}
    try:
        result = json.loads(html[start:end])
        return result if isinstance(result, dict) else {}
    except json.JSONDecodeError:
        return {}
