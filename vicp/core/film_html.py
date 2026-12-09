"""film.html import/export (OpenFilm #1): portable edit format.

A film.html is a self-contained HTML document with a viewport stage, tracks as
``<section>`` elements, clips as media elements (``<iframe>/<video>/<img>/<audio>``,
text as a ``<div>``), CSS for placement/look, and an ``overrides`` JSON block for
hand edits. This module provides a minimal parser (reusing film/parser.py) and a
renderer that emits a film.html from a Timeline.
"""

from __future__ import annotations

import bisect
import itertools
import json
import math
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

from vicp.core.film.models import Clip, Film
from vicp.core.film.parser import css_px, parse_film
from vicp.core.film.vtt import parse_vtt
from vicp.core.overrides import apply_overrides as _apply_timeline_overrides
from vicp.core.schemas import (
    VIDEO_SPEED_MAX,
    VIDEO_SPEED_MIN,
    AudioSource,
    ColorSource,
    ImageSource,
    Layer,
    PageSource,
    Source,
    TextSource,
    Timeline,
    Transform,
    VideoSource,
)

_OVERRIDES_MARKER = '<script id="overrides" type="application/json">'
_OVERRIDES_KEYS = frozenset({"version", "edits"})

# Source kinds rendered as a page clip; a layer carrying one of these becomes an <iframe>.
_IFRAME_KINDS = frozenset({"page", "iframe", "html", "web", "url", "embed"})


def _source_kind(source: object) -> str:
    """The source's ``kind`` discriminator ('' when it has none)."""
    return str(getattr(source, "kind", ""))


def _source_src(source: object) -> str:
    """Best-effort media URL of a source (its ``asset``, ``url`` or ``src``), XML-escaped."""
    for attr in ("asset", "url", "src"):
        value = getattr(source, attr, None)
        if isinstance(value, str) and value:
            return escape(value, quote=True)
    return ""


def _placement(layer: Layer, width: int, height: int) -> str:
    """CSS placement of a layer's clip: anchor in px, size defaulting to the whole frame."""
    tr = layer.transform
    left = int(tr.x * width)
    top = int(tr.y * height)
    w = int(tr.width * width) if tr.width is not None else width
    h = int(tr.height * height) if tr.height is not None else height
    return f"left:{left}px;top:{top}px;width:{w}px;height:{h}px"


def _clip_html(layer: Layer, width: int, height: int, fps: int) -> str:
    """One clip element for ``layer``, tagged by its source kind."""
    source = layer.source
    style = _placement(layer, width, height)
    timing = f'data-at="{layer.start_f / fps:.3f}" data-end="{layer.end_f / fps:.3f}"'
    clip_id = f'id="{escape(layer.id, quote=True)}"'
    if isinstance(source, VideoSource):
        src = escape(source.asset, quote=True)
        flags = (
            'data-muted="true" data-autoplay="true" data-playsinline="true" '
            f'data-loop="{str(source.loop).lower()}" data-speed="{source.speed:g}"'
        )
        return f'<video src="{src}" class="clip" {clip_id} {flags} {timing} style="{style}"></video>'
    if isinstance(source, ImageSource):
        src = escape(source.asset, quote=True)
        return f'<img src="{src}" class="clip" {clip_id} {timing} style="{style}">'
    if isinstance(source, TextSource):
        return f'<div class="text" {clip_id} {timing} style="{style}">{escape(source.text)}</div>'
    kind = _source_kind(source)
    if kind == "audio":
        return f'<div class="audio" {clip_id} hidden><audio src="{_source_src(source)}" {timing}></audio></div>'
    if kind in _IFRAME_KINDS:
        return f'<iframe src="{_source_src(source)}" class="clip" {clip_id} {timing} style="{style}"></iframe>'
    return f'<div class="clip" {clip_id} {timing} style="{style}"></div>'


def _audio_tracks_html(tl: Timeline) -> list[str]:
    """Hidden track section holding one ``<audio>`` per timeline audio track."""
    if not tl.audio:
        return []
    lines = ['  <section data-track="audio" data-kind="audio" hidden>']
    for track in tl.audio:
        start = track.start_f / tl.fps
        remaining_s = max(0.0, (tl.duration_f - track.start_f) / tl.fps)
        duration = track.duration_s if track.duration_s is not None else remaining_s
        src = escape(track.asset, quote=True)
        lines.append(
            f'    <audio src="{src}" data-at="{start:.3f}" data-end="{start + duration:.3f}" '
            f'data-role="{track.role}" data-volume-db="{track.volume_db:g}"></audio>'
        )
    lines.append("  </section>")
    return lines


def timeline_to_film_html(tl: Timeline, title: str = "film") -> str:
    """Render a Timeline to a minimal film.html document."""
    width, height, fps = tl.width, tl.height, tl.fps
    clips_html: list[str] = []
    for layer in tl.layers:
        clips_html.append(f'  <section data-track="{layer.id}" data-kind="visual">')
        clips_html.append(f"    {_clip_html(layer, width, height, fps)}")
        clips_html.append("  </section>")
    audio_html = _audio_tracks_html(tl)
    overrides = json.dumps({"version": 1, "edits": {}}, indent=2)
    return (
        f"<!doctype html>\n<html><head><title>{escape(title)}</title>\n"
        f'<meta name="viewport" content="width={width},height={height}">\n'
        f"<style>body{{margin:0;background:#101018;color:#fff;font-family:sans-serif}} "
        f".stage{{position:relative;width:{width}px;height:{height}px;overflow:hidden}} "
        f".clip{{position:absolute;border:1px solid #444;background:rgba(255,255,255,.08)}} "
        f".text{{position:absolute;border:1px solid #444}} "
        f".audio{{display:none}} "
        f".overrides{{display:none}}</style>\n"
        f'<script id="overrides" type="application/json">{overrides}</script>\n'
        f"</head><body>\n"
        f'<div class="stage" data-duration="{tl.duration_f / fps:.3f}" data-fps="{fps:g}">\n'
        + "\n".join(clips_html)
        + "\n</div>\n"
        + ("\n".join(audio_html) + "\n" if audio_html else "")
        + "</body></html>\n"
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


# Bounds of the Timeline schema, applied when a film value falls outside them.
_ASSET_MAX = 200
_URL_MAX = 2000
_TEXT_MAX = 2000
_DEFAULT_CLIP_S = 1.0
_MIN_FRAME = 16
_MAX_FRAME = 7680


def _frame_size(value: int) -> int:
    """A Timeline frame size: even (yuv420p), within 16..7680 px."""
    return max(_MIN_FRAME, min(_MAX_FRAME, value + value % 2))


def _clamped_fps(fps: int) -> int:
    """``fps`` inside the Timeline schema's 1..120 range."""
    return max(1, min(120, fps))


def _volume_db(volume: float) -> float:
    """Linear clip volume as decibels, clamped to the audio track range."""
    if volume <= 0:
        return -60.0
    return max(-60.0, min(24.0, round(20 * math.log10(volume), 2)))


def _asset(clip: Clip) -> str:
    """The clip's media reference (its id when the element has no src), capped to a valid AssetRef."""
    return (clip.src or clip.clip_id)[:_ASSET_MAX]


def _clip_source(clip: Clip) -> Source:
    """The Timeline source for one parsed film clip, chosen by element tag."""
    if clip.tag == "video":
        start = max(0.0, clip.fragment.start or 0.0)
        end = clip.fragment.end
        return VideoSource(
            asset=_asset(clip),
            start_s=start,
            end_s=end if end is not None and end > start else None,
            speed=min(max(clip.speed, VIDEO_SPEED_MIN), VIDEO_SPEED_MAX),
            audio=not clip.muted,
            volume_db=_volume_db(clip.volume),
        )
    if clip.tag == "img":
        return ImageSource(asset=_asset(clip))
    if clip.tag == "audio":
        return AudioSource(asset=_asset(clip), volume_db=_volume_db(clip.volume))
    if clip.tag == "iframe":
        return PageSource(url=(clip.src or clip.clip_id)[:_URL_MAX])
    text = clip.text.strip()
    # A timed div with text is a text clip; an empty one keeps its timing as a transparent box.
    return TextSource(text=text[:_TEXT_MAX]) if text else ColorSource(color="#00000000")


# --- CSS subset (OpenFilm audit #1) ------------------------------------------------------
# A film's <style> block is interpreted with a deliberately small CSS subset: simple
# compound selectors and the placement/look declarations the Timeline can represent.
# Only these declarations are kept; everything else in the stylesheet is dropped.
_SUPPORTED_CSS = frozenset(
    {
        "left",
        "top",
        "width",
        "height",
        "transform",
        "opacity",
        "display",
        # animation on clip time (OpenFilm #6) and the custom properties of #6/#7
        "animation",
        "animation-name",
        "animation-duration",
        "--clip-length",
        "--fx-z",
        "--fx-rx",
        "--fx-ry",
    }
)
# Properties a @keyframes block may animate: the ones the Timeline transform carries.
_ANIMATABLE_CSS = frozenset({"left", "top", "width", "height", "transform", "opacity"})
# Tokens of the `animation` shorthand that are not the animation name.
_ANIMATION_KEYWORDS = frozenset(
    {
        "linear",
        "ease",
        "ease-in",
        "ease-out",
        "ease-in-out",
        "step-start",
        "step-end",
        "infinite",
        "normal",
        "reverse",
        "alternate",
        "alternate-reverse",
        "forwards",
        "backwards",
        "both",
        "none",
        "running",
        "paused",
    }
)
_SIMPLE_SELECTOR_RE = re.compile(r"[.#]?[A-Za-z_-][\w-]*|\*")
_TRANSFORM_FN_RE = re.compile(r"(translate[XY]?|rotate|scale[XY]?)\s*\(([^)]*)\)", re.I)
_ANGLE_RE = re.compile(r"^(-?\d+(?:\.\d+)?)(deg|rad|turn)?$", re.I)
_IMPORTANT_RE = re.compile(r"!\s*important\s*$", re.I)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_KEYFRAMES_HEADER_RE = re.compile(r"@keyframes\s+([^\s{]+)\s*\{", re.I)
# One keyframe block: keyframe blocks never nest, so anything up to the next brace pair.
_KEYFRAME_BLOCK_RE = re.compile(r"([^{}]*)\{([^{}]*)\}")
_PERCENT_RE = re.compile(r"^(\d+(?:\.\d+)?)%$")
_CSS_TIME_RE = re.compile(r"^(\d+(?:\.\d+)?)(ms|s)?$", re.I)
# A Timeline layer has one static transform, so an animation is approximated by
# splitting the layer into at most this many segments of at least _SEGMENT_SECONDS.
_MAX_ANIMATION_SEGMENTS = 8
_SEGMENT_SECONDS = 0.5


@dataclass
class CssRule:
    """One parsed CSS rule: a compound selector, its declarations and its specificity.

    ``specificity`` is the classic ``(ids, classes, tags)`` tuple compared left to right;
    ``properties`` holds only the declarations the importer interprets.
    """

    selector: str
    properties: dict[str, str]
    specificity: tuple[int, int, int]


def _css_blocks(css: str) -> list[tuple[str, str]]:
    """Top-level ``(prelude, body)`` pairs of a stylesheet; at-rules are skipped with their contents."""
    blocks: list[tuple[str, str]] = []
    pos = 0
    while True:
        brace = css.find("{", pos)
        if brace < 0:
            return blocks
        prelude = css[pos:brace].strip()
        depth = 0
        end = brace
        while end < len(css):
            if css[end] == "{":
                depth += 1
            elif css[end] == "}":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        if depth:
            return blocks  # unclosed block: the rest of the sheet is malformed
        if prelude and not prelude.startswith("@"):
            blocks.append((prelude, css[brace + 1 : end]))
        pos = end + 1


def _css_declarations(body: str) -> dict[str, str]:
    """The supported declarations of a rule body; unknown properties and junk are dropped."""
    declarations: dict[str, str] = {}
    for part in body.split(";"):
        name, sep, value = part.partition(":")
        if not sep:
            continue
        prop = name.strip().lower()
        val = _IMPORTANT_RE.sub("", value.strip()).strip()
        if prop in _SUPPORTED_CSS and val:
            declarations[prop] = val
    return declarations


def _selector_parts(selector: str) -> list[tuple[str, str]] | None:
    """A compound selector as (kind, name) pairs (kind: tag/class/id), or None if unsupported.

    Only tag names, ``.class``, ``#id`` and their combinations are part of the subset;
    descendant combinators, pseudo-classes, attribute selectors and at-rules are not.
    """
    pieces = _SIMPLE_SELECTOR_RE.findall(selector)
    if not pieces or "".join(pieces) != selector:
        return None
    parts: list[tuple[str, str]] = []
    for piece in pieces:
        if piece == "*":
            continue
        if piece.startswith("."):
            parts.append(("class", piece[1:]))
        elif piece.startswith("#"):
            parts.append(("id", piece[1:]))
        else:
            parts.append(("tag", piece.lower()))
    return parts


def _specificity(parts: list[tuple[str, str]]) -> tuple[int, int, int]:
    """(ids, classes, tags) counts - the simple CSS specificity ordering."""
    return (
        sum(kind == "id" for kind, _ in parts),
        sum(kind == "class" for kind, _ in parts),
        sum(kind == "tag" for kind, _ in parts),
    )


def parse_css_rules(css: str) -> list[CssRule]:
    """Parse the simple CSS rules of a film's ``<style>`` block.

    Supported selectors are compound selectors built from tag names, ``.class`` and
    ``#id`` (``.clip``, ``#hero``, ``video``, ``.clip.text``); descendant combinators,
    pseudo-classes, attribute selectors and at-rules (``@keyframes`` included - see
    :func:`parse_css_keyframes`) are not interpreted and are skipped. Supported
    declarations are ``left``/``top``/``width``/``height``, ``transform``
    (translate/rotate/scale functions only), ``opacity``, ``display`` (only
    ``display:none`` changes anything), the ``animation``/``animation-name``/
    ``animation-duration`` trio and the ``--clip-length``/``--fx-z``/``--fx-rx``/
    ``--fx-ry`` custom properties; every other declaration is dropped.
    ``!important`` is stripped and ignored, and malformed CSS is skipped, never raised.
    """
    rules: list[CssRule] = []
    for prelude, body in _css_blocks(_CSS_COMMENT_RE.sub("", css)):
        properties = _css_declarations(body)
        if not properties:
            continue
        for raw_selector in prelude.split(","):
            selector = raw_selector.strip()
            parts = _selector_parts(selector)
            if parts is None:
                continue
            rules.append(CssRule(selector=selector, properties=dict(properties), specificity=_specificity(parts)))
    return rules


def _brace_block(text: str, open_index: int) -> int | None:
    """Index of the ``}`` matching ``text[open_index] == '{'`` (None when the block is unclosed)."""
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _keyframe_offsets(prelude: str) -> list[float]:
    """The percentages of a keyframe selector (``from`` = 0, ``to`` = 100, clamped to 0..100)."""
    offsets: list[float] = []
    for part in prelude.split(","):
        piece = part.strip().lower()
        if piece == "from":
            offsets.append(0.0)
        elif piece == "to":
            offsets.append(100.0)
        else:
            match = _PERCENT_RE.match(piece)
            if match is not None:
                offsets.append(max(0.0, min(100.0, float(match.group(1)))))
    return offsets


def _keyframe_entries(body: str) -> list[tuple[float, dict[str, str]]]:
    """``(offset, declarations)`` pairs of one @keyframes body, sorted by offset.

    A selector list (``0%, 100%``) shares its declarations, a repeated offset merges
    (the later block wins property by property), and a malformed block is skipped.
    """
    merged: dict[float, dict[str, str]] = {}
    for match in _KEYFRAME_BLOCK_RE.finditer(body):
        declarations = {
            name: value for name, value in _css_declarations(match.group(2)).items() if name in _ANIMATABLE_CSS
        }
        offsets = _keyframe_offsets(match.group(1))
        if not declarations or not offsets:
            continue
        for offset in offsets:
            merged.setdefault(offset, {}).update(declarations)
    return sorted(merged.items())


def parse_css_keyframes(css: str) -> dict[str, list[tuple[float, dict[str, str]]]]:
    """Parse the ``@keyframes`` blocks of a film's ``<style>`` block.

    Each block becomes ``name -> [(offset %, declarations), ...]`` sorted by offset, with
    ``from``/``to`` read as 0/100 and selector lists sharing their declarations. Only the
    animatable properties (:data:`_ANIMATABLE_CSS`) are kept. Malformed CSS is skipped,
    never raised: a block with no name, no usable offsets, an unclosed brace or junk in
    place of a keyframe selector contributes nothing, and a later block with the same
    name replaces an earlier one.
    """
    cleaned = _CSS_COMMENT_RE.sub("", css)
    keyframes: dict[str, list[tuple[float, dict[str, str]]]] = {}
    pos = 0
    while True:
        match = _KEYFRAMES_HEADER_RE.search(cleaned, pos)
        if match is None:
            return keyframes
        open_index = match.end() - 1
        close_index = _brace_block(cleaned, open_index)
        if close_index is None:
            return keyframes
        entries = _keyframe_entries(cleaned[open_index + 1 : close_index])
        name = match.group(1).strip("\"'")
        if entries and name:
            keyframes[name] = entries
        pos = close_index + 1


def _rule_matches(rule: CssRule, clip: Clip) -> bool:
    """Whether a rule's compound selector matches a clip's tag, id and classes."""
    parts = _selector_parts(rule.selector)
    if parts is None:
        return False
    for kind, name in parts:
        if kind == "tag" and clip.tag.lower() != name:
            return False
        if kind == "class" and name not in clip.classes:
            return False
        if kind == "id" and clip.clip_id != name:
            return False
    return True


def _clip_declarations(clip: Clip, rules: list[CssRule]) -> dict[str, str]:
    """The supported declarations that win the cascade for one clip.

    Rules apply from the lowest specificity to the highest, in source order among
    equals (id > class > tag, later wins), and the clip's inline style applies last so
    it always wins.
    """
    matched = [(rule.specificity, order, rule) for order, rule in enumerate(rules) if _rule_matches(rule, clip)]
    matched.sort(key=lambda entry: (entry[0], entry[1]))
    declarations: dict[str, str] = {}
    for _, _, rule in matched:
        declarations.update(rule.properties)
    for name, value in clip.style.items():
        prop = name.strip().lower()
        val = _IMPORTANT_RE.sub("", value.strip()).strip()
        if prop in _SUPPORTED_CSS and val:
            declarations[prop] = val
    return declarations


def _css_number(raw: str | None) -> float | None:
    """A bare CSS number, or None when it is missing, malformed or not finite."""
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _angle_deg(raw: str) -> float | None:
    """A CSS angle in degrees (``45``, ``45deg``, ``0.5turn``, ``1rad``)."""
    match = _ANGLE_RE.match(raw.strip())
    if not match:
        return None
    value = float(match.group(1))
    unit = (match.group(2) or "deg").lower()
    if unit == "rad":
        return math.degrees(value)
    if unit == "turn":
        return value * 360.0
    return value


def _css_transform(raw: str | None) -> tuple[float, float, float, float]:
    """(translate_x px, translate_y px, rotate deg, scale) of a CSS ``transform`` value.

    Only ``translate``/``translateX``/``translateY``, ``rotate`` and ``scale`` functions
    are interpreted; ``matrix``, ``skew`` and 3D variants are ignored. Functions combine
    additively for translation and rotation and multiplicatively for scale, which
    approximates CSS's ordered composition for the single transform we store.
    """
    translate_x = translate_y = rotation = 0.0
    scale = 1.0
    for match in _TRANSFORM_FN_RE.finditer(raw or ""):
        name = match.group(1).lower()
        args = [arg.strip() for arg in match.group(2).split(",")]
        if name == "translate":
            translate_x += css_px(args[0]) or 0.0
            translate_y += (css_px(args[1]) if len(args) > 1 else None) or 0.0
        elif name == "translatex":
            translate_x += css_px(args[0]) or 0.0
        elif name == "translatey":
            translate_y += css_px(args[0]) or 0.0
        elif name == "rotate":
            rotation += _angle_deg(args[0]) or 0.0
        else:  # scale / scaleX / scaleY: one uniform scale is stored, so keep the magnitude
            factor = _css_number(args[0])
            if factor is not None:
                scale *= abs(factor)
    return translate_x, translate_y, rotation, scale


def _css_opacity(raw: str | None) -> float:
    """A CSS opacity clamped to 0..1 (1 when absent); it multiplies the layer's own opacity."""
    value = _css_number(raw)
    return 1.0 if value is None else max(0.0, min(1.0, value))


def _css_hidden(declarations: dict[str, str]) -> bool:
    """Whether the cascaded declarations hide the clip (``display:none``)."""
    return declarations.get("display", "").split("!", 1)[0].strip().lower() == "none"


def _clip_transform(clip: Clip, width: int, height: int, declarations: dict[str, str]) -> Transform:
    """Map a clip's cascaded CSS box and transform into the Timeline's fraction geometry.

    ``left``/``top`` place the clip's top-left corner (a ``translate`` shifts it), so the
    layer's anchor is ``(0, 0)``. ``scale`` lands on the layer scale, ``opacity`` on the
    layer opacity, and ``rotate`` is negated because CSS turns clockwise and the
    compositor counter-clockwise.
    """
    left = css_px(declarations.get("left")) or 0.0
    top = css_px(declarations.get("top")) or 0.0
    box_w = css_px(declarations.get("width"))
    box_h = css_px(declarations.get("height"))
    dx, dy, rotation, scale = _css_transform(declarations.get("transform"))
    return Transform(
        x=(left + dx) / width,
        y=(top + dy) / height,
        anchor=(0.0, 0.0),
        width=box_w / width if box_w is not None and box_w > 0 else None,
        height=box_h / height if box_h is not None and box_h > 0 else None,
        scale=scale,
        rotation=-(clip.rotate + rotation),
        opacity=_css_opacity(declarations.get("opacity")),
    )


@dataclass(frozen=True)
class CssAnimation:
    """One clip's resolved CSS animation: ``animation: <name> <duration>s ... [infinite]``.

    ``duration_s`` is the animation's own length, not the clip's; ``infinite`` repeats it
    for the whole clip while a finite one ends and leaves the base values.
    """

    name: str
    duration_s: float
    infinite: bool


def _css_seconds(raw: str | None) -> float | None:
    """A CSS time as seconds (``1.5s``, ``500ms``; a bare number is read as seconds)."""
    if raw is None:
        return None
    match = _CSS_TIME_RE.match(raw.strip())
    if match is None:
        return None
    value = float(match.group(1))
    if (match.group(2) or "").lower() == "ms":
        value /= 1000.0
    return value if math.isfinite(value) else None


def _clip_animation(declarations: dict[str, str]) -> CssAnimation | None:
    """The animation a clip's cascaded declarations ask for, or None when there is none usable.

    The ``animation`` shorthand takes its first time as the duration and a ``infinite``
    token as the iteration count; timing functions, delays and the other keywords are
    ignored, as is anything after the first comma (one animation per clip). The
    ``animation-name``/``animation-duration`` longhands then win over the shorthand
    regardless of their order inside a block, because the cascade keeps no order there.
    """
    name: str | None = None
    duration: float | None = None
    infinite = False
    shorthand = declarations.get("animation")
    if shorthand:
        for token in shorthand.split(",")[0].split():
            seconds = _css_seconds(token)
            if seconds is not None and duration is None:
                duration = seconds
                continue
            lowered = token.lower()
            if lowered == "infinite":
                infinite = True
                continue
            if lowered in _ANIMATION_KEYWORDS or "(" in token:
                continue
            if name is None:
                name = token
    if "animation-name" in declarations:
        name = declarations["animation-name"].split(",")[0].strip() or None
    if "animation-duration" in declarations:
        duration = _css_seconds(declarations["animation-duration"].split(",")[0])
    if name is None or name.lower() == "none" or duration is None or duration <= 0:
        return None
    return CssAnimation(name=name, duration_s=duration, infinite=infinite)


def _clip_length(declarations: dict[str, str]) -> float | None:
    """The layer duration a clip's ``--clip-length`` custom property asks for (seconds)."""
    seconds = _css_seconds(declarations.get("--clip-length"))
    return seconds if seconds is not None and seconds > 0 else None


def _fx_transform(transform: Transform, declarations: dict[str, str]) -> Transform:
    """Apply the ``--fx-z/rx/ry`` custom properties to a transform (3D CSS pictures, #7).

    ``--fx-z`` is a depth in px, ``--fx-rx``/``--fx-ry`` are angles; a malformed value is
    ignored and the transform field stays as it was.
    """
    patch: dict[str, float] = {}
    depth = css_px(declarations.get("--fx-z"))
    if depth is not None:
        patch["z"] = depth
    rx = _angle_deg(declarations["--fx-rx"]) if "--fx-rx" in declarations else None
    if rx is not None:
        patch["rotation_x"] = rx
    ry = _angle_deg(declarations["--fx-ry"]) if "--fx-ry" in declarations else None
    if ry is not None:
        patch["rotation_y"] = ry
    return transform.model_copy(update=patch) if patch else transform


def _layer_transform(clip: Clip, width: int, height: int, declarations: dict[str, str]) -> Transform:
    """The layer transform of a clip: its CSS box plus the ``--fx-*`` 3D custom properties."""
    return _fx_transform(_clip_transform(clip, width, height, declarations), declarations)


# An interpolated CSS value as a tuple: (length,) or (opacity,) for scalars,
# (dx, dy, rotate, scale) for a transform, so one lerp interpolates any of them.
_KeyValue = tuple[float, ...]


def _property_value(prop: str, raw: str) -> _KeyValue | None:
    """The interpolatable value of one animatable declaration (None when malformed)."""
    if prop == "transform":
        return _css_transform(raw) if _TRANSFORM_FN_RE.search(raw) or raw.strip().lower() == "none" else None
    if prop == "opacity":
        value = _css_number(raw)
        return None if value is None else (max(0.0, min(1.0, value)),)
    length = css_px(raw)
    return None if length is None else (length,)


def _keyframe_track(
    frames: list[tuple[float, dict[str, str]]], prop: str, base: str | None
) -> list[tuple[float, _KeyValue]] | None:
    """A property's interpolation track over one animation (None when no keyframe sets it).

    Like CSS, a missing 0%/100% keyframe is filled from the underlying value; when the
    clip has no base declaration for the property the nearest keyframe value stands in
    (an ``auto`` length cannot be interpolated honestly).
    """
    points: list[tuple[float, _KeyValue]] = []
    for offset, declarations in frames:
        raw = declarations.get(prop)
        if raw is None:
            continue
        value = _property_value(prop, raw)
        if value is not None:
            points.append((offset, value))
    if not points:
        return None
    base_value = _property_value(prop, base) if base is not None else None
    if points[0][0] > 0:
        points.insert(0, (0.0, base_value if base_value is not None else points[0][1]))
    if points[-1][0] < 100:
        points.append((100.0, base_value if base_value is not None else points[-1][1]))
    return points


def _lerp(start: _KeyValue, end: _KeyValue, t: float) -> _KeyValue:
    """Linear interpolation between two keyframe values of the same kind."""
    return tuple(a + (b - a) * t for a, b in zip(start, end, strict=True))


def _track_value(points: list[tuple[float, _KeyValue]], progress: float) -> _KeyValue:
    """The track's value at ``progress`` percent: the ends hold, segments interpolate.

    Offsets are distinct and the track covers 0..100 (``_keyframe_track`` fills the
    ends), so the segment around ``progress`` always exists.
    """
    offsets = [offset for offset, _ in points]
    index = bisect.bisect_left(offsets, progress)
    if index == 0:
        return points[0][1]
    index = min(index, len(points) - 1)
    (p0, v0), (p1, v1) = points[index - 1], points[index]
    return _lerp(v0, v1, (progress - p0) / (p1 - p0))


def _format_property(prop: str, value: _KeyValue) -> str:
    """A sampled value back as CSS text the rest of the importer parses the same way."""
    if prop == "transform":
        dx, dy, rotation, scale = value
        return f"translate({dx:g}px, {dy:g}px) rotate({rotation:g}deg) scale({scale:g})"
    scalar = value[0]
    return f"{scalar:g}" if prop == "opacity" else f"{scalar:g}px"


def _animated_declarations(
    declarations: dict[str, str],
    keyframes: dict[str, list[tuple[float, dict[str, str]]]],
    animation: CssAnimation,
    local_s: float,
) -> dict[str, str]:
    """The clip's declarations with the animation sampled at ``local_s`` seconds.

    An infinite animation wraps at its duration; a finite one applies no fill mode, so
    after it ends the base declarations come back (CSS's default). Before it starts the
    time is clamped to zero, and an unknown animation name changes nothing.
    """
    frames = keyframes.get(animation.name)
    if not frames:
        return dict(declarations)
    time_s = max(0.0, local_s)
    if animation.infinite:
        time_s %= animation.duration_s
    elif time_s >= animation.duration_s:
        return dict(declarations)
    progress = 100.0 * time_s / animation.duration_s
    sampled = dict(declarations)
    for prop in _ANIMATABLE_CSS:
        points = _keyframe_track(frames, prop, declarations.get(prop))
        if points is not None:
            sampled[prop] = _format_property(prop, _track_value(points, progress))
    return sampled


def _clip_span(clip: Clip, later: list[Clip], film_end: float) -> tuple[float, float]:
    """A clip's (start, end) in seconds: its data-end, else the next start, else the film's end."""
    start = max(0.0, clip.at)
    if clip.end is not None and clip.end > start:
        return start, clip.end
    next_start = next((other.at for other in later if other.at > start), None)
    if next_start is not None:
        return start, next_start
    if film_end > start:
        return start, film_end
    return start, start + _DEFAULT_CLIP_S


def _unique_id(clip_id: str, seen: dict[str, int]) -> str:
    """``clip_id`` capped to the schema's 64 chars, then ``-2``, ``-3``... on repeats."""
    base = clip_id[:64]
    count = seen.get(base, 0) + 1
    seen[base] = count
    return base if count == 1 else f"{base[:60]}-{count}"


def _caption_layers(film: Film, rate: int, seen: dict[str, int], z: int) -> list[Layer]:
    """One text layer per VTT cue of every caption track, starting at depth ``z``.

    The track's VTT file is read from disk (relative paths resolve against the working
    directory); a missing or unreadable file is skipped, and a malformed one simply
    yields no cues. Cue times are shifted by the track's offset (its parent clip's start)
    and snapped to frames; empty cues are dropped.
    """
    layers: list[Layer] = []
    for track in film.caption_tracks:
        try:
            text = Path(track.src).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        stem = Path(track.src).stem or "caption"
        for number, cue in enumerate(parse_vtt(text).cues):
            content = cue.text.strip()[:_TEXT_MAX]
            if not content:
                continue
            start_s = max(0.0, track.offset + cue.start)
            start_f = max(0, round(start_s * rate))
            end_f = max(start_f + 1, round(max(start_s, track.offset + cue.end) * rate))
            layers.append(
                Layer(
                    id=_unique_id(f"caption-{stem}-{number}", seen),
                    start_f=start_f,
                    end_f=end_f,
                    z=z + len(layers),
                    source=TextSource(text=content),
                )
            )
    return layers


def _segment_bounds(start_f: int, end_f: int, count: int) -> list[tuple[int, int]]:
    """Even frame ranges covering ``[start_f, end_f)`` in at most ``count`` non-empty pieces."""
    span = end_f - start_f
    count = max(1, min(count, span))
    edges = sorted({start_f + round(index * span / count) for index in range(count + 1)})
    return list(itertools.pairwise(edges))


def _sampled_transform(
    clip: Clip,
    width: int,
    height: int,
    declarations: dict[str, str],
    keyframes: dict[str, list[tuple[float, dict[str, str]]]],
    animation: CssAnimation | None,
    local_s: float,
) -> Transform:
    """A clip's layer transform at one local time, with its CSS animation sampled when present."""
    sampled = declarations if animation is None else _animated_declarations(declarations, keyframes, animation, local_s)
    return _layer_transform(clip, width, height, sampled)


def film_to_timeline(html: str, *, fps: int = 30) -> Timeline:
    """Import a film.html document into a Timeline.

    Each parsed clip becomes one layer: its id is the clip's id (suffixed on duplicates), its
    span is the clip's ``data-at``/``data-end`` (falling back to the next clip's start, then the
    film's duration, and overridden by a ``--clip-length`` custom property), and its source
    follows the element tag - video, image, audio, page (iframe) or text (a timed div). The CSS
    box becomes the layer transform as fractions of the film's viewport; the anchor is the
    box's top-left corner.

    The document's ``<style>`` block is interpreted with the subset of
    :func:`parse_css_rules`: matching rules cascade onto every clip (inline style beats class
    rules beats tag rules, later rules win among equals), ``left``/``top``/``width``/``height``
    place it, ``transform`` maps translate/rotate/scale, ``opacity`` multiplies the layer
    opacity, and a clip whose winning ``display`` is ``none`` is skipped.

    ``@keyframes`` blocks (:func:`parse_css_keyframes`) are applied through a clip's
    ``animation``/``animation-name``/``animation-duration`` declarations, sampled at the
    clip's local time. A layer carries one static transform, so an animation is approximated
    honestly rather than exactly: the clip is sampled at its start and midpoint, and only when
    those differ is it split into ``N = min(8, max(2, round(duration / 0.5 s)))`` contiguous
    segments, each showing the animation at its first frame with the id ``<id>_k<i>``. An
    infinite animation wraps at its duration; a finite one leaves the base values after it
    ends (CSS's default fill mode). The ``--fx-z/rx/ry`` custom properties land on the
    transform's 3D ``z``/``rotation_x``/``rotation_y`` fields.

    Caption tracks (``<track kind="captions">``, inside a clip or standalone) add one text
    layer per VTT cue, on top of the clip layers; a missing or unreadable VTT file is skipped.
    The document's ``overrides`` block is applied to the imported layers last (text, transform,
    fade, volume, split), so hand edits survive the import; entries for unknown clip ids are
    ignored, and an entry for a clip that was split applies to every segment.

    Args:
        html: The film.html document.
        fps: Frame rate of the produced Timeline, clamped to the schema's 1..120.

    Returns:
        The imported Timeline; an empty document yields no layers, and malformed attribute
        values fall back to the schema defaults instead of failing the import.
    """
    rate = _clamped_fps(fps)
    film = parse_film(html)
    width, height = _frame_size(film.width), _frame_size(film.height)
    film_end = film.duration()
    rules = parse_css_rules(film.styles)
    keyframes = parse_css_keyframes(film.styles)
    layers: list[Layer] = []
    seen: dict[str, int] = {}
    split_ids: dict[str, list[str]] = {}
    for track in film.tracks:
        # Hidden clips are dropped before timing, so a visible clip's fallback end skips them.
        visible: list[tuple[Clip, dict[str, str]]] = []
        for clip in track.clips:
            declarations = _clip_declarations(clip, rules)
            if not _css_hidden(declarations):
                visible.append((clip, declarations))
        for index, (clip, declarations) in enumerate(visible):
            later = [other for other, _ in visible[index + 1 :]]
            start_s, end_s = _clip_span(clip, later, film_end)
            length_s = _clip_length(declarations)
            if length_s is not None:
                end_s = start_s + length_s
            start_f = max(0, round(start_s * rate))
            end_f = max(start_f + 1, round(end_s * rate))
            base_id = _unique_id(clip.clip_id or f"clip-{len(layers)}", seen)
            source = _clip_source(clip)
            animation = _clip_animation(declarations)
            start = _sampled_transform(clip, width, height, declarations, keyframes, animation, 0.0)
            midpoint = _sampled_transform(
                clip, width, height, declarations, keyframes, animation, (end_f - start_f) / (2 * rate)
            )
            if animation is None or start == midpoint:
                layers.append(
                    Layer(id=base_id, start_f=start_f, end_f=end_f, z=len(layers), source=source, transform=start)
                )
                continue
            count = min(_MAX_ANIMATION_SEGMENTS, max(2, round((end_f - start_f) / rate / _SEGMENT_SECONDS)))
            segment_ids: list[str] = []
            for k, (seg_start, seg_end) in enumerate(_segment_bounds(start_f, end_f, count)):
                seg_id = _unique_id(f"{base_id[:60]}_k{k}", seen)
                segment_ids.append(seg_id)
                transform = _sampled_transform(
                    clip, width, height, declarations, keyframes, animation, (seg_start - start_f) / rate
                )
                layers.append(
                    Layer(
                        id=seg_id, start_f=seg_start, end_f=seg_end, z=len(layers), source=source, transform=transform
                    )
                )
            split_ids[base_id] = segment_ids
    layers.extend(_caption_layers(film, rate, seen, len(layers)))
    duration_f = max(1, max((layer.end_f for layer in layers), default=0))
    timeline = Timeline(fps=rate, width=width, height=height, duration_f=duration_f, layers=layers)
    edits = extract_overrides(html).get("edits")
    if isinstance(edits, dict) and edits:
        expanded = dict(edits)
        for base_id in split_ids.keys() & edits.keys():
            for segment_id in split_ids[base_id]:
                expanded.setdefault(segment_id, edits[base_id])
        timeline = _apply_timeline_overrides(timeline, expanded)
    return timeline


def validate_timeline_import(tl: Timeline) -> list[str]:
    """Check a Timeline produced by :func:`film_to_timeline`, returning readable errors.

    Reports an empty layer list, a non-positive duration, layers with negative or inverted
    times, duplicate layer ids, layers that share an id and overlap in time, and audio tracks
    that start before zero. An empty list means the import is sound.
    """
    errors: list[str] = []
    if not tl.layers:
        errors.append("timeline has no layers")
    if tl.duration_f <= 0:
        errors.append(f"timeline duration must be positive, got {tl.duration_f}")
    first: dict[str, Layer] = {}
    for layer in tl.layers:
        if layer.start_f < 0 or layer.end_f < 0:
            errors.append(f"layer {layer.id!r} has negative times [{layer.start_f}, {layer.end_f})")
        if layer.end_f <= layer.start_f:
            errors.append(f"layer {layer.id!r} ends at or before its start [{layer.start_f}, {layer.end_f})")
        previous = first.get(layer.id)
        if previous is None:
            first[layer.id] = layer
            continue
        errors.append(f"duplicate layer id {layer.id!r}")
        if layer.start_f < previous.end_f and previous.start_f < layer.end_f:
            errors.append(
                f"layers with id {layer.id!r} overlap: "
                f"[{previous.start_f}, {previous.end_f}) and [{layer.start_f}, {layer.end_f})"
            )
    for index, track in enumerate(tl.audio):
        if track.start_f < 0:
            errors.append(f"audio track {index} starts before 0: {track.start_f}")
    return errors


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
