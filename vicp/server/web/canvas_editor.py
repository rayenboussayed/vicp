"""Canvas editor: planning board (notes/images/clips/voices) + generation.

Minimal JSON surface backed by core assets + film spec.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.film.parser import parse_film
from ...core.schemas import (
    AudioSource,
    ImageSource,
    Layer,
    Motion,
    TextSource,
    Timeline,
    Transform,
    VideoSource,
)

router = APIRouter(prefix="/api/canvas", tags=["canvas"])
# The dashboard's canvas routes live under /api/editors/canvas (see editors.py); this second
# router adds board-to-timeline application without touching that module.
editors_router = APIRouter(prefix="/api/editors/canvas", tags=["canvas"])


class BoardBody(BaseModel):
    items: list[dict[str, Any]] = []


@router.post("/board/validate")
def validate_board(body: BoardBody) -> dict[str, Any]:
    kinds = {str(i.get("kind", "note")) for i in body.items}
    return {"item_count": len(body.items), "kinds": sorted(kinds)}


class FilmBody(BaseModel):
    html: str


@router.post("/film/inspect")
def inspect_film(body: FilmBody) -> dict[str, Any]:
    film = parse_film(body.html)
    clips = sum(len(t.clips) for t in film.tracks)
    return {"width": film.width, "height": film.height, "duration": film.duration(), "clips": clips}


# ------------------------------------------------------------------ board → timeline

#: Default layer length when a node has no in/out frames: one second at 30 fps.
_DEFAULT_LAYER_FRAMES = 30
#: Frames of the enter motion a wire records on its target layer.
_WIRE_MOTION_FRAMES = 8
#: Caps of the schema's own fields (TextSource.text, AssetRef).
_MAX_TEXT = 2000
_MAX_ASSET = 200
#: Node kinds that carry words; the other kinds are media.
_TEXT_KINDS = frozenset({"note", "text", "number", "data"})


def _as_float(value: Any) -> float | None:
    """*value* as a finite float, or None when it is missing, blank or not numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return None if number is None else round(number)


def _fraction(value: Any, extent: int) -> float:
    """*value* board pixels as a 0..1 fraction of *extent* (one side of the frame)."""
    number = _as_float(value)
    if number is None:
        return 0.0
    return min(1.0, max(0.0, number / extent))


def _node_asset(node: dict[str, Any]) -> str:
    """The node's media path from its asset field (asset/src/path/url), capped to the schema."""
    for key in ("asset", "src", "path", "url"):
        value = node.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:_MAX_ASSET]
    return ""


def _node_text(node: dict[str, Any], kind: str) -> str:
    """The node's words, or a short label when it has none (TextSource needs 1..2000 chars)."""
    text = node.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()[:_MAX_TEXT]
    return f"{kind} {str(node.get('id', '')).strip()}".strip()


def _node_span(index: int, node: dict[str, Any]) -> tuple[int, int]:
    """The node's [start, end) frames, defaulting a missing side from the node's order."""
    start = _as_int(node.get("start"))
    end = _as_int(node.get("end"))
    if start is None:
        start = index * _DEFAULT_LAYER_FRAMES if end is None else max(0, end - _DEFAULT_LAYER_FRAMES)
    start = max(0, start)
    if end is None:
        end = start + _DEFAULT_LAYER_FRAMES
    if end <= start:
        end = start + 1  # an inverted span is clamped; validate_board_timeline reports it
    return start, end


def _node_source(node: dict[str, Any], kind: str) -> TextSource | ImageSource | VideoSource | AudioSource:
    """The layer source for one board node.

    Text-like kinds carry their text. ``image``/``clip`` become an Image/Video source of their
    asset, and ``voice`` an Audio source only when it has one; a media node without an asset
    falls back to a text placeholder so it still becomes a layer instead of vanishing.
    """
    if kind in _TEXT_KINDS:
        return TextSource(text=_node_text(node, kind))
    asset = _node_asset(node)
    if kind == "image" and asset:
        return ImageSource(asset=asset)
    if kind == "clip" and asset:
        return VideoSource(asset=asset)
    if kind == "voice" and asset:
        return AudioSource(asset=asset)
    return TextSource(text=_node_text(node, kind))


def _unique_id(raw: str, seen: set[str]) -> str:
    """*raw* as a unique Layer id (1..64 chars), suffixed -2, -3… on a repeat."""
    base = raw.strip()[:64] or "node"
    candidate = base
    suffix = 2
    while candidate in seen:
        tail = f"-{suffix}"
        candidate = base[: 64 - len(tail)] + tail
        suffix += 1
    seen.add(candidate)
    return candidate


def board_to_timeline(
    nodes: list[dict[str, Any]],
    wires: list[dict[str, Any]],
    *,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
) -> Timeline:
    """Apply a canvas board to a :class:`Timeline`: every node is a layer, every wire a hint.

    Each node becomes one :class:`Layer` spanning its in/out frames (``start``/``end``). A
    missing side defaults from the node's order on the board (30 frames per node), and an
    inverted or negative span is clamped - :func:`validate_board_timeline` reports those on
    the original board. The kind picks the source: text-like kinds (note/text/number/data)
    carry the node text as a :class:`TextSource`, ``image``/``clip`` become an
    :class:`ImageSource`/:class:`VideoSource` of the node's asset path, and ``voice`` an
    :class:`AudioSource` only when it has an asset; a media node without one keeps a text
    placeholder layer instead of disappearing. Duplicate ids are suffix-uniqued.

    The board x/y (pixels) is normalised into the frame - fractions of ``width``/``height``,
    clamped to 0..1, anchored top-left like the board card - so the layout is only as exact
    as the planning board itself. Wires carry no type: a wire into a node records a generic
    8-frame fade-in ``enter`` motion on that node's layer (the transition hint the Layer
    schema supports); any other wire metadata is ignored.

    Args:
        nodes: Board nodes (id, kind, x, y, text, start, end, asset…).
        wires: Board connections (source, target).
        fps: Frame rate, clamped to the schema's 1..120.
        width: Frame width, clamped to 16..7680 and rounded down to even.
        height: Frame height, same rules.

    Returns:
        The composed Timeline; an empty board yields an empty timeline of one frame.
    """
    rate = max(1, min(120, fps))
    frame_w = min(7680, max(16, width - width % 2))
    frame_h = min(7680, max(16, height - height % 2))
    wire_targets = {str(w.get("target", "")).strip() for w in wires}
    seen: set[str] = set()
    layers: list[Layer] = []
    for index, node in enumerate(nodes):
        kind = str(node.get("kind") or "note").strip() or "note"
        start, end = _node_span(index, node)
        node_id = str(node.get("id", "")).strip()
        layers.append(
            Layer(
                id=_unique_id(node_id or f"node-{index}", seen),
                start_f=start,
                end_f=end,
                z=index,
                source=_node_source(node, kind),
                transform=Transform(
                    x=_fraction(node.get("x"), frame_w),
                    y=_fraction(node.get("y"), frame_h),
                    anchor=(0.0, 0.0),
                ),
                enter=Motion(type="fade", frames=_WIRE_MOTION_FRAMES) if node_id in wire_targets else None,
            )
        )
    duration_f = max(1, max((layer.end_f for layer in layers), default=0))
    return Timeline(fps=rate, width=frame_w, height=frame_h, duration_f=duration_f, layers=layers)


def validate_board_timeline(nodes: list[dict[str, Any]], wires: list[dict[str, Any]]) -> list[str]:
    """Check a canvas board before :func:`board_to_timeline`, returning readable errors.

    Reports nodes without an id, duplicate ids, inverted frame spans (``end <= start``)
    and wires whose source or target names no node. An empty list means the board
    applies without repairs.
    """
    errors: list[str] = []
    ids: set[str] = set()
    for index, node in enumerate(nodes):
        node_id = str(node.get("id", "")).strip()
        if not node_id:
            errors.append(f"node {index} has no id")
            continue
        if node_id in ids:
            errors.append(f"duplicate node id {node_id!r}")
        ids.add(node_id)
        start = _as_int(node.get("start"))
        end = _as_int(node.get("end"))
        if start is not None and end is not None and end <= start:
            errors.append(f"node {node_id!r} has inverted frames: end {end} <= start {start}")
    for wire in wires:
        source = str(wire.get("source", "")).strip()
        target = str(wire.get("target", "")).strip()
        for side, ref in (("source", source), ("target", target)):
            if ref not in ids:
                errors.append(f"wire {source or '?'} -> {target or '?'}: {side} {ref!r} is not a node")
    return errors


class TimelineBoardBody(BaseModel):
    nodes: list[dict[str, Any]] = []
    wires: list[dict[str, Any]] = []
    fps: int = 30
    width: int = 1920
    height: int = 1080


@editors_router.post("/to-timeline")
def canvas_to_timeline_endpoint(body: TimelineBoardBody) -> dict[str, Any]:
    """Apply a canvas board to a Timeline; ``errors`` lists what the board had to repair."""
    timeline = board_to_timeline(body.nodes, body.wires, fps=body.fps, width=body.width, height=body.height)
    return {
        "timeline": timeline.model_dump(mode="json"),
        "errors": validate_board_timeline(body.nodes, body.wires),
    }
