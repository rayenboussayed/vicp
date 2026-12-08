"""Compound clips / nested films (OpenFilm #14): a film as a clip of another film.

A :class:`NestedLayer` places an inner :class:`~vicp.core.schemas.Timeline` on an
outer one at ``at_f``, trimmed to ``duration_f`` outer frames and played at
``speed``. :func:`flatten` expands every nest into one flat timeline,
:func:`map_time` resolves an outer frame to the inner frame it shows,
:func:`validate` reports structural problems and :func:`to_dict` serialises a nest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vicp.core.schemas import Layer, Timeline


@dataclass
class NestedLayer:
    """An inner timeline placed on an outer one.

    ``duration_f`` is the length on the *outer* timeline (``None``: the whole inner
    timeline at ``speed``); ``speed`` above 1 plays the inner film faster, below 1
    slower. ``validate`` catches nonsensical values before they are expanded.
    """

    outer_id: str
    inner_timeline: Timeline
    at_f: int
    duration_f: int | None
    speed: float = 1.0


def _span(nested: NestedLayer) -> int:
    """Outer frames the nest covers; an invalid speed (see :func:`validate`) covers none."""
    if nested.duration_f is not None:
        return nested.duration_f
    if nested.speed <= 0:
        return 0
    return math.ceil(nested.inner_timeline.duration_f / nested.speed)


def map_time(nested: NestedLayer, outer_f: int) -> int | None:
    """Inner frame shown at ``outer_f``, or ``None`` when outside the nest.

    Inside the nest the inner frame is ``floor((outer_f - at_f) * speed)``; it is
    also ``None`` when a trim reaches past the end of the inner timeline.
    """
    if nested.speed <= 0 or outer_f < nested.at_f or outer_f >= nested.at_f + _span(nested):
        return None
    inner_f = math.floor((outer_f - nested.at_f) * nested.speed)
    return None if inner_f >= nested.inner_timeline.duration_f else inner_f


def _rescale(layer: Layer, nested: NestedLayer, start_f: int, end_f: int) -> Layer:
    """Re-time ``layer`` at the nest's speed and re-identify it under the nest."""
    speed = nested.speed
    return layer.model_copy(
        update={
            "id": f"{nested.outer_id}/{layer.id}",
            "start_f": start_f,
            "end_f": end_f,
            "keyframes": [k.model_copy(update={"f": round(k.f / speed)}) for k in layer.keyframes],
            "enter": layer.enter.model_copy(update={"frames": max(1, round(layer.enter.frames / speed))})
            if layer.enter
            else None,
            "exit": layer.exit.model_copy(update={"frames": max(1, round(layer.exit.frames / speed))})
            if layer.exit
            else None,
        }
    )


def flatten(outer: Timeline, nested: list[NestedLayer]) -> Timeline:
    """Expand every nest into ``outer`` and return one flat timeline.

    Each inner layer is shifted by ``at_f``, sped up by ``speed``, trimmed to the
    nest window and clamped to the outer duration; ids become
    ``"<outer_id>/<inner_id>"`` and keyframes/enter/exit are re-timed too. Layers
    left with no frames are dropped. Only layers are expanded: the inner
    timeline's transitions, audio and captions stay in the nested film.
    """
    layers: list[Layer] = list(outer.layers)
    for nest in nested:
        if nest.speed <= 0:
            continue
        start = max(0, nest.at_f)
        end = min(outer.duration_f, nest.at_f + _span(nest))
        for layer in nest.inner_timeline.layers:
            layer_start = max(start, nest.at_f + math.ceil(layer.start_f / nest.speed))
            layer_end = min(end, nest.at_f + math.ceil(layer.end_f / nest.speed))
            if layer_end > layer_start:
                layers.append(_rescale(layer, nest, layer_start, layer_end))
    return outer.model_copy(update={"layers": layers})


def validate(nested: list[NestedLayer], outer: Timeline) -> list[str]:
    """Return human-readable problems with ``nested`` on ``outer``; empty means valid."""
    errors: list[str] = []
    seen: set[str] = set()
    for nest in nested:
        if nest.outer_id in seen:
            errors.append(f"duplicate outer id: {nest.outer_id!r}")
        seen.add(nest.outer_id)
        if nest.at_f < 0:
            errors.append(f"nested {nest.outer_id!r} starts at negative frame {nest.at_f}")
        if nest.speed <= 0:
            errors.append(f"nested {nest.outer_id!r} has non-positive speed {nest.speed}")
        if nest.duration_f is not None and nest.duration_f <= 0:
            errors.append(f"nested {nest.outer_id!r} has non-positive duration {nest.duration_f}")
        end_f = nest.at_f + _span(nest)
        if nest.at_f >= 0 and (nest.at_f >= outer.duration_f or end_f > outer.duration_f):
            errors.append(
                f"nested {nest.outer_id!r} range {nest.at_f}..{end_f} "
                f"is outside the outer timeline (0..{outer.duration_f})"
            )
    return errors


def to_dict(n: NestedLayer) -> dict[str, object]:
    """Serialise ``n`` to a plain dict, the inner timeline via its pydantic dump."""
    return {
        "outer_id": n.outer_id,
        "inner_timeline": n.inner_timeline.model_dump(),
        "at_f": n.at_f,
        "duration_f": n.duration_f,
        "speed": n.speed,
    }
