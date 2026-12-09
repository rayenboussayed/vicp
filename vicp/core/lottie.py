"""Minimal pure-Python Lottie evaluator.

Reads the subset of the Lottie (Bodymovin) JSON format needed to turn one
animation into one frame of an :class:`~vicp.core.svg_scene.SvgNode` tree:
canvas size and frame range, shape / solid / null layers, the layer transform
and simple shape items (ellipse, rectangle, star, polystar, path) painted by a
flat fill, the first stop of a gradient or a stroke, group transforms and
layer parenting.

Deliberate limitations, so the implementation stays small:

* keyframes interpolate linearly - Lottie's bezier easing handles (``i``/``o``)
  are ignored, while hold keyframes (``h``) are honoured;
* masks, mattes and effects are not evaluated;
* trim paths (``tm``) are ignored: a trimmed stroke is drawn whole;
* gradient fills (``gf``) are approximated by their first colour stop;
* star / polystar roundness (``os`` / ``is``) is ignored and corners stay sharp;
* path morphing is not interpolated: the covering keyframe's path is used;
* fill alpha is dropped (the RGB components become an ``#rrggbb`` colour);
* malformed shape items are skipped instead of failing the whole frame.

Pure Python: no dependency beyond the standard library and the package's own
:mod:`~vicp.core.svg_scene` tree, so every frame is a plain function of the
animation data and the frame number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .svg_scene import SvgNode, circle, group, path, rect, svg

# Lottie layer types this evaluator keeps; every other kind is skipped.
SHAPE_LAYER = 4
SOLID_LAYER = 1
NULL_LAYER = 3
_LAYER_KINDS = frozenset({SHAPE_LAYER, SOLID_LAYER, NULL_LAYER})
_REQUIRED_KEYS = ("w", "h", "fr", "ip", "op", "layers")


@dataclass
class LottieLayer:
    """One Lottie layer kept by :func:`parse_lottie`.

    Attributes:
        name: Layer name (``nm``), empty when absent.
        kind: Lottie layer type: shape 4, solid 1 or null 3.
        in_frame: First frame the layer is visible on (inclusive).
        out_frame: First frame after the layer (exclusive).
        transform: Raw ``ks`` transform object, evaluated by :func:`layer_transform`.
        shapes: Raw shape items; solid layers hold one synthetic
            ``{"ty": "solid", "sw": width, "sh": height, "sc": colour}`` item.
        index: Position of the layer in the source ``layers`` list, kept so
            ``parent`` references stay valid even when layers are skipped.
        parent: Source index of the parent layer (``parent``), or ``None``.
    """

    name: str
    kind: int
    in_frame: int
    out_frame: int
    transform: dict[str, Any]
    shapes: list[dict[str, Any]]
    index: int = -1
    parent: int | None = None


@dataclass
class LottieAnimation:
    """A parsed Lottie animation.

    Attributes:
        width: Canvas width in pixels (``w``).
        height: Canvas height in pixels (``h``).
        fps: Frame rate (``fr``).
        in_frame: First frame of the composition (``ip``).
        out_frame: Frame after the last one (``op``).
        layers: Kept layers, topmost first as in the source file.
    """

    width: int
    height: int
    fps: float
    in_frame: int
    out_frame: int
    layers: list[LottieLayer]


def _number(value: Any) -> float:
    """``value`` as a float, rejecting booleans and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {type(value).__name__}")
    return float(value)


def _optional_int(value: Any) -> int | None:
    """``value`` as an int, or ``None`` when it is missing or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _as_list(value: Any) -> list[Any]:
    """``value`` wrapped in a list unless it already is one."""
    return value if isinstance(value, list) else [value]


def _values(value: Any) -> list[float]:
    """A Lottie value array as floats (a bare number becomes a one-item array)."""
    return [_number(item) for item in _as_list(value)]


def _time(keyframe: dict[str, Any]) -> float:
    """Frame number of ``keyframe`` (``t``), defaulting to 0."""
    return _number(keyframe.get("t", 0))


def _start_values(keyframe: dict[str, Any]) -> list[float]:
    """The keyframe's start value ``s`` as floats."""
    if "s" not in keyframe:
        raise ValueError("Lottie keyframe is missing its start value 's'")
    return _values(keyframe["s"])


def _end_values(keyframe: dict[str, Any], following: dict[str, Any]) -> list[float]:
    """The keyframe's end value ``e``, falling back to the next keyframe's ``s``."""
    end = keyframe.get("e")
    if end is None or end == []:
        end = following.get("s")
    if end is None:
        raise ValueError("Lottie keyframe has no end value 'e' and the next one has no 's'")
    return _values(end)


def _collapse(values: list[float]) -> float | list[float]:
    """Single-component values as a float, vectors as a list."""
    return values[0] if len(values) == 1 else values


def _sample_keyframes(keyframes: list[dict[str, Any]], frame: int) -> float | list[float]:
    """Linearly interpolate a keyframe list at ``frame``, clamped at both ends."""
    times = [_time(keyframe) for keyframe in keyframes]
    if frame <= times[0]:
        return _collapse(_start_values(keyframes[0]))
    for index in range(len(keyframes) - 1):
        start, end = times[index], times[index + 1]
        if not start <= frame < end:
            continue
        first = _start_values(keyframes[index])
        if keyframes[index].get("h"):
            return _collapse(first)
        last = _end_values(keyframes[index], keyframes[index + 1])
        ratio = (frame - start) / (end - start)
        interpolated = [a + (b - a) * ratio for a, b in zip(first, last, strict=False)]
        return _collapse(interpolated + first[len(interpolated) :])
    return _collapse(_start_values(keyframes[-1]))


def _sample(value: Any, frame: int) -> float | list[float]:
    """Evaluate a Lottie property: a number, a static value or a keyframe list."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, list):
        return _values(value)
    if not isinstance(value, dict):
        raise ValueError(f"expected a number or a Lottie property object, got {type(value).__name__}")
    key = value.get("k")
    if isinstance(key, (int, float)) and not isinstance(key, bool):
        return float(key)
    if not isinstance(key, list):
        raise ValueError("Lottie property 'k' must be a number or a list")
    if key and isinstance(key[0], dict):
        return _sample_keyframes(key, frame)
    return _values(key)


def keyframed(value: Any, frame: int) -> float:
    """Evaluate one Lottie property at ``frame`` as a scalar.

    ``value`` is either a plain number, a static property ``{"a": 0, "k": ...}``
    or an animated property ``{"a": 1, "k": [{"t": ..., "s": [...], "e": [...]}, ...]}``.
    Keyframes are joined by linear interpolation from ``s`` to ``e`` (or to the
    next keyframe's ``s`` when ``e`` is absent); Lottie's bezier easing handles
    are deliberately ignored. Outside the keyframe range the result is clamped
    to the first or last value.

    Vector properties return their first component; :func:`layer_transform`
    evaluates every component.

    Raises:
        ValueError: ``value`` is not a number or Lottie property, or its
            keyframes are malformed.
    """
    sampled = _sample(value, frame)
    if isinstance(sampled, float):
        return sampled
    if not sampled:
        raise ValueError("Lottie property has no value")
    return sampled[0]


def _vector(value: Any, frame: int) -> list[float]:
    """Evaluate a Lottie property at ``frame`` keeping every component."""
    sampled = _sample(value, frame)
    return [sampled] if isinstance(sampled, float) else sampled


def _component(values: list[float], index: int, default: float) -> float:
    """``values[index]``, or ``default`` when the vector is shorter."""
    return values[index] if index < len(values) else default


def _transform_values(ks: dict[str, Any], frame: int) -> dict[str, float]:
    """Evaluate a Lottie transform object (a layer's ``ks`` or a group's ``tr``) at ``frame``.

    Reads ``p`` (position), ``s`` (scale in percent), ``r`` (rotation in
    degrees), ``o`` (opacity, 0-100) and ``a`` (anchor point), with Lottie's
    defaults for the missing ones.
    """
    position = _vector(ks.get("p", [0, 0]), frame)
    scale = _vector(ks.get("s", [100, 100]), frame)
    anchor = _vector(ks.get("a", [0, 0]), frame)
    scale_x = _component(scale, 0, 100.0)
    return {
        "x": _component(position, 0, 0.0),
        "y": _component(position, 1, 0.0),
        "scale_x": scale_x,
        "scale_y": _component(scale, 1, scale_x),
        "rotation": keyframed(ks.get("r", 0), frame),
        "opacity": keyframed(ks.get("o", 100), frame),
        "anchor_x": _component(anchor, 0, 0.0),
        "anchor_y": _component(anchor, 1, 0.0),
    }


def layer_transform(layer: LottieLayer, frame: int) -> dict[str, float]:
    """Evaluate a layer's transform at ``frame``.

    Returns:
        Flat scalar keys: ``x``/``y`` (position), ``scale_x``/``scale_y``
        (percent), ``rotation`` (degrees), ``opacity`` (0-100) and
        ``anchor_x``/``anchor_y``.
    """
    return _transform_values(layer.transform, frame)


def parse_lottie(data: dict[str, Any]) -> LottieAnimation:
    """Validate and read a Lottie animation.

    Keeps shape (``ty`` 4), solid (1) and null (3) layers and silently skips
    every other layer kind. Solid layers carry their rectangle as a synthetic
    shape item so :func:`render_frame` needs no special case per layer field.

    Raises:
        ValueError: ``data`` is not an object, a required top-level key
            (``w``, ``h``, ``fr``, ``ip``, ``op``, ``layers``) is missing, the
            frame rate is not positive, the layers are not a list, or a layer
            is not an object.
    """
    if not isinstance(data, dict):
        raise ValueError(f"Lottie animation must be an object, got {type(data).__name__}")
    missing = [key for key in _REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"Lottie animation is missing required key(s): {', '.join(missing)}")
    raw_layers = data["layers"]
    if not isinstance(raw_layers, list):
        raise ValueError("Lottie 'layers' must be a list")
    fps = _number(data["fr"])
    if fps <= 0:
        raise ValueError(f"Lottie frame rate 'fr' must be positive, got {fps}")
    in_frame = int(_number(data["ip"]))
    out_frame = int(_number(data["op"]))
    layers: list[LottieLayer] = []
    for index, raw in enumerate(raw_layers):
        if not isinstance(raw, dict):
            raise ValueError(f"Lottie layer {index} must be an object")
        kind_value = raw.get("ty")
        if isinstance(kind_value, bool) or not isinstance(kind_value, (int, float)):
            continue
        kind = int(kind_value)
        if kind not in _LAYER_KINDS:
            continue
        ks = raw.get("ks")
        transform: dict[str, Any] = dict(ks) if isinstance(ks, dict) else {}
        raw_shapes = raw.get("shapes")
        shapes = [item for item in raw_shapes if isinstance(item, dict)] if isinstance(raw_shapes, list) else []
        if kind == SOLID_LAYER:
            shapes = [{"ty": "solid", "sw": raw.get("sw", 0), "sh": raw.get("sh", 0), "sc": raw.get("sc", "#000000")}]
        layers.append(
            LottieLayer(
                name=str(raw.get("nm", "")),
                kind=kind,
                in_frame=int(_number(raw.get("ip", in_frame))),
                out_frame=int(_number(raw.get("op", out_frame))),
                transform=transform,
                shapes=shapes,
                index=index,
                parent=_optional_int(raw.get("parent")),
            )
        )
    return LottieAnimation(
        width=int(_number(data["w"])),
        height=int(_number(data["h"])),
        fps=fps,
        in_frame=in_frame,
        out_frame=out_frame,
        layers=layers,
    )


def _num(value: float) -> str:
    """Compact deterministic number for SVG attributes (never ``-0``).

    Rounded to six decimals first so floating-point noise from trigonometry
    (``cos(90deg)`` is not exactly 0) never leaks into the markup.
    """
    text = f"{round(value, 6):g}"
    return "0" if text == "-0" else text


def _pair(point: tuple[float, float]) -> str:
    """``x y`` attribute fragment for ``point``."""
    return f"{_num(point[0])} {_num(point[1])}"


def _point(values: list[float]) -> tuple[float, float]:
    """First two components of ``values`` as an ``(x, y)`` pair."""
    return (_component(values, 0, 0.0), _component(values, 1, 0.0))


def _hex(components: list[float]) -> str:
    """Normalised RGB components as an ``#rrggbb`` colour, clamped and alpha-free."""
    channels = [round(min(1.0, max(0.0, _component(components, index, 0.0))) * 255) for index in range(3)]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def _color(value: Any, frame: int) -> str:
    """Lottie's normalised RGBA array as an ``#rrggbb`` colour (alpha dropped)."""
    return _hex(_vector(value, frame))


def _gradient_stop(item: dict[str, Any], frame: int) -> str | None:
    """First colour stop of a gradient item as ``#rrggbb``, or ``None`` when it has none."""
    gradient = item.get("g")
    if not isinstance(gradient, dict):
        return None
    values = _vector(gradient.get("k", []), frame)
    # Each stop is an offset followed by RGB(A); the first colour starts at index 1.
    return _hex(values[1:4]) if len(values) >= 4 else None


def _fill(items: list[dict[str, Any]], frame: int, inherited: str) -> str:
    """Paint of the first fill or gradient item in ``items``, else ``inherited``.

    A gradient fill (``gf``) is approximated by its first colour stop; its
    geometry and remaining stops are ignored.
    """
    for item in items:
        kind = item.get("ty")
        try:
            if kind == "fl":
                return _color(item.get("c", [0, 0, 0]), frame)
            if kind == "gf":
                stop = _gradient_stop(item, frame)
                if stop is not None:
                    return stop
        except ValueError:
            continue
    return inherited


def _stroke(items: list[dict[str, Any]], frame: int) -> tuple[str, float] | None:
    """Colour and width of the first stroke item in ``items``, or ``None``."""
    for item in items:
        if item.get("ty") != "st":
            continue
        try:
            return _color(item.get("c", [0, 0, 0]), frame), keyframed(item.get("w", 1), frame)
        except ValueError:
            return None
    return None


def _stroke_node(node: SvgNode, stroke: tuple[str, float] | None) -> SvgNode:
    """Apply a stroke colour and width to ``node`` (a no-op without a stroke)."""
    if stroke is not None:
        colour, width = stroke
        node.attrs["stroke"] = colour
        node.attrs["stroke-width"] = _num(width)
    return node


def _ellipse(item: dict[str, Any], frame: int, fill: str) -> SvgNode:
    """Lottie ellipse item as a circle (equal radii) or an ``<ellipse>``."""
    centre = _vector(item.get("p", [0, 0]), frame)
    size = _vector(item.get("s", [0, 0]), frame)
    cx, cy = _point(centre)
    rx, ry = _component(size, 0, 0.0) / 2, _component(size, 1, 0.0) / 2
    if abs(rx - ry) < 1e-9:
        return circle(cx, cy, rx, fill=fill)
    return SvgNode("ellipse", {"cx": str(cx), "cy": str(cy), "rx": str(rx), "ry": str(ry), "fill": fill})


def _rectangle(item: dict[str, Any], frame: int, fill: str) -> SvgNode:
    """Lottie rectangle item (centred position and size) as a ``<rect>``."""
    centre = _vector(item.get("p", [0, 0]), frame)
    size = _vector(item.get("s", [0, 0]), frame)
    width, height = _component(size, 0, 0.0), _component(size, 1, 0.0)
    radius = keyframed(item.get("r", 0), frame)
    return rect(
        _component(centre, 0, 0.0) - width / 2,
        _component(centre, 1, 0.0) - height / 2,
        width,
        height,
        fill=fill,
        rx=radius if radius > 0 else None,
    )


def _star(item: dict[str, Any], frame: int, fill: str, *, polygon: bool) -> SvgNode:
    """Lottie star (``sr``) or polystar (``sy``) item as a closed ``<path>``.

    Vertices alternate between the outer and inner radius for a star; a polygon
    keeps only the outer one. Roundness (``os`` / ``is``) is ignored, so every
    corner stays sharp.
    """
    centre = _point(_vector(item.get("p", [0, 0]), frame))
    rotation = keyframed(item.get("r", 0), frame)
    count = max(int(keyframed(item.get("pt", 5), frame)), 1)
    outer = keyframed(item.get("or", 0), frame)
    inner = 0.0 if polygon else keyframed(item.get("ir", outer), frame)
    steps = count if polygon else count * 2
    vertices: list[str] = []
    for index in range(steps):
        radius = outer if polygon or index % 2 == 0 else inner
        angle = math.radians(rotation - 90) + (2 * math.pi if polygon else math.pi) * index / count
        x = centre[0] + radius * math.cos(angle)
        y = centre[1] + radius * math.sin(angle)
        vertices.append(f"{'M' if index == 0 else 'L'} {_num(x)} {_num(y)}")
    return path(" ".join([*vertices, "Z"]), fill=fill, stroke="none", stroke_width=0)


def _covering_path(value: Any, frame: int) -> dict[str, Any]:
    """The static path object, or the keyframe covering ``frame`` (no morphing)."""
    data: Any = value.get("k") if isinstance(value, dict) and "k" in value else value
    if isinstance(data, list):
        keyframes = [keyframe for keyframe in data if isinstance(keyframe, dict)]
        covering = keyframes[0] if keyframes else {}
        for keyframe in keyframes:
            if _time(keyframe) <= frame:
                covering = keyframe
        start = covering.get("s")
        data = start[0] if isinstance(start, list) and start else {}
    if not isinstance(data, dict):
        raise ValueError("Lottie path shape has no path data")
    return data


def _offset(vertex: tuple[float, float], tangents: list[tuple[float, float]], index: int) -> tuple[float, float]:
    """``vertex`` plus the tangent at ``index`` (zero when there is none)."""
    tangent = tangents[index] if index < len(tangents) else (0.0, 0.0)
    return (vertex[0] + tangent[0], vertex[1] + tangent[1])


def _path_data(value: Any, frame: int) -> str:
    """SVG path data of a Lottie bezier path value, closed with ``Z`` when needed."""
    data = _covering_path(value, frame)
    vertices = [_point(_values(vertex)) for vertex in data.get("v", [])]
    if not vertices:
        return ""
    in_tangents = [_point(_values(point)) for point in data.get("i", [])]
    out_tangents = [_point(_values(point)) for point in data.get("o", [])]
    parts = [f"M {_pair(vertices[0])}"]
    for index in range(1, len(vertices)):
        control_1 = _offset(vertices[index - 1], out_tangents, index - 1)
        control_2 = _offset(vertices[index], in_tangents, index)
        parts.append(f"C {_pair(control_1)} {_pair(control_2)} {_pair(vertices[index])}")
    if data.get("c") and len(vertices) > 1:
        control_1 = _offset(vertices[-1], out_tangents, len(vertices) - 1)
        control_2 = _offset(vertices[0], in_tangents, 0)
        parts.append(f"C {_pair(control_1)} {_pair(control_2)} {_pair(vertices[0])}")
        parts.append("Z")
    return " ".join(parts)


def _path_node(item: dict[str, Any], frame: int, fill: str) -> SvgNode:
    """Lottie path item as a filled ``<path>`` with no stroke."""
    return path(_path_data(item.get("ks", {}), frame), fill=fill, stroke="none", stroke_width=0)


def _transform_attr(transform: dict[str, float]) -> str:
    """SVG transform list for an evaluated Lottie transform."""
    return (
        f"translate({_num(transform['x'])} {_num(transform['y'])}) "
        f"rotate({_num(transform['rotation'])}) "
        f"scale({_num(transform['scale_x'] / 100)} {_num(transform['scale_y'] / 100)}) "
        f"translate({_num(-transform['anchor_x'])} {_num(-transform['anchor_y'])})"
    )


#: SVG affine matrix ``a b c d e f``.
Matrix = tuple[float, float, float, float, float, float]


def _matrix(transform: dict[str, float]) -> Matrix:
    """Affine matrix of an evaluated Lottie transform (``translate rotate scale -anchor``)."""
    angle = math.radians(transform["rotation"])
    cos, sin = math.cos(angle), math.sin(angle)
    scale_x, scale_y = transform["scale_x"] / 100, transform["scale_y"] / 100
    a, b, c, d = cos * scale_x, sin * scale_x, -sin * scale_y, cos * scale_y
    e = transform["x"] - a * transform["anchor_x"] - c * transform["anchor_y"]
    f = transform["y"] - b * transform["anchor_x"] - d * transform["anchor_y"]
    return (a, b, c, d, e, f)


def _compose(outer: Matrix, inner: Matrix) -> Matrix:
    """Matrix product ``outer * inner`` (``inner`` applied first)."""
    a1, b1, c1, d1, e1, f1 = outer
    a2, b2, c2, d2, e2, f2 = inner
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _layer_transform_attr(layer: LottieLayer, by_index: dict[int, LottieLayer], frame: int) -> str:
    """SVG transform of ``layer``, composed with every ancestor when it is parented.

    Lottie's ``parent`` points at a layer index in the source file: parenting
    composes transforms (position, scale, rotation) down the chain, while
    opacity stays each layer's own. Missing parents and cycles are ignored.
    """
    transform = layer_transform(layer, frame)
    parent_index = layer.parent
    if parent_index is None or parent_index not in by_index or parent_index == layer.index:
        return _transform_attr(transform)
    matrix = _matrix(transform)
    seen = {layer.index}
    while parent_index is not None and parent_index in by_index and parent_index not in seen:
        seen.add(parent_index)
        parent = by_index[parent_index]
        matrix = _compose(_matrix(layer_transform(parent, frame)), matrix)
        parent_index = parent.parent
    return f"matrix({' '.join(_num(value) for value in matrix)})"


def _group_nodes(item: dict[str, Any], frame: int) -> list[SvgNode]:
    """Children of a Lottie group, wrapped in the group's ``tr`` transform when present."""
    raw_children = item.get("it")
    children = [child for child in raw_children if isinstance(child, dict)] if isinstance(raw_children, list) else []
    transform_item = next((child for child in children if child.get("ty") == "tr"), None)
    content = [child for child in children if child is not transform_item]
    nodes = _shape_nodes(content, frame)
    if transform_item is None:
        return nodes
    try:
        transform = _transform_values(transform_item, frame)
    except ValueError:
        return nodes
    return [group(nodes, transform=_transform_attr(transform), opacity=transform["opacity"] / 100)]


def _shape_nodes(items: list[dict[str, Any]], frame: int) -> list[SvgNode]:
    """Convert shape items to nodes, recursing into groups with their own styles.

    Fill, gradient and stroke items style the shapes of their own list. A
    malformed item (bad property value, unreadable path, ...) is skipped so one
    broken shape never fails the whole frame.
    """
    fill = _fill(items, frame, "none")
    stroke = _stroke(items, frame)
    nodes: list[SvgNode] = []
    for item in items:
        kind = item.get("ty")
        try:
            if kind == "gr":
                nodes.extend(_group_nodes(item, frame))
            elif kind == "el":
                nodes.append(_stroke_node(_ellipse(item, frame, fill), stroke))
            elif kind == "rc":
                nodes.append(_stroke_node(_rectangle(item, frame, fill), stroke))
            elif kind == "sh":
                nodes.append(_stroke_node(_path_node(item, frame, fill), stroke))
            elif kind == "sr":
                nodes.append(_stroke_node(_star(item, frame, fill, polygon=False), stroke))
            elif kind == "sy":
                polygon = keyframed(item.get("sy", 1), frame) == 2
                nodes.append(_stroke_node(_star(item, frame, fill, polygon=polygon), stroke))
            elif kind == "solid":
                nodes.append(
                    rect(
                        0,
                        0,
                        _number(item.get("sw", 0)),
                        _number(item.get("sh", 0)),
                        fill=str(item.get("sc", "#000000")),
                    )
                )
        except ValueError:
            continue
    return nodes


def render_frame(anim: LottieAnimation, frame: int) -> SvgNode:
    """Render one frame of ``anim`` as an ``<svg>`` tree.

    Only layers covering ``frame`` (``in_frame <= frame < out_frame``) appear,
    each as a ``<g>`` carrying its evaluated transform and opacity. Lottie
    lists the topmost layer first while SVG paints the last child on top, so
    layers are emitted in reverse order. A parented layer's transform is
    composed with its ancestors' before it is written.
    """
    by_index = {layer.index: layer for layer in anim.layers}
    children: list[SvgNode] = []
    for layer in reversed(anim.layers):
        if not layer.in_frame <= frame < layer.out_frame:
            continue
        children.append(
            group(
                _shape_nodes(layer.shapes, frame),
                transform=_layer_transform_attr(layer, by_index, frame),
                opacity=layer_transform(layer, frame)["opacity"] / 100,
            )
        )
    return svg(anim.width, anim.height, children)


def duration_s(anim: LottieAnimation) -> float:
    """Animation length in seconds (``(op - ip) / fr``)."""
    return (anim.out_frame - anim.in_frame) / anim.fps
