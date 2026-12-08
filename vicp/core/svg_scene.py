"""SVG scene tree builder (fframes feature: SVG tree).

The Python analog of fframes' ``svgr!`` macro: small factory functions build an
:class:`SvgNode` tree (``svg`` -> ``group`` -> ``rect``/``circle``/``text``/``path``)
and :func:`render` serialises it to SVG markup. Pure Python with no framework
dependencies, so any frame of a programmatic video is just a tree like this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from xml.sax.saxutils import escape, quoteattr

# Attribute names whose values must parse as numbers (checked by validate).
_NUMERIC_ATTRS = frozenset({"x", "y", "width", "height", "rx", "cx", "cy", "r", "font-size", "opacity", "stroke-width"})


@dataclass
class SvgNode:
    """One element of an SVG scene tree.

    Attributes:
        tag: Element name (``svg``, ``g``, ``rect``, ...).
        attrs: Serialised attributes; numeric values are stored as strings.
        children: Nested elements, painted in order.
        text: Text content for leaf elements such as ``text``.
    """

    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[SvgNode] = field(default_factory=list)
    text: str | None = None


def _attrs(**values: str | int | float | None) -> dict[str, str]:
    """Serialise keyword attributes, dropping ``None`` and mapping ``_`` to ``-``."""
    return {name.replace("_", "-"): str(value) for name, value in values.items() if value is not None}


def svg(width: int, height: int, children: list[SvgNode]) -> SvgNode:
    """Root ``<svg>`` node for a ``width`` x ``height`` user-unit canvas."""
    attrs = {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    }
    return SvgNode("svg", attrs, list(children))


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = "none",
    stroke: str | None = None,
    stroke_width: float | None = None,
    rx: float | None = None,
) -> SvgNode:
    """Axis-aligned rectangle at ``(x, y)`` sized ``w`` x ``h``; ``rx`` rounds the corners."""
    return SvgNode(
        "rect",
        _attrs(x=x, y=y, width=w, height=h, fill=fill, stroke=stroke, stroke_width=stroke_width, rx=rx),
    )


def circle(
    cx: float,
    cy: float,
    r: float,
    *,
    fill: str = "none",
    stroke: str | None = None,
    stroke_width: float | None = None,
) -> SvgNode:
    """Circle centred on ``(cx, cy)`` with radius ``r``."""
    return SvgNode("circle", _attrs(cx=cx, cy=cy, r=r, fill=fill, stroke=stroke, stroke_width=stroke_width))


def text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 16,
    fill: str = "#000",
    anchor: str | None = None,
) -> SvgNode:
    """Text element whose baseline starts at ``(x, y)``; ``anchor`` maps to ``text-anchor``."""
    return SvgNode("text", _attrs(x=x, y=y, font_size=size, fill=fill, text_anchor=anchor), text=content)


def group(children: list[SvgNode], *, transform: str | None = None, opacity: float | None = None) -> SvgNode:
    """Container that applies ``transform``/``opacity`` to its children."""
    return SvgNode("g", _attrs(transform=transform, opacity=opacity), list(children))


def path(d: str, *, fill: str = "none", stroke: str = "#000", stroke_width: float = 1) -> SvgNode:
    """Arbitrary ``d`` path data (the SVG mini-language) drawn with a stroke."""
    return SvgNode("path", _attrs(d=d, fill=fill, stroke=stroke, stroke_width=stroke_width))


def render(node: SvgNode) -> str:
    """Serialise ``node`` to SVG markup, XML-escaping text and attribute values."""
    return _render(node, 0)


def _render(node: SvgNode, depth: int) -> str:
    """Serialise one node and its subtree, indented by ``depth`` levels."""
    pad = "  " * depth
    attrs = "".join(f" {name}={quoteattr(value)}" for name, value in node.attrs.items())
    if node.text is not None:
        return f"{pad}<{node.tag}{attrs}>{escape(node.text)}</{node.tag}>"
    if not node.children:
        return f"{pad}<{node.tag}{attrs}/>"
    inner = "\n".join(_render(child, depth + 1) for child in node.children)
    return f"{pad}<{node.tag}{attrs}>\n{inner}\n{pad}</{node.tag}>"


def validate(node: SvgNode) -> list[str]:
    """Return errors for empty tags and non-numeric numeric attributes, recursively."""
    errors: list[str] = []
    if not node.tag:
        errors.append("node has an empty tag")
    for name, value in node.attrs.items():
        if name in _NUMERIC_ATTRS:
            try:
                float(value)
            except ValueError:
                errors.append(f"<{node.tag}> attribute {name!r} is not numeric: {value!r}")
    for child in node.children:
        errors.extend(validate(child))
    return errors
