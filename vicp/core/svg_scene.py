"""SVG scene tree builder (fframes feature: SVG tree).

The Python analog of fframes' ``svgr!`` macro: small factory functions build an
:class:`SvgNode` tree (``svg`` -> ``group`` -> ``rect``/``circle``/``text``/``path``)
and :func:`render` serialises it to SVG markup. Pure Python with no framework
dependencies, so any frame of a programmatic video is just a tree like this.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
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


def _has_marker(value: str) -> bool:
    """Whether ``value`` contains a ``{...}`` interpolation marker."""
    start = value.find("{")
    return start != -1 and value.find("}", start + 1) != -1


def _is_static(node: SvgNode) -> bool:
    """Whether ``node`` and every descendant are free of interpolation markers."""
    if node.text is not None and _has_marker(node.text):
        return False
    if any(_has_marker(value) for value in node.attrs.values()):
        return False
    return all(_is_static(child) for child in node.children)


def static_hash(node: SvgNode) -> int:
    """Stable 64-bit hash of a fully static subtree's canonical markup.

    The digest is sha256 over the depth-0 rendering, truncated to its first 16 hex
    digits: deterministic across processes and Python versions, unlike ``hash()``.

    Raises:
        ValueError: if ``node`` or any descendant carries a ``{...}`` marker.
    """
    if not _is_static(node):
        raise ValueError("static_hash() needs a fully static subtree (no {...} markers)")
    return int(hashlib.sha256(render(node).encode("utf-8")).hexdigest()[:16], 16)


@dataclass
class RenderStats:
    """Counters for one or more :meth:`SubtreeCache.render` passes."""

    frames: int = 0
    nodes: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


def _indent(markup: str, levels: int) -> str:
    """Prefix every line of ``markup`` with ``levels`` indentation steps."""
    pad = "  " * levels
    return "\n".join(pad + line for line in markup.split("\n"))


class SubtreeCache:
    """LRU cache of rendered static subtrees, keyed by :func:`static_hash`.

    Markup is stored at depth 0 and re-indented by whichever parent reuses it, so an
    identical subtree hits wherever it sits in the tree. Dynamic subtrees (any
    ``{...}`` marker in their text or attributes, here or below) are never cached.
    """

    def __init__(self, max_entries: int = 1024) -> None:
        self._max_entries = max_entries
        self._entries: dict[int, str] = {}
        self._stats = RenderStats()

    def __len__(self) -> int:
        """Number of cached subtrees (never more than ``max_entries``)."""
        return len(self._entries)

    def get(self, node: SvgNode) -> str | None:
        """Cached depth-0 markup for ``node``, or ``None`` when absent or dynamic."""
        if not _is_static(node):
            return None
        key = static_hash(node)
        cached = self._entries.get(key)
        if cached is None:
            return None
        del self._entries[key]
        self._entries[key] = cached  # re-insert so it becomes the most recently used
        return cached

    def put(self, node: SvgNode, rendered: str) -> None:
        """Cache ``rendered`` (the depth-0 markup of ``node``), evicting the oldest entry."""
        if not _is_static(node):
            return
        key = static_hash(node)
        self._entries.pop(key, None)
        self._entries[key] = rendered
        while self._entries and len(self._entries) > self._max_entries:
            del self._entries[next(iter(self._entries))]

    def clear(self) -> None:
        """Drop every cached entry; the statistics keep accumulating."""
        self._entries.clear()

    def stats(self) -> RenderStats:
        """Snapshot of the counters, as a copy the caller may mutate."""
        return replace(self._stats)

    def render(self, node: SvgNode, stats: RenderStats | None = None) -> str:
        """Render ``node`` like :func:`render`, caching static subtrees and counting work."""
        targets = [self._stats] if stats is None else [self._stats, stats]
        for target in targets:
            target.frames += 1
        return self._render(node, targets)

    def _render(self, node: SvgNode, targets: list[RenderStats]) -> str:
        """Render one node at depth 0, delegating children so their subtrees can cache."""
        for target in targets:
            target.nodes += 1
        static = _is_static(node)
        if static:
            cached = self.get(node)
            if cached is not None:
                for target in targets:
                    target.cache_hits += 1
                return cached
            for target in targets:
                target.cache_misses += 1
        attrs = "".join(f" {name}={quoteattr(value)}" for name, value in node.attrs.items())
        if node.text is not None:
            markup = f"<{node.tag}{attrs}>{escape(node.text)}</{node.tag}>"
        elif not node.children:
            markup = f"<{node.tag}{attrs}/>"
        else:
            inner = "\n".join(_indent(self._render(child, targets), 1) for child in node.children)
            markup = f"<{node.tag}{attrs}>\n{inner}\n</{node.tag}>"
        if static:
            self.put(node, markup)
        return markup
