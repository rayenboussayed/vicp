"""CSS-driven placement for film.html clips (OpenFilm #6/#7, pure Python side).

A film.html clip is positioned with CSS: ``left/top/width/height`` in pixels of the frame, a
``rotate``, and a 3D perspective transform (``translateZ``, ``rotateX``, ``rotateY``). This module
converts the fraction-based geometry of :class:`~vicp.core.schemas.Transform` into those CSS values,
renders them as a ``style`` declaration and injects them into a clip snippet. It is pure data and
string work - the browser that consumes the CSS lives in the film.html renderer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from vicp.core.schemas import Layer

_PX_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)px$")
_TAG_RE = re.compile(r"""<([A-Za-z][\w:-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>""", re.DOTALL)
_STYLE_ATTR_RE = re.compile(r"""\s+style\s*=\s*(?:"[^"]*"|'[^']*')""", re.DOTALL)

# Perspective of the 3D camera: strong enough to read depth, weak enough not to warp flat cards.
PERSPECTIVE_PX = 1000.0


@dataclass
class CssPlacement:
    """CSS values of one clip.

    Attributes:
        left: Distance of the clip's left edge from the frame's left edge, e.g. ``"120px"``.
        top: Distance of the clip's top edge from the frame's top edge.
        width: Clip width.
        height: Clip height.
        rotate: In-plane rotation, e.g. ``"15deg"``.
        z: Depth in the perspective camera, in pixels (positive is towards the viewer).
        rx: Tilt around the horizontal axis, in degrees.
        ry: Turn around the vertical axis, in degrees.
        opacity: Opacity in ``[0, 1]``.
    """

    left: str
    top: str
    width: str
    height: str
    rotate: str
    z: float
    rx: float
    ry: float
    opacity: float


def _num(value: float) -> str:
    """Format ``value`` as a short CSS number: up to three decimals, no trailing zeros."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _px(value: float) -> str:
    """Format ``value`` as a CSS px length."""
    return f"{_num(value)}px"


def placement(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    frame_w: int,
    frame_h: int,
    rotate: float = 0.0,
    z: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
    opacity: float = 1.0,
) -> CssPlacement:
    """Convert normalised clip geometry into CSS values in pixels.

    Args:
        x: Left edge as a fraction of the frame width.
        y: Top edge as a fraction of the frame height.
        w: Width as a fraction of the frame width.
        h: Height as a fraction of the frame height.
        frame_w: Frame width in pixels.
        frame_h: Frame height in pixels.
        rotate: In-plane rotation in degrees.
        z: Depth in the perspective camera, in pixels.
        rx: Tilt around the horizontal axis, in degrees.
        ry: Turn around the vertical axis, in degrees.
        opacity: Opacity in ``[0, 1]`` (kept as given; :func:`validate` reports it).

    Returns:
        The CSS placement of the clip.
    """
    return CssPlacement(
        left=_px(x * frame_w),
        top=_px(y * frame_h),
        width=_px(w * frame_w),
        height=_px(h * frame_h),
        rotate=f"{_num(rotate)}deg",
        z=z,
        rx=rx,
        ry=ry,
        opacity=opacity,
    )


def to_style(p: CssPlacement) -> str:
    """Render ``p`` as the contents of a clip's ``style`` attribute."""
    return (
        f"left: {p.left}; top: {p.top}; width: {p.width}; height: {p.height}; "
        f"transform: translateZ({_num(p.z)}px) rotateX({_num(p.rx)}deg) rotateY({_num(p.ry)}deg) rotate({p.rotate}); "
        f"transform-style: preserve-3d; perspective: {_num(PERSPECTIVE_PX)}px; opacity: {_num(p.opacity)}"
    )


def from_layer(layer: Layer, frame_w: int, frame_h: int) -> CssPlacement:
    """CSS placement for one Timeline ``layer`` on a ``frame_w`` x ``frame_h`` frame.

    ``width``/``height`` default to the whole frame when the transform leaves them unset.
    ``anchor`` and ``scale`` are applied by the renderer (CSS ``transform-origin``), so they are
    not baked into the placement. The depth is the layer's stacking ``z`` plus the transform's
    own 3D ``z``; ``rotation_x``/``rotation_y`` become the ``rotateX``/``rotateY`` of the same
    perspective transform.
    """
    tr = layer.transform
    return placement(
        tr.x,
        tr.y,
        tr.width if tr.width is not None else 1.0,
        tr.height if tr.height is not None else 1.0,
        frame_w=frame_w,
        frame_h=frame_h,
        rotate=tr.rotation,
        z=float(layer.z) + tr.z,
        rx=tr.rotation_x,
        ry=tr.rotation_y,
        opacity=tr.opacity,
    )


def validate(p: CssPlacement) -> list[str]:
    """Check ``p`` and return readable errors (empty when valid).

    Only the px fields and the opacity range are checked; ``rotate``, ``z``, ``rx`` and ``ry`` are
    passed through to CSS as-is.
    """
    errors = [
        f"{name} is not a px value: {value!r}"
        for name, value in (("left", p.left), ("top", p.top), ("width", p.width), ("height", p.height))
        if _PX_RE.fullmatch(value) is None
    ]
    if not 0.0 <= p.opacity <= 1.0:
        errors.append(f"opacity must be within [0, 1], got {p.opacity}")
    return errors


def apply_to_clip_html(clip_html: str, p: CssPlacement) -> str:
    """Set ``p`` as the ``style`` of the first element in a clip snippet.

    An existing ``style`` attribute is replaced; otherwise one is appended to the element's
    attributes. Text before and after the element is preserved.

    Raises:
        ValueError: ``clip_html`` contains no element to style.
    """
    match = _TAG_RE.search(clip_html)
    if match is None:
        raise ValueError("clip HTML has no element to style")
    name, attrs = match.group(1), _STYLE_ATTR_RE.sub("", match.group(2))
    self_closing = attrs.rstrip().endswith("/")
    attrs = attrs.rstrip().removesuffix("/").rstrip()
    tag = f'<{name}{attrs} style="{to_style(p)}"{" /" if self_closing else ""}>'
    return clip_html[: match.start()] + tag + clip_html[match.end() :]
