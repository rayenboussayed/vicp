"""Remotion-style scene components as pure-Python SVG builders (OpenMontage #61).

The Python side of OpenMontage's Remotion scene library: each component builds one
frame as an :class:`~vicp.core.svg_scene.SvgNode` tree - a text card, a statistic, a
bar chart, a caption, a schematic talking head or letterbox bars - and :func:`fade`
wraps any of them in an opacity group. The Node/React runtime stays out of scope:
these compose with the rest of vicp's frame code and serialise through
:func:`vicp.core.svg_scene.render`.
"""

from __future__ import annotations

from vicp.core.svg_scene import SvgNode, circle, group, path, rect, svg
from vicp.core.svg_scene import text as svg_text

_BG = "#101418"
_FG = "#f5f7fa"
_MUTED = "#9aa4b2"
_PANEL = "#1b232c"
_MAX_LABEL = 12


def _n(value: float) -> int | float:
    """Round a computed coordinate, returning an int when exact so the markup stays short."""
    rounded = round(value, 2)
    return int(rounded) if rounded == int(rounded) else rounded


def _short(label: str) -> str:
    """Trim a bar label to what fits under one bar, keeping its meaningful start."""
    return label if len(label) <= _MAX_LABEL else label[: _MAX_LABEL - 1] + "…"


def text_card(
    title: str, subtitle: str = "", *, width: int = 1080, height: int = 1920, accent: str = "#ff5a36"
) -> SvgNode:
    """Title and optional subtitle centred on a dark card with an accent rule above them.

    Each line is drawn on one line (no wrapping); sizes scale from the shorter frame
    side so the same card reads at any resolution.
    """
    unit = min(width, height)
    title_size = unit * 0.075
    subtitle_size = unit * 0.038
    center = width / 2
    title_y = height * 0.46
    children = [
        rect(0, 0, width, height, fill=_BG),
        rect(
            _n(center - unit * 0.055),
            _n(title_y - title_size * 1.9),
            _n(unit * 0.11),
            _n(unit * 0.008),
            fill=accent,
            rx=_n(unit * 0.004),
        ),
        svg_text(_n(center), _n(title_y), title, size=_n(title_size), fill=_FG, anchor="middle"),
    ]
    if subtitle:
        children.append(
            svg_text(
                _n(center),
                _n(title_y + subtitle_size * 2.1),
                subtitle,
                size=_n(subtitle_size),
                fill=_MUTED,
                anchor="middle",
            )
        )
    return svg(width, height, children)


def stat_card(label: str, value: str, *, width: int = 1080, height: int = 1920) -> SvgNode:
    """One big number with its label underneath, centred on a dark card."""
    unit = min(width, height)
    value_size = unit * 0.17
    label_size = unit * 0.042
    center = width / 2
    value_y = height * 0.5
    return svg(
        width,
        height,
        [
            rect(0, 0, width, height, fill=_BG),
            svg_text(_n(center), _n(value_y), value, size=_n(value_size), fill=_FG, anchor="middle"),
            svg_text(
                _n(center),
                _n(value_y + label_size * 2.2),
                label,
                size=_n(label_size),
                fill=_MUTED,
                anchor="middle",
            ),
        ],
    )


def bar_chart(
    values: list[float],
    labels: list[str] | None = None,
    *,
    width: int = 1080,
    height: int = 700,
    color: str = "#4c8bf5",
) -> SvgNode:
    """Normalised bars over a baseline, optionally labelled under each bar.

    Bars scale to the largest value; negative values draw no bar. Labels pair with
    values in order (extra labels are ignored) and are trimmed to fit under a bar.
    """
    pad_x = width * 0.06
    pad_top = height * 0.08
    pad_bottom = height * 0.18 if labels else height * 0.08
    plot_w = width - 2 * pad_x
    plot_h = height - pad_top - pad_bottom
    baseline_y = pad_top + plot_h
    peak = max(values, default=0.0)
    scale = peak if peak > 0 else 1.0
    count = len(values)
    slot = plot_w / count if count else 0.0
    bar_w = slot * 0.62
    children = [rect(_n(pad_x), _n(baseline_y), _n(plot_w), 2, fill=_MUTED)]
    for index, value in enumerate(values):
        bar_h = max(value, 0.0) / scale * plot_h
        children.append(
            rect(
                _n(pad_x + index * slot + (slot - bar_w) / 2),
                _n(baseline_y - bar_h),
                _n(bar_w),
                _n(bar_h),
                fill=color,
                rx=_n(min(bar_w * 0.12, 10.0)),
            )
        )
    if count and labels:
        label_size = min(28.0, slot * 0.3)
        for index, label in enumerate(labels[:count]):
            children.append(
                svg_text(
                    _n(pad_x + index * slot + slot / 2),
                    _n(baseline_y + label_size * 1.6),
                    _short(label),
                    size=_n(label_size),
                    fill=_MUTED,
                    anchor="middle",
                )
            )
    return svg(width, height, children)


def caption_line(text: str, *, width: int = 1080, height: int = 200, font_size: int = 48) -> SvgNode:
    """One line of caption text centred on a rounded background pill."""
    margin = width * 0.05
    box_h = height * 0.62
    box_y = (height - box_h) / 2
    return svg(
        width,
        height,
        [
            rect(_n(margin), _n(box_y), _n(width - 2 * margin), _n(box_h), fill=_BG, rx=_n(box_h / 2)),
            svg_text(
                _n(width / 2),
                _n(height / 2 + font_size * 0.35),
                text,
                size=font_size,
                fill=_FG,
                anchor="middle",
            ),
        ],
    )


def talking_head(width: int = 1080, height: int = 1920, *, name: str = "Speaker") -> SvgNode:
    """Schematic presenter placeholder: a head, shoulders and a name plate.

    Deliberately faceless - it marks where a talking head goes in a layout without
    pretending to be a rendered face.
    """
    unit = min(width, height)
    center = width / 2
    head_r = unit * 0.17
    head_cy = height * 0.4
    shoulder_top = height * 0.56
    shoulder_bottom = height * 0.84
    left = width * 0.2
    right = width * 0.8
    neck_top = head_cy + head_r * 0.6
    shoulders = (
        f"M {_n(left)} {_n(shoulder_bottom)} "
        f"Q {_n(left)} {_n(shoulder_top)} {_n(center)} {_n(shoulder_top)} "
        f"Q {_n(right)} {_n(shoulder_top)} {_n(right)} {_n(shoulder_bottom)} Z"
    )
    plate_w = width * 0.44
    plate_h = height * 0.06
    plate_y = height * 0.88
    return svg(
        width,
        height,
        [
            rect(0, 0, width, height, fill=_BG),
            rect(_n(center - unit * 0.055), _n(neck_top), _n(unit * 0.11), _n(shoulder_top - neck_top), fill=_PANEL),
            path(shoulders, fill=_PANEL, stroke=_MUTED, stroke_width=3),
            circle(_n(center), _n(head_cy), _n(head_r), fill=_PANEL, stroke=_MUTED, stroke_width=3),
            rect(
                _n((width - plate_w) / 2),
                _n(plate_y),
                _n(plate_w),
                _n(plate_h),
                fill=_PANEL,
                stroke=_MUTED,
                stroke_width=2,
                rx=_n(plate_h / 2),
            ),
            svg_text(
                _n(center),
                _n(plate_y + plate_h * 0.64),
                name,
                size=_n(unit * 0.042),
                fill=_FG,
                anchor="middle",
            ),
        ],
    )


def cinematic_bars(width: int = 1920, height: int = 1080, *, bar_ratio: float = 0.12) -> SvgNode:
    """Letterbox bars on the top and bottom edges, leaving the picture between them.

    ``bar_ratio`` is each bar's share of the frame height and must be in ``[0, 0.5)``
    so the two bars can never overlap.
    """
    if not 0.0 <= bar_ratio < 0.5:
        raise ValueError("bar_ratio must be in [0, 0.5)")
    bar_h = _n(height * bar_ratio)
    return svg(
        width,
        height,
        [
            rect(0, 0, width, bar_h, fill="#000000"),
            rect(0, height - bar_h, width, bar_h, fill="#000000"),
        ],
    )


def fade(node: SvgNode, opacity: float) -> SvgNode:
    """Wrap ``node`` in a group that fades it by ``opacity`` (in ``[0, 1]``)."""
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be in [0, 1]")
    return group([node], opacity=opacity)
