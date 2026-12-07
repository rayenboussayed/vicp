"""Scene composition layouts (OpenFilm/OpenMontage): named regions as frame fractions.

A layout is the composition half of a scene: it splits the frame into named
boxes (full-bleed video, split screen, picture-in-picture, lower third, title,
grid, sidebar) that a storyboard or renderer places layers into. Boxes are
fractions of the frame with the origin at the top left, so one layout serves
16:9, 9:16 and square delivery; :func:`to_pixels` converts a box to integer
pixels for a concrete frame size. Boxes deliberately overlap when one region is
layered over another, so :func:`validate_layout` only reports geometry that
leaves the frame.
"""

from __future__ import annotations

from dataclasses import dataclass

# Float arithmetic such as 0.7 + 0.3 can land a hair above 1.0; absorb that so
# valid layouts are not reported as out of frame.
_EPSILON = 1e-6


@dataclass(frozen=True)
class Box:
    """A rectangle as fractions of the frame, origin at the top left.

    ``x``/``y`` are the top-left corner and ``w``/``h`` the size, all in 0..1.
    """

    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class Layout:
    """A named scene composition: regions of the frame keyed by purpose."""

    name: str
    boxes: dict[str, Box]
    description: str


LAYOUTS: dict[str, Layout] = {
    "full": Layout(
        name="full",
        boxes={"frame": Box(0.0, 0.0, 1.0, 1.0)},
        description="One full-bleed region covering the whole frame.",
    ),
    "split_horizontal": Layout(
        name="split_horizontal",
        boxes={"top": Box(0.0, 0.0, 1.0, 0.5), "bottom": Box(0.0, 0.5, 1.0, 0.5)},
        description="Two stacked halves for a before/after or two-shot comparison.",
    ),
    "split_vertical": Layout(
        name="split_vertical",
        boxes={"left": Box(0.0, 0.0, 0.5, 1.0), "right": Box(0.5, 0.0, 0.5, 1.0)},
        description="Two side-by-side halves for conversation or speaker plus slides.",
    ),
    "pip_corner": Layout(
        name="pip_corner",
        boxes={"main": Box(0.0, 0.0, 1.0, 1.0), "pip": Box(0.68, 0.68, 0.28, 0.28)},
        description="Full-bleed main region with a picture-in-picture inset at the bottom right.",
    ),
    "lower_third": Layout(
        name="lower_third",
        boxes={"main": Box(0.0, 0.0, 1.0, 1.0), "strap": Box(0.06, 0.74, 0.55, 0.16)},
        description="Full-bleed video with a name and role strap in the lower third.",
    ),
    "title_center": Layout(
        name="title_center",
        boxes={"title": Box(0.1, 0.4, 0.8, 0.18), "subtitle": Box(0.2, 0.6, 0.6, 0.08)},
        description="Centred title with a supporting subtitle underneath.",
    ),
    "grid_2x2": Layout(
        name="grid_2x2",
        boxes={
            "top_left": Box(0.0, 0.0, 0.5, 0.5),
            "top_right": Box(0.5, 0.0, 0.5, 0.5),
            "bottom_left": Box(0.0, 0.5, 0.5, 0.5),
            "bottom_right": Box(0.5, 0.5, 0.5, 0.5),
        },
        description="Four equal quadrants for reaction walls and multi-panel scenes.",
    ),
    "sidebar": Layout(
        name="sidebar",
        boxes={"main": Box(0.0, 0.0, 0.7, 1.0), "sidebar": Box(0.7, 0.0, 0.3, 1.0)},
        description="Main region with a vertical sidebar for notes, chapter lists or branding.",
    ),
}


def get_layout(name: str) -> Layout | None:
    """Return the layout called ``name``, or ``None`` when it does not exist."""
    return LAYOUTS.get(name)


def list_layouts() -> list[str]:
    """Return every layout name in alphabetical order."""
    return sorted(LAYOUTS)


def to_pixels(box: Box, width: int, height: int) -> dict[str, int]:
    """Convert ``box`` to integer pixels for a ``width`` x ``height`` frame."""
    return {
        "x": round(box.x * width),
        "y": round(box.y * height),
        "w": round(box.w * width),
        "h": round(box.h * height),
    }


def validate_layout(layout: Layout) -> list[str]:
    """Return every geometry error in ``layout``; overlapping boxes are allowed.

    Each box must lie inside the unit square: ``x``/``y``/``w``/``h`` in 0..1
    and its far edge (``x + w``, ``y + h``) no greater than 1. Layouts layer
    regions on purpose (picture-in-picture, text over video), so overlap is not
    an error. An empty list means the layout is valid.
    """
    errors: list[str] = []
    for name, box in layout.boxes.items():
        for field_name, value in (("x", box.x), ("y", box.y), ("w", box.w), ("h", box.h)):
            if not 0.0 <= value <= 1.0:
                errors.append(f"box {name!r}: {field_name}={value!r} is outside 0..1")
        if box.x + box.w > 1.0 + _EPSILON:
            errors.append(f"box {name!r}: x + w = {box.x + box.w!r} is outside 0..1")
        if box.y + box.h > 1.0 + _EPSILON:
            errors.append(f"box {name!r}: y + h = {box.y + box.h!r} is outside 0..1")
    return errors
