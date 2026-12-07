"""Reusable timeline templates (OpenMontage/OpenFilm): named slot layouts.

A template fixes the frame rate, frame size, duration and timed slots of a
reusable piece (intro, lower third, end card). Callers fill each slot with text
or an asset reference; :func:`instantiate` validates that every required role
is present and returns a plain timeline description. Slots may overlap because
they are independent layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict


class Slot(TypedDict):
    """A timed placeholder on a template timeline."""

    role: str
    start_f: int
    end_f: int


@dataclass
class Template:
    """A named timeline layout with fillable slots."""

    name: str
    description: str
    fps: int
    width: int
    height: int
    duration_f: int
    slots: list[Slot] = field(default_factory=list)


TEMPLATES: dict[str, Template] = {
    "intro_10s": Template(
        name="intro_10s",
        description="Ten-second opener: title, subtitle and logo sting.",
        fps=30,
        width=1920,
        height=1080,
        duration_f=300,
        slots=[
            {"role": "title", "start_f": 0, "end_f": 90},
            {"role": "subtitle", "start_f": 90, "end_f": 180},
            {"role": "logo", "start_f": 180, "end_f": 300},
        ],
    ),
    "outro_15s": Template(
        name="outro_15s",
        description="Fifteen-second closer: message, call to action and logo.",
        fps=30,
        width=1920,
        height=1080,
        duration_f=450,
        slots=[
            {"role": "message", "start_f": 0, "end_f": 150},
            {"role": "cta", "start_f": 150, "end_f": 300},
            {"role": "logo", "start_f": 300, "end_f": 450},
        ],
    ),
    "lower_third": Template(
        name="lower_third",
        description="Five-second name and role strap for the lower third of the frame.",
        fps=30,
        width=1920,
        height=1080,
        duration_f=150,
        slots=[
            {"role": "name", "start_f": 0, "end_f": 120},
            {"role": "role", "start_f": 30, "end_f": 150},
        ],
    ),
    "end_card": Template(
        name="end_card",
        description="Six-second end card: headline, call to action and link.",
        fps=30,
        width=1920,
        height=1080,
        duration_f=180,
        slots=[
            {"role": "headline", "start_f": 0, "end_f": 120},
            {"role": "cta", "start_f": 60, "end_f": 180},
            {"role": "url", "start_f": 90, "end_f": 180},
        ],
    ),
    "title_card": Template(
        name="title_card",
        description="Four-second title card with a supporting subtitle.",
        fps=30,
        width=1920,
        height=1080,
        duration_f=120,
        slots=[
            {"role": "title", "start_f": 0, "end_f": 90},
            {"role": "subtitle", "start_f": 45, "end_f": 120},
        ],
    ),
}


def get_template(name: str) -> Template | None:
    """Return the template named ``name``, or ``None`` when it does not exist."""
    return TEMPLATES.get(name)


def list_templates() -> list[str]:
    """Return every template name in sorted order."""
    return sorted(TEMPLATES)


def _require_template(name: str) -> Template:
    template = get_template(name)
    if template is None:
        raise KeyError(name)
    return template


def required_roles(template: str) -> list[str]:
    """Return the slot roles a caller must fill, in template order.

    Raises:
        KeyError: if ``template`` is unknown.
    """
    tpl = _require_template(template)
    return list(dict.fromkeys(slot["role"] for slot in tpl.slots))


def instantiate(template: str, fills: dict[str, str]) -> dict[str, Any]:
    """Build a timeline description with every slot filled from ``fills``.

    ``fills`` maps slot roles to text or asset references; extra keys are
    ignored. Slots keep their timing and gain a ``content`` value.

    Raises:
        KeyError: if ``template`` is unknown.
        ValueError: if a required role has no fill.
    """
    tpl = _require_template(template)
    roles = required_roles(template)
    missing = [role for role in roles if role not in fills]
    if missing:
        raise ValueError(f"template {template!r} is missing fills for: {', '.join(missing)}")
    return {
        "name": tpl.name,
        "description": tpl.description,
        "fps": tpl.fps,
        "width": tpl.width,
        "height": tpl.height,
        "duration_f": tpl.duration_f,
        "slots": [
            {"role": slot["role"], "start_f": slot["start_f"], "end_f": slot["end_f"], "content": fills[slot["role"]]}
            for slot in tpl.slots
        ],
        "filled": {role: fills[role] for role in roles},
    }
