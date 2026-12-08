"""Compatible playbooks per pipeline (OpenMontage #67).

A playbook bundles the typography, colours, motion, audio and quality rules a
pipeline renders with. :data:`PLAYBOOKS` holds the built-in presets, and each
playbook records the pipeline it was designed for, so :func:`compatible` can
tell a pipeline which presets it may use. Pipelines are free to bring their
own playbook; :func:`validate_playbook` checks one before it is used.

The sections are open-ended ``dict`` values on purpose: they carry whatever a
renderer understands (font names, hex colours, easing names, loudness targets,
minimum scores), and :func:`to_dict` round-trips a playbook as plain data.
"""

from __future__ import annotations

from dataclasses import dataclass

_SECTIONS: tuple[str, ...] = ("typography", "colors", "motion", "audio", "quality")


@dataclass
class Playbook:
    """One visual and audio preset for a pipeline.

    ``pipeline`` is the pipeline the preset was designed for; ``typography``,
    ``colors``, ``motion``, ``audio`` and ``quality`` are open-ended rule
    sections read by the renderer.
    """

    name: str
    pipeline: str
    typography: dict[str, object]
    colors: dict[str, object]
    motion: dict[str, object]
    audio: dict[str, object]
    quality: dict[str, object]


PLAYBOOKS: dict[str, Playbook] = {
    "clean-professional": Playbook(
        name="clean-professional",
        pipeline="talking_head",
        typography={"heading_font": "Inter SemiBold", "body_font": "Inter", "scale": 1.25},
        colors={"background": "#0E0E12", "foreground": "#F4F4F6", "accent": "#7C5CFF"},
        motion={"easing": "power3.out", "duration_s": 0.45, "stagger_s": 0.08},
        audio={"music": "calm corporate bed", "duck_db": -12.0},
        quality={"min_score": 80, "require_captions": True},
    ),
    "flat-motion-graphics": Playbook(
        name="flat-motion-graphics",
        pipeline="animated_explainer",
        typography={"heading_font": "Montserrat ExtraBold", "body_font": "Inter", "uppercase_titles": True},
        colors={"background": "#F7F3EA", "foreground": "#211F1B", "accent": "#B5451B"},
        motion={"easing": "power2.inOut", "duration_s": 0.6, "shape_morph": True},
        audio={"music": "upbeat electronic bed", "sfx": "whoosh and pop", "duck_db": -10.0},
        quality={"min_score": 75, "max_text_words": 6},
    ),
    "minimalist-diagram": Playbook(
        name="minimalist-diagram",
        pipeline="animated_explainer",
        typography={"heading_font": "IBM Plex Sans", "body_font": "IBM Plex Mono", "scale": 1.1},
        colors={"background": "#FFFFFF", "foreground": "#111111", "accent": "#0F766E"},
        motion={"easing": "linear", "duration_s": 0.3, "draw_on": True},
        audio={"music": "minimal piano loop", "duck_db": -14.0},
        quality={"min_score": 85, "max_nodes": 12},
    ),
}


def compatible(pipeline: str) -> list[str]:
    """Return the sorted names of the playbooks built for ``pipeline``."""
    return sorted(name for name, playbook in PLAYBOOKS.items() if playbook.pipeline == pipeline)


def get_playbook(name: str) -> Playbook | None:
    """Return the built-in playbook called ``name``, or ``None`` when it does not exist."""
    return PLAYBOOKS.get(name)


def validate_playbook(pb: Playbook) -> list[str]:
    """Return the problems that stop ``pb`` from being used; an empty list means it is valid.

    A playbook needs a non-empty name and pipeline, and every rule section
    must carry at least one entry.
    """
    problems: list[str] = []
    if not pb.name.strip():
        problems.append("name must not be empty")
    if not pb.pipeline.strip():
        problems.append("pipeline must not be empty")
    for section in _SECTIONS:
        if not getattr(pb, section):
            problems.append(f"{section} must not be empty")
    return problems


def to_dict(pb: Playbook) -> dict[str, object]:
    """Return ``pb`` as plain data: its scalar fields plus a copy of every rule section."""
    data: dict[str, object] = {"name": pb.name, "pipeline": pb.pipeline}
    for section in _SECTIONS:
        data[section] = dict(getattr(pb, section))
    return data
