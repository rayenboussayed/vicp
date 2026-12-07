"""Logo and intro reveal presets (OpenMontage/OpenFilm).

A :class:`LogoReveal` is the authored half of an intro animation: the scale,
opacity and rotation a logo layer travels through over a fixed number of frames,
plus the easing curve that shapes the travel. Renderers resolve a preset with
:func:`get_reveal` and bake it with :func:`keyframes`, which samples the tween at
eight evenly spaced frames so the animation can be scheduled or exported without
carrying the preset table around.

Frame budgets are authored against 30 fps; :func:`keyframes` rescales them to the
requested rate so a preset keeps its wall-clock length at 24, 30 or 60 fps.
"""

from __future__ import annotations

from dataclasses import dataclass

from vicp.core.media.easing import ease

SOURCE_FPS = 30
SAMPLES = 8


@dataclass(frozen=True)
class LogoReveal:
    """One named logo intro tween.

    ``duration_f`` is the reveal length in frames at :data:`SOURCE_FPS`,
    ``scale_from``/``scale_to`` are layer scale factors, ``opacity_from``/
    ``opacity_to`` are 0..1, ``rotation_deg`` is the total turn from 0 degrees
    and ``ease`` names a curve from ``vicp.core.media.easing.EASES``.
    """

    name: str
    duration_f: int
    scale_from: float = 1.0
    scale_to: float = 1.0
    opacity_from: float = 0.0
    opacity_to: float = 1.0
    rotation_deg: float = 0.0
    ease: str = "outCubic"


REVEALS: dict[str, LogoReveal] = {
    "fade": LogoReveal("fade", 24),
    "pop": LogoReveal("pop", 18, scale_from=0.6, ease="outBack"),
    "spin": LogoReveal("spin", 30, scale_from=0.9, rotation_deg=360.0),
    "slide_up": LogoReveal("slide_up", 24, scale_from=0.9, ease="outQuart"),
    "zoom_blur": LogoReveal("zoom_blur", 15, scale_from=1.35, ease="outExpo"),
    "draw": LogoReveal("draw", 36, scale_from=0.2, ease="inOutSine"),
}


def get_reveal(name: str) -> LogoReveal | None:
    """Return the preset called ``name``, or ``None`` when it does not exist."""
    return REVEALS.get(name)


def list_reveals() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(REVEALS)


def _lerp(start: float, end: float, fraction: float) -> float:
    return start + (end - start) * fraction


def keyframes(reveal: LogoReveal, fps: int) -> list[dict[str, float | int]]:
    """Sample ``reveal`` at eight evenly spaced frames for a renderer running at ``fps``.

    The first sample is the start pose and the last is the end pose. Opacity is
    clamped to 0..1 because overshooting curves (``outBack``) would otherwise
    push it past 1; scale is left free to overshoot, which is what makes ``pop``
    read as a pop. An unknown ``ease`` raises ``KeyError`` from the easing table.
    """
    total_f = max(2, round(reveal.duration_f * fps / SOURCE_FPS))
    frames: list[dict[str, float | int]] = []
    for index in range(SAMPLES):
        fraction = index / (SAMPLES - 1)
        eased = ease(reveal.ease, fraction)
        frames.append(
            {
                "f": round(index * (total_f - 1) / (SAMPLES - 1)),
                "scale": round(_lerp(reveal.scale_from, reveal.scale_to, eased), 4),
                "opacity": round(min(1.0, max(0.0, _lerp(reveal.opacity_from, reveal.opacity_to, eased))), 4),
                "rotation": round(reveal.rotation_deg * eased, 4),
            }
        )
    return frames
