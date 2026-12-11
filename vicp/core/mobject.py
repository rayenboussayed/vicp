"""Manim-style mobject animations as timeline-layer primitives.

A layer can carry one :class:`MobjectAnimation`. At render time the
animation's *progress* (0 at the layer start, 1 at its end) maps to a
:class:`MobjectFrame`: multiplicative opacity/scale, a wipe reveal, and an
additive rotation/offset. The compositor folds that into its per-frame state,
so animations compose with keyframes, enter/exit motions and idle motion.

The kinds mirror Manim's core animations:

* ``fade_in`` / ``fade_out`` - opacity ramp (``FadeIn`` / ``FadeOut``).
* ``write`` - left-to-right reveal, like handwriting (``Write``).
* ``grow_from_center`` - scale from 0 to 1 around the anchor (``GrowFromCenter``).
* ``transform`` - interpolate towards a target scale/rotation/opacity
  (``Transform``), keeping the layer's position.

Without the optional dependencies this module is pure stdlib + pydantic.
"""

from __future__ import annotations

from dataclasses import dataclass

from .media.easing import ease
from .schemas import MobjectAnimation


@dataclass(frozen=True)
class MobjectFrame:
    """Per-frame multipliers/additions derived from an animation."""

    opacity: float = 1.0
    scale: float = 1.0
    reveal: float = 1.0
    reveal_dir: str = ""
    rotation: float = 0.0
    dx: float = 0.0
    dy: float = 0.0


_IDENTITY = MobjectFrame()


def progress(anim: MobjectAnimation, rel_f: int, layer_duration: int) -> float | None:
    """Eased progress in [0, 1], or None when ``rel_f`` is outside the animation window.

    A ``None`` result means "animation does not apply to this frame" and the
    caller should keep the unmodified state.
    """
    end = anim.end_f if anim.end_f is not None else layer_duration
    if end <= anim.start_f:
        return None
    if rel_f < anim.start_f or rel_f >= end:
        # Before the window the animation is at its initial pose, after it at
        # its final pose; both are handled by the caller via frame_at().
        return 0.0 if rel_f < anim.start_f else 1.0
    return ease(anim.ease, (rel_f - anim.start_f) / (end - anim.start_f))


def frame_at(anim: MobjectAnimation, u: float) -> MobjectFrame:
    """Mobject frame at eased progress ``u`` (clamped to [0, 1])."""
    u = min(1.0, max(0.0, u))
    if anim.kind == "fade_in":
        return MobjectFrame(opacity=u)
    if anim.kind == "fade_out":
        return MobjectFrame(opacity=1.0 - u)
    if anim.kind == "write":
        return MobjectFrame(reveal=u, reveal_dir="right")
    if anim.kind == "grow_from_center":
        return MobjectFrame(scale=u, opacity=min(1.0, 2 * u))
    # transform: interpolate from the identity pose to the target pose.
    return MobjectFrame(
        scale=1.0 + (anim.target_scale - 1.0) * u,
        rotation=anim.target_rotation * u,
        opacity=1.0 + (anim.target_opacity - 1.0) * u,
    )


def frame_for(anim: MobjectAnimation | None, rel_f: int, layer_duration: int) -> MobjectFrame:
    """Mobject frame for a layer-relative frame; identity when there is no animation."""
    if anim is None or layer_duration <= 0:
        return _IDENTITY
    u = progress(anim, rel_f, layer_duration)
    return _IDENTITY if u is None else frame_at(anim, u)
