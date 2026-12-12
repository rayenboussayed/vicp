"""Manim-style mobject animations as timeline-layer primitives.

A layer can carry one :class:`MobjectAnimation`. At render time the
animation's *progress* (0 at the layer start, 1 at its end) maps to a
:class:`MobjectFrame`: multiplicative opacity/scale, a wipe reveal, and an
additive rotation/offset. The compositor folds that into its per-frame state,
so animations compose with keyframes, enter/exit motions and idle motion.

A ``group`` field holds several child animations composed into one
(``AnimationGroup``), with ``lag`` giving ``LaggedStart`` staggering and
``group_mode='succession'`` giving sequential ``Succession`` playback. Groups
do not nest (validated in the schema) so evaluation stays bounded.

The kinds mirror Manim's core animations:

* ``fade_in`` / ``fade_out`` - opacity ramp (``FadeIn`` / ``FadeOut``).
* ``write`` - left-to-right reveal, like handwriting (``Write``).
* ``grow_from_center`` - scale from 0 to 1 around the anchor (``GrowFromCenter``).
* ``transform`` - interpolate towards a target scale/rotation/opacity
  (``Transform``), keeping the layer's position.
* ``flash`` - a white brightness pulse peaking mid-way (``Flash``).
* ``wiggle`` - decaying rotation/offset oscillation (``Wiggle``).
* ``indicate`` - scale pulse up and back to normal (``Indicate``).
* ``grow_from_edge`` - wipe reveal anchored at one edge (``GrowFromEdge``).
* ``move_along_path`` - offset along a polyline of frame-fraction points
  (``MoveAlongPath``), linearly interpolated per segment.
* ``rotate`` - full turn (or ``target_rotation`` degrees) over the window
  (``Rotate``).
* ``scale_in_place`` - scale to ``target_scale`` keeping the anchor (``ScaleInPlace``).
* ``shift`` - offset to the last path point (``Shift``); needs a path.
* ``show_passing_flash`` - narrow brightness band sweeping across
  (``ShowPassingFlash``).
* ``spiral_in`` - spiral in from the outside while turning (``SpiralIn``).
* ``shrink_to_center`` - scale down to nothing (``ShrinkToCenter``).
* ``focus_on`` - a small scale-up pulse with a glow (``FocusOn``).
* ``unwrite`` - right-to-left erase, the reverse of ``write`` (``Unwrite``).
* ``spin_in`` - grow from the anchor while spinning into place (``SpinIn``).
* ``draw_border_then_fill`` - outline draws first, then the fill fades in
  (``DrawBorderThenFill``).
* ``blink`` - opacity blinks a few times and settles visible (``Blink``).
* ``broadcast`` - expand outward from the anchor while fading (``Broadcast``).
* ``grow_from_point`` - grow from ``path[0]`` instead of the anchor
  (``GrowFromPoint``); scaling around a point is a scale plus a compensating offset.
* ``fade_transform`` - crossfade into the target pose, invisible mid-way
  (``FadeTransform``).
* ``fade_in_from_point`` / ``fade_out_to_point`` - fade while sliding from or
  towards ``path[0]`` (``FadeInFromPoint`` / ``FadeOutToPoint``).
* ``show_creation_then_fade_out`` - wipe in over the first 60%, then fade out
  (``ShowCreationThenFadeOut``).
* ``show_partial`` - reveal the band between ``partial_start`` and
  ``partial_end`` as progress grows (``ShowPartial``).

Without the optional dependencies this module is pure stdlib + pydantic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import assert_never

from .media.easing import ease
from .schemas import MobjectAnimation


@dataclass(frozen=True)
class MobjectFrame:
    """Per-frame multipliers/additions derived from an animation."""

    opacity: float = 1.0
    scale: float = 1.0
    reveal: float = 1.0
    reveal_dir: str = ""
    reveal_start: float = 0.0
    flash: float = 0.0
    rotation: float = 0.0
    dx: float = 0.0
    dy: float = 0.0


_IDENTITY = MobjectFrame()


def compose_frames(frames: list[MobjectFrame]) -> MobjectFrame:
    """Merge frames like Manim's AnimationGroup: multiplicative poses, additive offsets.

    Opacity and scale multiply, rotation/offsets add, flash takes the maximum
    and reveal the minimum (a group is at least as hidden as its most hidden
    child).
    """
    opacity, scale, reveal, reveal_start = 1.0, 1.0, 1.0, 0.0
    rotation, dx, dy, flash = 0.0, 0.0, 0.0, 0.0
    reveal_dir = ""
    for frame in frames:
        opacity *= frame.opacity
        scale *= frame.scale
        rotation += frame.rotation
        dx += frame.dx
        dy += frame.dy
        flash = max(flash, frame.flash)
        reveal_start = max(reveal_start, frame.reveal_start)
        if frame.reveal < reveal:
            reveal, reveal_dir = frame.reveal, frame.reveal_dir or reveal_dir
    return MobjectFrame(
        opacity=opacity,
        scale=scale,
        reveal=reveal,
        reveal_dir=reveal_dir,
        reveal_start=reveal_start,
        flash=flash,
        rotation=rotation,
        dx=dx,
        dy=dy,
    )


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
    # The window is half-open [start, end): the last visible frame is end-1 and
    # must reach progress 1, so the denominator excludes that endpoint.
    return ease(anim.ease, (rel_f - anim.start_f) / max(1, end - anim.start_f - 1))


def _along_path(points: list[tuple[float, float]], u: float) -> MobjectFrame:
    """Linear offset along a polyline at fraction ``u`` (points are frame fractions)."""
    if len(points) < 2:
        return _IDENTITY
    scaled = u * (len(points) - 1)
    index = min(int(scaled), len(points) - 2)
    local = scaled - index
    (x0, y0), (x1, y1) = points[index], points[index + 1]
    return MobjectFrame(dx=x0 + (x1 - x0) * local, dy=y0 + (y1 - y0) * local)


def frame_at(anim: MobjectAnimation, u: float) -> MobjectFrame:
    """Mobject frame at eased progress ``u``.

    ``u`` may overshoot 1 for overshooting easings (back/elastic/spring); each
    output clamps only where the quantity is physically bounded.
    """
    u = max(0.0, u)
    if anim.group:
        count = len(anim.group)
        if anim.group_mode == "succession":
            # Succession: past children stay at their final pose, the active child
            # interpolates, future children are untouched (Manim's semantics).
            frames = [
                frame_at(child, ease(child.ease, min(1.0, u * count - index)))
                for index, child in enumerate(anim.group)
                if u * count - index >= 0
            ]
            return compose_frames(frames) if frames else _IDENTITY
        # LaggedStart: child i starts lag*i into the window; span normalizes so
        # the last child finishes exactly at u == 1.
        span = 1.0 + anim.lag * (count - 1)
        return compose_frames(
            [
                frame_at(child, ease(child.ease, min(1.0, max(0.0, u * span - anim.lag * index))))
                for index, child in enumerate(anim.group)
            ]
        )
    if anim.kind == "fade_in":
        return MobjectFrame(opacity=min(1.0, u))
    if anim.kind == "fade_out":
        return MobjectFrame(opacity=max(0.0, 1.0 - u))
    if anim.kind == "write":
        return MobjectFrame(reveal=min(1.0, u), reveal_dir="right")
    if anim.kind == "grow_from_center":
        return MobjectFrame(scale=u, opacity=min(1.0, 2 * u))
    if anim.kind == "flash":
        return MobjectFrame(flash=max(0.0, math.sin(math.pi * u)))
    if anim.kind == "wiggle":
        decay = max(0.0, 1.0 - u)
        return MobjectFrame(
            rotation=8.0 * math.sin(6 * math.pi * u) * decay,
            dx=0.01 * math.sin(8 * math.pi * u) * decay,
        )
    if anim.kind == "indicate":
        return MobjectFrame(scale=1.0 + 0.2 * max(0.0, math.sin(math.pi * u)))
    if anim.kind == "grow_from_edge":
        # ``edge`` names the side the content grows *from*; the compositor's
        # reveal_dir is the front's travel direction, hence the inversion.
        opposite = {"left": "right", "right": "left", "up": "down", "down": "up"}[anim.edge]
        return MobjectFrame(reveal=min(1.0, u), reveal_dir=opposite)
    if anim.kind == "move_along_path":
        return _along_path(anim.path, u)
    if anim.kind == "rotate":
        turns = anim.target_rotation if anim.target_rotation else 360.0
        return MobjectFrame(rotation=turns * u)
    if anim.kind == "scale_in_place":
        return MobjectFrame(scale=1.0 + (anim.target_scale - 1.0) * u)
    if anim.kind == "shift":
        return _along_path(anim.path, u)
    if anim.kind == "show_passing_flash":
        return MobjectFrame(flash=math.sin(math.pi * u) ** 2)
    if anim.kind == "spiral_in":
        radius = max(0.0, 1.0 - u)
        angle = 6 * math.pi * u
        return MobjectFrame(
            dx=0.3 * radius * math.cos(angle),
            dy=0.3 * radius * math.sin(angle),
            rotation=360.0 * u,
            opacity=min(1.0, u),
        )
    if anim.kind == "shrink_to_center":
        return MobjectFrame(scale=max(0.0, 1.0 - u), opacity=max(0.0, 1.0 - u))
    if anim.kind == "focus_on":
        pulse = max(0.0, math.sin(math.pi * u))
        return MobjectFrame(scale=1.0 + 0.1 * pulse, flash=pulse)
    if anim.kind == "unwrite":
        return MobjectFrame(reveal=max(0.0, 1.0 - u), reveal_dir="right")
    if anim.kind == "spin_in":
        # Grow from the anchor while the rotation unwinds, matching SpinIn's
        # "spin into place" pose; opacity ramps twice as fast so it is visible early.
        return MobjectFrame(scale=u, rotation=-360.0 * (1.0 - u), opacity=min(1.0, 2 * u))
    if anim.kind == "draw_border_then_fill":
        # The outline wipes in over the first 60%. Manim then fades the fill in,
        # but fill and outline share one raster channel here, so a fade would
        # hide the outline too; opacity stays 1 and the wipe carries the draw.
        return MobjectFrame(reveal=min(1.0, u / 0.6), reveal_dir="right")
    if anim.kind == "blink":
        # Three smooth blink cycles that start and end visible (cosine dips to 0).
        return MobjectFrame(opacity=0.5 + 0.5 * math.cos(6 * math.pi * u))
    if anim.kind == "broadcast":
        # Expand past the anchor while fading out, like a broadcast ring.
        return MobjectFrame(scale=1.0 + 1.5 * u, opacity=max(0.0, 1.0 - u))
    if anim.kind == "grow_from_point":
        # Scaling around an anchor a is s*x + a*(1-s): the scale plus a compensating offset.
        ax, ay = anim.path[0] if anim.path else (0.0, 0.0)
        return MobjectFrame(scale=u, opacity=min(1.0, 2 * u), dx=ax * (1.0 - u), dy=ay * (1.0 - u))
    if anim.kind == "fade_in_from_point":
        ax, ay = anim.path[0] if anim.path else (0.0, 0.0)
        return MobjectFrame(opacity=min(1.0, u), dx=ax * (1.0 - u), dy=ay * (1.0 - u))
    if anim.kind == "fade_out_to_point":
        ax, ay = anim.path[0] if anim.path else (0.0, 0.0)
        return MobjectFrame(opacity=max(0.0, 1.0 - u), dx=ax * u, dy=ay * u)
    if anim.kind == "show_creation_then_fade_out":
        # Wipe in over the first 60%, then fade what was drawn back out.
        opacity = 1.0 if u < 0.6 else max(0.0, 1.0 - (u - 0.6) / 0.4)
        return MobjectFrame(reveal=min(1.0, u / 0.6), reveal_dir="right", opacity=opacity)
    if anim.kind == "show_partial":
        # Manim ShowPartial: the visible band grows from partial_start to partial_end.
        band = max(0.0, anim.partial_end - anim.partial_start)
        return MobjectFrame(
            reveal_start=anim.partial_start,
            reveal=min(1.0, anim.partial_start + band * u),
            reveal_dir="right",
        )
    if anim.kind == "fade_transform":
        # Fade out to the midpoint, then in again at the target pose (triangular opacity).
        return MobjectFrame(
            scale=1.0 + (anim.target_scale - 1.0) * u,
            rotation=(anim.target_rotation or 0.0) * u,
            # Opacity is physically bounded, so overshooting easings clamp here.
            opacity=max(0.0, min(1.0, abs(2 * u - 1) * (1.0 + (anim.target_opacity - 1.0) * u))),
        )
    if anim.kind == "transform":
        return MobjectFrame(
            scale=1.0 + (anim.target_scale - 1.0) * u,
            rotation=(anim.target_rotation or 0.0) * u,
            opacity=max(0.0, min(1.0, 1.0 + (anim.target_opacity - 1.0) * u)),
        )
    assert_never(anim.kind)


def frame_for(anim: MobjectAnimation | None, rel_f: int, layer_duration: int) -> MobjectFrame:
    """Mobject frame for a layer-relative frame; identity when there is no animation."""
    if anim is None or layer_duration <= 0:
        return _IDENTITY
    u = progress(anim, rel_f, layer_duration)
    return _IDENTITY if u is None else frame_at(anim, u)
