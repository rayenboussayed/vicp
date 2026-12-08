"""Ink-theater engine plan (OpenMontage #68).

Pure, framework-free planning helpers for hand-drawn ink animation and
puppet motion capture. A scene is a set of :class:`InkStroke` paths plus a
duration and an optional puppet; :func:`wobble` gives a stroke the
boiling-line jitter of hand-drawn ink using a deterministic LCG, and
:func:`plan_mocap` maps a puppet's joints onto the rig that drives it.

Nothing is rendered here: callers hand the resulting plans to their own
drawing or animation runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

Point = tuple[float, float]

_LCG_MULTIPLIER = 1_664_525
_LCG_INCREMENT = 1_013_904_223
_LCG_MODULUS = 2**32


@dataclass
class InkStroke:
    """One hand-drawn ink path.

    Attributes:
        points: Vertices of the path in canvas coordinates.
        width: Stroke width in pixels.
        jitter: Wobble amplitude requested for this stroke, in pixels.
    """

    points: list[Point]
    width: float = 1.0
    jitter: float = 0.0


@dataclass
class InkScene:
    """A timed ink-theater scene.

    Attributes:
        strokes: Ink strokes drawn in the scene.
        duration_s: Scene length in seconds (strictly positive).
        puppet: Optional puppet driven during the scene.
    """

    strokes: list[InkStroke]
    duration_s: float
    puppet: str | None = None


@dataclass
class MocapPlan:
    """How a puppet's joints map onto the driving rig.

    Attributes:
        puppet: Name of the puppet being animated.
        joint_map: Puppet joint name to rig bone name.
        fps: Capture rate of the motion data.
    """

    puppet: str
    joint_map: dict[str, str]
    fps: int


def _next_state(state: int) -> int:
    """Advance the LCG one step."""
    return (_LCG_MULTIPLIER * state + _LCG_INCREMENT) % _LCG_MODULUS


def _unit(state: int) -> float:
    """Map an LCG state to a float in ``[0, 1)``."""
    return state / _LCG_MODULUS


def wobble(points: list[Point], seed: int = 0, amplitude: float = 1.5) -> list[Point]:
    """Return a deterministically jittered copy of ``points``.

    Each point is offset by up to ``amplitude`` pixels in x and y, drawn
    from a small linear congruential generator seeded with ``seed`` and
    normalised to ``[0, 1)``. The same inputs always yield the same output,
    independent of the global ``random`` state, so successive frames can
    share a seed (a steady line) or advance it (boiling ink).
    """
    state = seed % _LCG_MODULUS
    out: list[Point] = []
    for x, y in points:
        state = _next_state(state)
        dx = (2.0 * _unit(state) - 1.0) * amplitude
        state = _next_state(state)
        dy = (2.0 * _unit(state) - 1.0) * amplitude
        out.append((round(x + dx, 6), round(y + dy, 6)))
    return out


def plan_scene(strokes: list[InkStroke], duration_s: float, puppet: str | None = None) -> InkScene:
    """Build an :class:`InkScene`, validating the duration.

    Raises:
        ValueError: If ``duration_s`` is not strictly positive.
    """
    if not duration_s > 0:
        raise ValueError("duration_s must be > 0")
    return InkScene(strokes=list(strokes), duration_s=duration_s, puppet=puppet)


def plan_mocap(puppet: str, joints: list[str], fps: int = 30) -> MocapPlan:
    """Map ``joints`` of ``puppet`` onto rig bones of the same name.

    Duplicate joint names are collapsed, keeping first-seen order.

    Raises:
        ValueError: If ``puppet`` is empty or ``fps`` is not positive.
    """
    if not puppet.strip():
        raise ValueError("puppet must be non-empty")
    if fps <= 0:
        raise ValueError("fps must be > 0")
    joint_map: dict[str, str] = {}
    for joint in joints:
        joint_map.setdefault(joint, joint)
    return MocapPlan(puppet=puppet, joint_map=joint_map, fps=fps)


def to_dict(scene: InkScene) -> dict[str, object]:
    """Return a JSON-friendly copy of ``scene``."""
    strokes: list[dict[str, object]] = [
        {"points": [[x, y] for x, y in s.points], "width": s.width, "jitter": s.jitter} for s in scene.strokes
    ]
    return {"strokes": strokes, "duration_s": scene.duration_s, "puppet": scene.puppet}
