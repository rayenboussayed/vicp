"""SVG rig player (OpenMontage #83: no RigPlayer existed).

Plays an :class:`~vicp.core.action_timeline.ActionTimeline` over a
:class:`~vicp.core.rig_plan.RigPlan` and a :class:`~vicp.core.pose_library.PoseLibrary`,
turning every frame into an :class:`~vicp.core.svg_scene.SvgNode` tree that
:func:`vicp.core.svg_scene.render` serialises to SVG markup.

The drawing is deliberately **schematic**: each rig part becomes one transformed
group holding a placeholder shape (a circle for a head or root, a rounded
rectangle for a limb or any other part), placed at the part's pivot, moved by the
joint values of the active pose and scaled by how far that joint travels. This is
a rig *player* -- pose resolution, parent propagation, SVG assembly -- not a
character art renderer; the finished artwork still comes from the design stage's
sheet.

A frame resolves the action whose ``[start_f, end_f)`` span contains its index
with a binary search over the timeline's sorted actions. Malformed pose data is
skipped, never raised: a joint that is not a finite ``(x, y)`` pair is ignored
and a part whose pose is missing from the library is left out of the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .action_timeline import ActionTimeline
from .pose_library import Pose, PoseLibrary, get_pose
from .rig_plan import RigPart, RigPlan
from .svg_scene import SvgNode, circle, group, rect, render, svg

__all__ = ["RigFrame", "RigPlayer", "validate_player"]

# Default delivery canvas; the character pipeline passes its own frame size.
_DEFAULT_WIDTH = 1080
_DEFAULT_HEIGHT = 1920
_DEFAULT_FPS = 30

# Placeholder geometry as a fraction of the shorter canvas edge.
_HEAD_RADIUS = 0.08
_ROOT_RADIUS = 0.03
_LIMB_WIDTH = 0.035
_LIMB_HEIGHT = 0.16
_TORSO_WIDTH = 0.12
_TORSO_HEIGHT = 0.18

# Placeholder fills, cycled by part order so neighbouring parts stay distinguishable.
_FILLS = ("#f1f5f9", "#93c5fd", "#fca5a5", "#86efac", "#fcd34d", "#c4b5fd")
_STROKE = "#0f172a"

# Names that read as a limb (drawn tall and thin) when picking the placeholder shape.
_LIMB_TOKENS = ("arm", "leg", "limb", "hand", "foot")


def _number(value: object) -> float | None:
    """A finite float from ``value``, or ``None`` when it is not one."""
    if not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _point(value: object) -> tuple[float, float] | None:
    """A finite ``(x, y)`` pair from a tuple/list, or ``None`` for malformed data."""
    if not isinstance(value, (tuple, list)) or len(value) < 2:
        return None
    x = _number(value[0])
    y = _number(value[1])
    if x is None or y is None:
        return None
    return x, y


def _int(value: object) -> int | None:
    """An int from ``value``, or ``None`` when it cannot be converted."""
    if not isinstance(value, (int, float, str)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass
class RigFrame:
    """One played frame of a rig.

    Attributes:
        index: Timeline frame number this frame was played at.
        svg: Root ``<svg>`` node holding one transformed group per drawn part.
        poses: Pose name that drove each drawn part, keyed by part name.
    """

    index: int
    svg: SvgNode
    poses: dict[str, str] = field(default_factory=dict)


def validate_player(rig: RigPlan, poses: PoseLibrary, actions: ActionTimeline) -> list[str]:
    """Problems that would make a rig playback misleading (empty means playable).

    Reports:

    * ``unknown parent`` -- a rig part points at a parent that does not exist.
    * ``no actions`` / ``empty pose name`` -- the timeline is empty, or an action
      does not name a pose.
    * ``missing pose`` -- an action names a pose the library does not hold.
    """
    errors: list[str] = []
    names = {str(part.name) for part in rig.parts}
    for part in rig.parts:
        if part.parent is not None and str(part.parent) not in names:
            errors.append(f"unknown parent {part.parent!r} for part {part.name!r}")
    if not actions.actions:
        errors.append("action timeline has no actions")
    for action in actions.actions:
        pose_name = str(getattr(action, "pose", "") or "").strip()
        span = f"[{getattr(action, 'start_f', 0)}, {getattr(action, 'end_f', 0)})"
        if not pose_name:
            errors.append(f"action {span} has an empty pose name")
        elif get_pose(poses, pose_name) is None:
            errors.append(f"missing pose {pose_name!r} for action {span}")
    return errors


class RigPlayer:
    """Plays poses over a rig, one SVG frame at a time.

    Args:
        rig: The character's rig plan (parts, pivots, parent links).
        poses: The pose library the actions name.
        actions: The action timeline, in frames at ``actions.fps``.
        width: Canvas width in user units.
        height: Canvas height in user units.

    A part's group transform is ``translate(world_x world_y) scale(world_s)``:
    its pivot plus its own joint offset plus the joint offsets of every ancestor
    (the parent transform, applied recursively), and the product of its own and
    its ancestors' pose scales. Parent chains are walked with a visited set, so a
    cyclic rig still plays (the cycle is cut at the repeated part).
    """

    def __init__(
        self,
        rig: RigPlan,
        poses: PoseLibrary,
        actions: ActionTimeline,
        *,
        width: int = _DEFAULT_WIDTH,
        height: int = _DEFAULT_HEIGHT,
    ) -> None:
        self.rig = rig
        self.poses = poses
        self.actions = actions
        self.width = max(1, _int(width) or _DEFAULT_WIDTH)
        self.height = max(1, _int(height) or _DEFAULT_HEIGHT)
        self.fps = max(1, _int(actions.fps) or _DEFAULT_FPS)
        self._parts: list[RigPart] = list(rig.parts)
        self._by_name: dict[str, RigPart] = {}
        for part in self._parts:
            self._by_name.setdefault(str(part.name), part)
        self._spans: list[tuple[int, int, str]] = []
        for action in actions.actions:
            start = _int(getattr(action, "start_f", None))
            end = _int(getattr(action, "end_f", None))
            if start is None or end is None or end <= start:
                continue
            self._spans.append((start, end, str(getattr(action, "pose", "") or "")))
        self._spans.sort()

    def validate(self) -> list[str]:
        """Errors for this player's artifacts; see :func:`validate_player`."""
        return validate_player(self.rig, self.poses, self.actions)

    def _active_pose(self, index: int) -> str:
        """Pose name of the action covering ``index`` (binary search), or ``""``."""
        lo, hi = 0, len(self._spans) - 1
        found = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._spans[mid][0] <= index:
                found = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if found >= 0:
            start, end, pose = self._spans[found]
            if start <= index < end:
                return pose
        return ""

    def _parent_of(self, name: str) -> str | None:
        """Parent name of a rig part, or ``None`` at a root (or for an unknown part)."""
        part = self._by_name.get(name)
        if part is None or part.parent is None:
            return None
        return str(part.parent)

    def _pivot(self, part: RigPart) -> tuple[float, float]:
        """The part's pivot in normalized coordinates; malformed pivots fall back to the centre."""
        return _point(part.pivot) or (0.5, 0.5)

    def _joint(self, pose: Pose | None, name: str) -> tuple[float, float] | None:
        """The pose's joint position for ``name``, or ``None`` when absent or malformed."""
        if pose is None:
            return None
        try:
            raw = pose.joints.get(name)
        except AttributeError:  # joints is not a mapping: malformed pose data
            return None
        return _point(raw)

    def _motion(self, pose: Pose | None, part: RigPart) -> tuple[float, float, float]:
        """Joint offset from the part's pivot and the scale it implies (``1.0`` at rest)."""
        joint = self._joint(pose, str(part.name))
        if joint is None:
            return 0.0, 0.0, 1.0
        pivot = self._pivot(part)
        dx = joint[0] - pivot[0]
        dy = joint[1] - pivot[1]
        return dx, dy, 1.0 + min(1.0, math.hypot(dx, dy))

    def _inherited(self, pose: Pose | None, name: str) -> tuple[float, float, float]:
        """Accumulated joint offset and scale of every ancestor, cycle-safe."""
        dx = dy = 0.0
        scale = 1.0
        seen = {name}
        parent = self._parent_of(name)
        while parent is not None and parent not in seen:
            seen.add(parent)
            part = self._by_name.get(parent)
            if part is None:
                break
            mdx, mdy, mscale = self._motion(pose, part)
            dx += mdx
            dy += mdy
            scale *= mscale
            parent = self._parent_of(parent)
        return dx, dy, scale

    def _depth(self, name: str) -> int:
        """Distance to the root, bounded so a cyclic rig still sorts (cycle-safe)."""
        depth = 0
        seen = {name}
        parent = self._parent_of(name)
        while parent is not None and parent not in seen and depth < len(self._parts):
            seen.add(parent)
            depth += 1
            parent = self._parent_of(parent)
        return depth

    def _shape(self, part: RigPart, fill: str) -> SvgNode:
        """The placeholder shape for a part: a circle for a head/root, else a rounded rect."""
        unit = min(self.width, self.height)
        stroke_width = max(1.0, unit * 0.004)
        name = str(part.name).lower()
        if "head" in name:
            return circle(0.0, 0.0, unit * _HEAD_RADIUS, fill=fill, stroke=_STROKE, stroke_width=stroke_width)
        if "root" in name:
            return circle(0.0, 0.0, unit * _ROOT_RADIUS, fill=fill, stroke=_STROKE, stroke_width=stroke_width)
        if any(token in name for token in _LIMB_TOKENS):
            width = unit * _LIMB_WIDTH
            return rect(
                -width / 2,
                -unit * _LIMB_HEIGHT / 2,
                width,
                unit * _LIMB_HEIGHT,
                fill=fill,
                stroke=_STROKE,
                stroke_width=stroke_width,
                rx=width / 2,
            )
        width = unit * _TORSO_WIDTH
        height = unit * _TORSO_HEIGHT
        return rect(
            -width / 2,
            -height / 2,
            width,
            height,
            fill=fill,
            stroke=_STROKE,
            stroke_width=stroke_width,
            rx=unit * 0.02,
        )

    def frame(self, index: int) -> RigFrame:
        """Play one frame: resolve the active action and pose, then draw every rig part.

        Frames outside every action (before the first, in a gap, after the last)
        draw the rig at rest with an empty ``poses`` map. A part whose pose is
        missing from the library is skipped rather than drawn with guessed values.
        """
        index = _int(index) or 0
        pose_name = self._active_pose(index)
        pose = get_pose(self.poses, pose_name) if pose_name else None
        if pose_name and pose is None:
            return RigFrame(index=index, svg=svg(self.width, self.height, []), poses={})
        groups: list[SvgNode] = []
        used: dict[str, str] = {}
        ordered = sorted(enumerate(self._parts), key=lambda pair: (self._depth(str(pair[1].name)), pair[0]))
        for position, part in ordered:
            name = str(part.name)
            dx, dy, scale = self._motion(pose, part)
            idx, idy, iscale = self._inherited(pose, name)
            pivot = self._pivot(part)
            node = group(
                [self._shape(part, _FILLS[position % len(_FILLS)])],
                transform=(
                    f"translate({(pivot[0] + idx + dx) * self.width:.3f} {(pivot[1] + idy + dy) * self.height:.3f}) "
                    f"scale({iscale * scale:.3f})"
                ),
            )
            node.attrs["data-part"] = name
            if pose is not None:
                node.attrs["data-pose"] = pose_name
                used[name] = pose_name
            groups.append(node)
        return RigFrame(index=index, svg=svg(self.width, self.height, groups), poses=used)

    def frames(self) -> list[RigFrame]:
        """Every frame of the action timeline (``0 .. duration_f``), one per index."""
        duration = max((end for _, end, _ in self._spans), default=0)
        return [self.frame(index) for index in range(duration)]

    def render_frame(self, index: int) -> str:
        """SVG markup of the frame played at ``index``."""
        return render(self.frame(index).svg)
