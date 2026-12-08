"""Auto reframe: face-following reframe to any aspect (OpenMontage).

:class:`ReframePlan` fits the largest crop of the destination aspect inside the
source and centres it; :func:`face_centered_plan` moves that crop with the
primary face instead, and :func:`crop_path` turns the per-frame positions into
one ffmpeg crop expression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .face_tracking import Box, iou, primary_track, track_faces

# Same association threshold track_faces uses by default, so a box can be
# mapped back to the frame it was detected in by re-checking its detections.
_IOU_MATCH = 0.3


@dataclass
class ReframePlan:
    src_width: int
    src_height: int
    dst_width: int
    dst_height: int
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0
    # Per-frame (x, y, w, h) crops from face_centered_plan; None keeps the
    # static centre crop.
    frames: list[tuple[int, int, int, int]] | None = None

    def __post_init__(self) -> None:
        if self.frames:
            self.crop_x, self.crop_y, self.crop_w, self.crop_h = self.frames[0]
            return
        if self.crop_w == 0:
            self.crop_w = self.src_width
        if self.crop_h == 0:
            self.crop_h = self.src_height
        # center crop to target aspect
        src_ar = self.src_width / self.src_height
        dst_ar = self.dst_width / self.dst_height
        if src_ar > dst_ar:
            self.crop_h = self.src_height
            self.crop_w = int(self.src_height * dst_ar)
            self.crop_x = (self.src_width - self.crop_w) // 2
            self.crop_y = 0
        else:
            self.crop_w = self.src_width
            self.crop_h = int(self.src_width / dst_ar)
            self.crop_x = 0
            self.crop_y = (self.src_height - self.crop_h) // 2

    def ffmpeg_crop(self) -> str:
        if self.frames:
            return f"{crop_path(self.frames)},scale={self.dst_width}:{self.dst_height}"
        return f"crop={self.crop_w}:{self.crop_h}:{self.crop_x}:{self.crop_y},scale={self.dst_width}:{self.dst_height}"


def plan_reframe(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    face_detections: list[list[Box]] | None = None,
) -> ReframePlan:
    """Plan a crop from ``src_w``x``src_h`` to the ``dst_w``x``dst_h`` aspect.

    Without ``face_detections`` the crop is the static centred one. With
    per-frame face boxes the crop follows the primary face
    (:func:`face_centered_plan`) while keeping the same crop size.
    """
    if face_detections is None:
        return ReframePlan(src_w, src_h, dst_w, dst_h)
    face_plan = face_centered_plan(face_detections, src_w, src_h, dst_w, dst_h)
    frames = [(f["x"], f["y"], f["w"], f["h"]) for f in face_plan["frames"]]
    return ReframePlan(src_w, src_h, dst_w, dst_h, frames=frames)


def face_centered_plan(
    detections: list[list[Box]],
    frame_w: int,
    frame_h: int,
    dst_w: int,
    dst_h: int,
    *,
    smoothing: float = 0.5,
) -> dict[str, Any]:
    """Plan one destination-aspect crop per frame, following the primary face.

    ``detections[f]`` lists the face boxes of frame ``f``. Faces are associated
    into tracks, the dominant track is kept and its centre is smoothed with an
    exponential moving average: ``smoothing`` (clamped to ``[0, 1]``) is the
    weight kept from the previous frame, so 0 follows the detector exactly and
    1 freezes on the first centre. Frames where the face was missed hold the
    last centre. Each crop is clamped inside the frame; with no face at all it
    falls back to the centred static crop.

    Returns ``{"crop_w", "crop_h", "track_id", "frames"}`` where ``frames`` has
    one ``{"x", "y", "w", "h"}`` entry per input frame (empty for no input).
    """
    crop_w, crop_h = _fit_crop(frame_w, frame_h, dst_w, dst_h)
    static_x = (frame_w - crop_w) // 2
    static_y = (frame_h - crop_h) // 2
    factor = min(max(smoothing, 0.0), 1.0)

    primary = primary_track(track_faces(detections))
    if primary is None:
        return {
            "crop_w": crop_w,
            "crop_h": crop_h,
            "track_id": None,
            "frames": [{"x": static_x, "y": static_y, "w": crop_w, "h": crop_h} for _ in detections],
        }

    # Track boxes only exist on matched frames; walk the detections in order and
    # consume the next box when the current frame holds its detection, holding
    # the last centre across bridged frames.
    centres: list[tuple[float, float]] = []
    first = primary.boxes[0]
    last_cx = first.x + first.w / 2.0
    last_cy = first.y + first.h / 2.0
    box_index = 0
    for frame, boxes in enumerate(detections):
        if box_index < len(primary.boxes) and primary.start_f <= frame <= primary.end_f:
            target = primary.boxes[box_index]
            if any(iou(target, det) >= _IOU_MATCH for det in boxes):
                last_cx = target.x + target.w / 2.0
                last_cy = target.y + target.h / 2.0
                box_index += 1
        centres.append((last_cx, last_cy))

    smoothed: list[tuple[float, float]] = []
    prev_cx, prev_cy = centres[0]
    for cx, cy in centres:
        prev_cx = factor * prev_cx + (1.0 - factor) * cx
        prev_cy = factor * prev_cy + (1.0 - factor) * cy
        smoothed.append((prev_cx, prev_cy))

    max_x = frame_w - crop_w
    max_y = frame_h - crop_h
    frames = [
        {
            "x": min(max(round(cx - crop_w / 2.0), 0), max_x),
            "y": min(max(round(cy - crop_h / 2.0), 0), max_y),
            "w": crop_w,
            "h": crop_h,
        }
        for cx, cy in smoothed
    ]
    return {"crop_w": crop_w, "crop_h": crop_h, "track_id": primary.track_id, "frames": frames}


def _fit_crop(frame_w: int, frame_h: int, dst_w: int, dst_h: int) -> tuple[int, int]:
    """Return the largest crop of the ``dst_w``:``dst_h`` aspect that fits the frame."""
    if frame_w <= 0 or frame_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("frame and destination sizes must be positive")
    dst_ar = dst_w / dst_h
    if frame_w / frame_h > dst_ar:
        return max(1, int(frame_h * dst_ar)), frame_h
    return frame_w, max(1, int(frame_w / dst_ar))


def crop_path(plan: list[tuple[int, int, int, int]]) -> str:
    """Turn per-frame ``(x, y, w, h)`` crops into one ffmpeg crop expression.

    The crop size must be constant across frames (as produced by
    :func:`face_centered_plan`); ``x`` and ``y`` are expressed as a piecewise
    linear interpolation on ffmpeg's frame counter ``n``, with repeated values
    collapsed to a single term. The result is meant to be used as
    ``crop=w:h:x='…':y='…'`` inside a filtergraph, so each expression is
    single-quoted for ffmpeg's filter argument escaping.
    """
    if not plan:
        raise ValueError("crop plan is empty")
    width, height = plan[0][2], plan[0][3]
    if any(w != width or h != height for _, _, w, h in plan):
        raise ValueError("crop size must stay constant across frames")
    xs = _piecewise_expr([x for x, _, _, _ in plan])
    ys = _piecewise_expr([y for _, y, _, _ in plan])
    return f"crop={width}:{height}:x='{xs}':y='{ys}'"


def _piecewise_expr(values: list[int]) -> str:
    """Interpolate ``values`` over the frame counter ``n`` as an ffmpeg expression."""
    if not values:
        return "0"
    if all(value == values[0] for value in values):
        return str(values[0])
    # Keep the frame before each change so the interpolation matches the plan
    # exactly on integer frames and holds between changes.
    keys = [0]
    for index in range(1, len(values)):
        if values[index] != values[index - 1]:
            if keys[-1] != index - 1:
                keys.append(index - 1)
            keys.append(index)
    if keys[-1] != len(values) - 1:
        keys.append(len(values) - 1)
    expr = str(values[-1])
    for start, end in zip(reversed(keys[:-1]), reversed(keys[1:]), strict=True):
        v_start, v_end = values[start], values[end]
        term = f"({v_start})+(({v_end})-({v_start}))*(n-{start})/{end - start}"
        expr = f"if(lt(n,{end}),{term},{expr})"
    return expr
