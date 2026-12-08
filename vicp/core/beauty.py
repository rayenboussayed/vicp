"""Beauty / skin-smoothing filter planning (OpenFilm beauty feature).

A :class:`BeautyPlan` describes a beauty pass: how strongly to smooth skin,
sharpen detail, lift brightness and warm the colour. :func:`plan` builds and
validates one, :func:`validate` reports problems without raising,
:func:`ffmpeg_filter` turns it into ffmpeg ``smartblur`` + ``unsharp`` + ``eq``
filters and :func:`to_dict` serialises it.

No face-landmark model ships with vicp (none is available offline), so the
caller supplies a :class:`FaceLandmarks` record: :func:`plan_from_landmarks`
scales a plan by the face's on-screen size, :func:`skin_mask_regions` turns
the landmarks into the skin boxes to smooth and
:func:`ffmpeg_filter_regions` composes a per-region ``crop`` + ``smartblur`` +
``overlay`` graph so only those boxes are smoothed. Pure Python, no framework
dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_BOUNDS: dict[str, tuple[float, float]] = {
    "smoothing": (0.0, 1.0),
    "sharpen": (0.0, 1.0),
    "brightness": (-1.0, 1.0),
    "warmth": (-1.0, 1.0),
}


@dataclass
class BeautyPlan:
    """Parameters for a beauty / skin-smoothing pass.

    ``smoothing`` blurs skin texture with ``smartblur`` and ``sharpen`` restores
    detail with ``unsharp``; both lie in ``[0, 1]``. ``brightness`` lifts or
    lowers the image and ``warmth`` tilts the colour towards saturation, both in
    ``[-1, 1]`` with 0 meaning untouched.
    """

    smoothing: float = 0.4
    sharpen: float = 0.2
    brightness: float = 0.0
    warmth: float = 0.0


def validate(p: BeautyPlan) -> list[str]:
    """Return every problem with ``p``; an empty list means it is usable."""
    errors: list[str] = []
    for name, (low, high) in _BOUNDS.items():
        value = getattr(p, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{name} must be a number, got {value!r}")
            continue
        if not math.isfinite(value):
            errors.append(f"{name} must be finite, got {value!r}")
        elif value < low or value > high:
            errors.append(f"{name} must be between {low:g} and {high:g}, got {value!r}")
    return errors


def plan(
    smoothing: float = 0.4,
    sharpen: float = 0.2,
    brightness: float = 0.0,
    warmth: float = 0.0,
) -> BeautyPlan:
    """Build a :class:`BeautyPlan`, raising ``ValueError`` when a value is out of range."""
    p = BeautyPlan(
        smoothing=float(smoothing),
        sharpen=float(sharpen),
        brightness=float(brightness),
        warmth=float(warmth),
    )
    errors = validate(p)
    if errors:
        raise ValueError("; ".join(errors))
    return p


def _smoothing_filter(p: BeautyPlan) -> str:
    """Return the ``smartblur`` pass for ``p`` (radius grows with the amount)."""
    radius = 1.0 + 4.0 * p.smoothing
    return f"smartblur=luma_radius={radius:.3f}:luma_strength={p.smoothing:.3f}:luma_threshold=0.0"


def _detail_filters(p: BeautyPlan) -> list[str]:
    """Return the non-smoothing passes for ``p``: ``unsharp`` and ``eq``."""
    parts: list[str] = []
    if p.sharpen > 0.0:
        parts.append(f"unsharp=5:5:{p.sharpen:.3f}:5:5:0.0")
    if p.brightness != 0.0 or p.warmth != 0.0:
        parts.append(f"eq=brightness={p.brightness:.3f}:saturation={1.0 + p.warmth:.3f}")
    return parts


def ffmpeg_filter(p: BeautyPlan) -> str:
    """Return an ffmpeg filter chain for ``p``.

    Each pass is emitted only when it would change the picture: ``smartblur``
    for smoothing (its radius grows with the amount), ``unsharp`` for
    sharpening and ``eq`` for brightness or warmth (mapped onto saturation).
    A plan with nothing set returns ``"null"``, ffmpeg's no-op filter.
    """
    parts: list[str] = []
    if p.smoothing > 0.0:
        parts.append(_smoothing_filter(p))
    parts.extend(_detail_filters(p))
    return ",".join(parts) if parts else "null"


def to_dict(p: BeautyPlan) -> dict[str, float]:
    """Serialise ``p`` to a plain dict."""
    return {
        "smoothing": p.smoothing,
        "sharpen": p.sharpen,
        "brightness": p.brightness,
        "warmth": p.warmth,
    }


@dataclass
class FaceLandmarks:
    """Normalised facial landmarks for landmark-driven beauty.

    Every coordinate is a fraction of the frame in ``[0, 1]`` with the origin
    at the top left: ``left_eye``, ``right_eye``, ``mouth_center`` and ``chin``
    are ``(x, y)`` points and ``bbox`` is ``(x, y, width, height)`` around the
    face. No landmark detector ships with vicp (there is no offline ML model),
    so the caller supplies these values.
    """

    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    mouth_center: tuple[float, float]
    chin: tuple[float, float]
    bbox: tuple[float, float, float, float]

    def validate(self) -> list[str]:
        """Return every problem with these landmarks; an empty list means they are usable."""
        errors: list[str] = []
        for name, point in (
            ("left_eye", self.left_eye),
            ("right_eye", self.right_eye),
            ("mouth_center", self.mouth_center),
            ("chin", self.chin),
        ):
            errors.extend(_validate_point(name, point))
        errors.extend(_validate_bbox(self.bbox))
        return errors


def _validate_unit(name: str, value: object) -> list[str]:
    """Validate one normalised coordinate."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return [f"{name} must be a number, got {value!r}"]
    if not math.isfinite(value):
        return [f"{name} must be finite, got {value!r}"]
    if value < 0.0 or value > 1.0:
        return [f"{name} must be between 0 and 1, got {value!r}"]
    return []


def _validate_point(name: str, point: object) -> list[str]:
    """Validate an ``(x, y)`` pair of normalised coordinates."""
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return [f"{name} must be an (x, y) pair, got {point!r}"]
    errors: list[str] = []
    for axis, value in zip(("x", "y"), point, strict=True):
        errors.extend(_validate_unit(f"{name}.{axis}", value))
    return errors


def _validate_bbox(bbox: object) -> list[str]:
    """Validate an ``(x, y, width, height)`` box of normalised coordinates."""
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return [f"bbox must be an (x, y, width, height) tuple, got {bbox!r}"]
    errors: list[str] = []
    for axis, value in zip(("x", "y", "width", "height"), bbox, strict=True):
        errors.extend(_validate_unit(f"bbox.{axis}", value))
    if errors:
        return errors
    x, y, width, height = (float(value) for value in bbox)
    if width <= 0.0 or height <= 0.0:
        errors.append(f"bbox width and height must be positive, got {width!r} x {height!r}")
    if x + width > 1.0 or y + height > 1.0:
        errors.append(f"bbox must fit inside the frame, got x + width = {x + width!r}, y + height = {y + height!r}")
    return errors


def plan_from_landmarks(lm: FaceLandmarks, *, base: BeautyPlan | None = None) -> BeautyPlan:
    """Derive a :class:`BeautyPlan` from face landmarks.

    The face's on-screen size drives the strength: a bigger face gets stronger
    smoothing but weaker sharpening, because it covers more skin pixels (a
    stronger blur stays subtle) while unsharp on a large face brings pores
    back. Size is the mean of the bbox's linear extent (the square root of its
    area) and the normalised eye distance, both in ``[0, 1]``. ``base`` (the
    default plan when omitted) supplies the starting point; brightness and
    warmth are carried over unchanged.
    """
    errors = lm.validate()
    if errors:
        raise ValueError("; ".join(errors))
    p = base if base is not None else BeautyPlan()
    base_errors = validate(p)
    if base_errors:
        raise ValueError("; ".join(base_errors))
    _, _, width, height = (float(value) for value in lm.bbox)
    eye_distance = math.dist(lm.left_eye, lm.right_eye)
    size = min(1.0, 0.5 * math.sqrt(width * height) + 0.5 * min(1.0, eye_distance))
    return BeautyPlan(
        smoothing=p.smoothing + (1.0 - p.smoothing) * 0.5 * size,
        sharpen=p.sharpen * (1.0 - 0.5 * size),
        brightness=p.brightness,
        warmth=p.warmth,
    )


def skin_mask_regions(lm: FaceLandmarks) -> list[tuple[float, float, float, float]]:
    """Return the normalised skin boxes to smooth: forehead, cheeks, mouth.

    Each box is ``(x, y, width, height)`` in reading order - the forehead
    above the eye line, the left and right cheek under their eye, then the
    skin around the mouth. The eye distance sets the face scale (the bbox
    when the eyes coincide) and every box is clipped to the face bbox, so a
    region can never fall outside the face.
    """
    errors = lm.validate()
    if errors:
        raise ValueError("; ".join(errors))
    bx, by, bw, bh = (float(value) for value in lm.bbox)
    eye_x = (lm.left_eye[0] + lm.right_eye[0]) / 2.0
    eye_y = (lm.left_eye[1] + lm.right_eye[1]) / 2.0
    eye_distance = math.dist(lm.left_eye, lm.right_eye)
    scale = eye_distance if eye_distance > 1e-6 else 0.25 * min(bw, bh)
    candidates = [
        # Forehead: from just below the top of the bbox down to just above the eyes.
        (eye_x - 1.1 * scale, by + 0.06 * bh, 2.2 * scale, eye_y - 0.15 * scale - (by + 0.06 * bh)),
        # Cheeks: one under each eye.
        (lm.left_eye[0] - 0.45 * scale, lm.left_eye[1] + 0.25 * scale, 0.9 * scale, 1.1 * scale),
        (lm.right_eye[0] - 0.45 * scale, lm.right_eye[1] + 0.25 * scale, 0.9 * scale, 1.1 * scale),
        # Mouth: the skin around the lips.
        (lm.mouth_center[0] - 0.8 * scale, lm.mouth_center[1] - 0.25 * scale, 1.6 * scale, 0.8 * scale),
    ]
    regions: list[tuple[float, float, float, float]] = []
    for region in candidates:
        clipped = _clip_region(region, (bx, by, bw, bh))
        if clipped is not None:
            regions.append(clipped)
    return regions


def _clip_region(
    region: tuple[float, float, float, float],
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Clip ``region`` to ``bounds``; return ``None`` when nothing is left."""
    x, y, width, height = region
    bx, by, bw, bh = bounds
    x0, y0 = max(x, bx), max(y, by)
    x1, y1 = min(x + width, bx + bw), min(y + height, by + bh)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _region_to_pixels(
    region: tuple[float, float, float, float],
    index: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Validate one normalised region and return its ``(x, y, w, h)`` in pixels."""
    if not isinstance(region, (tuple, list)) or len(region) != 4:
        raise ValueError(f"region {index} must be an (x, y, width, height) tuple, got {region!r}")
    values: list[float] = []
    for name, value in zip(("x", "y", "width", "height"), region, strict=True):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"region {index} {name} must be a finite number, got {value!r}")
        values.append(float(value))
    x, y, width, height = values
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"region {index} width and height must be positive, got {width!r} x {height!r}")
    if x < -1e-9 or y < -1e-9 or x + width > 1.0 + 1e-9 or y + height > 1.0 + 1e-9:
        raise ValueError(
            f"region {index} leaves the frame: (x, y, width, height) = ({x:g}, {y:g}, {width:g}, {height:g}) "
            f"must lie inside [0, 1] x [0, 1]"
        )
    x0 = round(x * frame_w)
    y0 = round(y * frame_h)
    x1 = min(frame_w, round((x + width) * frame_w))
    y1 = min(frame_h, round((y + height) * frame_h))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError(f"region {index} is smaller than one pixel on a {frame_w}x{frame_h} frame")
    return (x0, y0, x1 - x0, y1 - y0)


def ffmpeg_filter_regions(
    plan: BeautyPlan,
    regions: list[tuple[float, float, float, float]],
    frame_w: int,
    frame_h: int,
) -> str:
    """Return an ffmpeg filter graph that smooths only ``regions`` of the frame.

    ``regions`` are normalised ``(x, y, width, height)`` boxes (for example
    from :func:`skin_mask_regions`) and must lie inside the ``frame_w`` x
    ``frame_h`` frame. Each region is cropped out of the frame, gets the
    plan's ``smartblur`` pass and is overlaid back at its own position, so
    skin is smoothed while hair, eyes and background keep their detail. The
    plan's remaining passes (``unsharp``, ``eq``) run once on the whole frame
    first. The graph reads ``[0:v]`` and ends on ``[out]``::

        [0:v]unsharp=...,eq=...[g];
        [g]split=3[base0][r0][r1];
        [r0]crop=w0:h0:x0:y0,smartblur=...[s0];
        [r1]crop=w1:h1:x1:y1,smartblur=...[s1];
        [base0][s0]overlay=x0:y0[o0];
        [o0][s1]overlay=x1:y1[out]

    Without regions there is no mask to honour, so the plain
    :func:`ffmpeg_filter` chain is returned inside the graph; with smoothing
    off the regions are validated but nothing is smoothed.
    """
    if isinstance(frame_w, bool) or not isinstance(frame_w, int) or frame_w <= 0:
        raise ValueError(f"frame_w must be a positive integer, got {frame_w!r}")
    if isinstance(frame_h, bool) or not isinstance(frame_h, int) or frame_h <= 0:
        raise ValueError(f"frame_h must be a positive integer, got {frame_h!r}")
    errors = validate(plan)
    if errors:
        raise ValueError("; ".join(errors))
    rects = [_region_to_pixels(region, index, frame_w, frame_h) for index, region in enumerate(regions)]
    if not rects or plan.smoothing <= 0.0:
        return f"[0:v]{ffmpeg_filter(plan)}[out]"

    parts: list[str] = []
    source = "[0:v]"
    detail = _detail_filters(plan)
    if detail:
        parts.append(f"[0:v]{','.join(detail)}[g]")
        source = "[g]"
    count = len(rects)
    split_outputs = "".join(f"[r{i}]" for i in range(count))
    parts.append(f"{source}split={count + 1}[b0]{split_outputs}")
    for i, (x, y, w, h) in enumerate(rects):
        parts.append(f"[r{i}]crop={w}:{h}:{x}:{y},{_smoothing_filter(plan)}[s{i}]")
    current = "[b0]"
    for i, (x, y, _w, _h) in enumerate(rects):
        output = "[out]" if i == count - 1 else f"[o{i}]"
        parts.append(f"{current}[s{i}]overlay={x}:{y}{output}")
        current = f"[o{i}]"
    return ";".join(parts)
