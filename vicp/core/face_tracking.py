"""Face box tracking across frames (OpenMontage #56).

Turns per-frame face detections into :class:`Track` objects: :func:`track_faces`
associates detections frame to frame by greedy IoU matching and lets a track
survive a few missed frames, :func:`primary_track` picks the dominant face,
:func:`smooth_track` stabilises a track's centres and :func:`to_dict`
serialises tracks for a storyboard or an auto-reframe consumer. Pure Python,
no framework dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass
class Box:
    """A face box in pixel or fraction coordinates, origin at the top left.

    ``x``/``y`` are the top-left corner, ``w``/``h`` the size and ``score`` the
    detector confidence (1.0 when the detector does not report one).
    """

    x: float
    y: float
    w: float
    h: float
    score: float = 1.0


@dataclass
class Track:
    """One face followed through a video.

    ``boxes`` holds one box per matched frame, in frame order. When a track
    bridged missed frames (see :func:`track_faces`) it is shorter than the
    ``start_f``..``end_f`` span.
    """

    track_id: int
    boxes: list[Box]
    start_f: int
    end_f: int


def iou(a: Box, b: Box) -> float:
    """Return the intersection over union of ``a`` and ``b`` in ``[0, 1]``.

    A box with non-positive area has no overlap, so the result is 0.0.
    """
    area_a = a.w * a.h
    area_b = b.w * b.h
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    intersection = ix * iy
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def track_faces(detections: list[list[Box]], iou_threshold: float = 0.3, max_gap: int = 2) -> list[Track]:
    """Associate per-frame detections into tracks with greedy IoU matching.

    ``detections[f]`` is the list of face boxes found in frame ``f``. For each
    frame every still-alive track is paired with every detection whose IoU
    against the track's last box reaches ``iou_threshold``; pairs are taken
    best-overlap first, so each track and each detection is used at most once.
    A track survives up to ``max_gap`` missed frames before it is dropped, and
    unmatched detections start new tracks with increasing ids.

    Returns the tracks in creation order.
    """
    gap = max(0, max_gap)
    tracks: list[Track] = []
    last_frame: list[int] = []
    next_id = 0
    for frame, boxes in enumerate(detections):
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            if frame - last_frame[track_index] - 1 > gap:
                continue
            last_box = track.boxes[-1]
            for det_index, det in enumerate(boxes):
                overlap = iou(last_box, det)
                if overlap >= iou_threshold:
                    candidates.append((overlap, track_index, det_index))
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for _, track_index, det_index in candidates:
            if track_index in used_tracks or det_index in used_dets:
                continue
            used_tracks.add(track_index)
            used_dets.add(det_index)
            track = tracks[track_index]
            track.boxes.append(boxes[det_index])
            track.end_f = frame
            last_frame[track_index] = frame
        for det_index, det in enumerate(boxes):
            if det_index in used_dets:
                continue
            tracks.append(Track(track_id=next_id, boxes=[det], start_f=frame, end_f=frame))
            last_frame.append(frame)
            next_id += 1
    return tracks


def primary_track(tracks: list[Track]) -> Track | None:
    """Return the dominant track, or ``None`` for an empty list.

    The score is total box area times track length (number of boxes), so a
    large face seen for many frames wins over a brief or small one. Ties keep
    the earliest track.
    """
    best: Track | None = None
    best_score = -1.0
    for track in tracks:
        total_area = sum(box.w * box.h for box in track.boxes)
        score = total_area * len(track.boxes)
        if score > best_score:
            best_score = score
            best = track
    return best


def smooth_track(track: Track, window: int = 3) -> Track:
    """Return a copy of ``track`` with moving-average smoothed box centres.

    Each centre is averaged over the ``window``-sized neighbourhood around its
    box, clamped at the track's ends; width, height, score, id and frame span
    are kept. ``window`` of 1 or less returns an unchanged copy.
    """
    boxes = track.boxes
    if window <= 1 or len(boxes) <= 1:
        return Track(track_id=track.track_id, boxes=list(boxes), start_f=track.start_f, end_f=track.end_f)
    half = window // 2
    smoothed: list[Box] = []
    for index, box in enumerate(boxes):
        lo = max(0, index - half)
        hi = min(len(boxes), index + half + 1)
        span = boxes[lo:hi]
        cx = sum(b.x + b.w / 2.0 for b in span) / len(span)
        cy = sum(b.y + b.h / 2.0 for b in span) / len(span)
        smoothed.append(Box(x=cx - box.w / 2.0, y=cy - box.h / 2.0, w=box.w, h=box.h, score=box.score))
    return Track(track_id=track.track_id, boxes=smoothed, start_f=track.start_f, end_f=track.end_f)


def to_dict(tracks: list[Track]) -> list[dict[str, Any]]:
    """Serialise ``tracks`` to plain dicts."""
    return [
        {
            "track_id": track.track_id,
            "start_f": track.start_f,
            "end_f": track.end_f,
            "boxes": [{"x": b.x, "y": b.y, "w": b.w, "h": b.h, "score": b.score} for b in track.boxes],
        }
        for track in tracks
    ]


def detections_to_boxes(detections: list[list[dict[str, float]]], *, field: str = "face_detections") -> list[list[Box]]:
    """Convert per-frame ``{"x", "y", "w", "h"}`` dicts into :class:`Box` lists.

    ``score`` is optional (default 1.0). Raises ``ValueError`` naming the frame
    and box when a required key is missing, a value is not a finite number, or
    the box has no positive area.
    """
    frames: list[list[Box]] = []
    for frame_index, frame in enumerate(detections):
        boxes: list[Box] = []
        for box_index, det in enumerate(frame):
            where = f"{field}[{frame_index}][{box_index}]"
            x = _detection_value(det, "x", where)
            y = _detection_value(det, "y", where)
            w = _detection_value(det, "w", where)
            h = _detection_value(det, "h", where)
            score = _detection_value(det, "score", where, default=1.0)
            if w <= 0.0 or h <= 0.0:
                raise ValueError(f"{where}: w and h must be positive, got w={w}, h={h}")
            boxes.append(Box(x=x, y=y, w=w, h=h, score=score))
        frames.append(boxes)
    return frames


def _detection_value(det: Mapping[str, object], key: str, where: str, default: float | None = None) -> float:
    """One validated numeric field of a detection dict, with a located error."""
    if key not in det:
        if default is not None:
            return default
        raise ValueError(f"{where}: missing {key!r}")
    value = det[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: {key!r} must be a finite number, got {value!r}")
    return float(value)
