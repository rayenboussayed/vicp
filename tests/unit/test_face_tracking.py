"""Tests for face box tracking (OpenMontage #56)."""

from __future__ import annotations

import pytest

from vicp.core.face_tracking import Box, Track, iou, primary_track, smooth_track, to_dict, track_faces


def test_iou_identical_boxes() -> None:
    assert iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_disjoint_boxes() -> None:
    assert iou(Box(0, 0, 10, 10), Box(50, 50, 10, 10)) == 0.0


def test_iou_partial_overlap() -> None:
    # intersection 1x2 = 2, union 4 + 4 - 2 = 6
    assert iou(Box(0, 0, 2, 2), Box(1, 0, 2, 2)) == pytest.approx(1 / 3)


def test_iou_degenerate_box() -> None:
    assert iou(Box(0, 0, 0, 10), Box(0, 0, 10, 10)) == 0.0
    assert iou(Box(0, 0, -5, 10), Box(0, 0, 10, 10)) == 0.0


def test_track_faces_empty() -> None:
    assert track_faces([]) == []
    assert track_faces([[], []]) == []


def test_track_faces_follows_one_face() -> None:
    detections = [
        [Box(0, 0, 10, 10)],
        [Box(1, 0, 10, 10)],
        [Box(2, 0, 10, 10)],
    ]
    tracks = track_faces(detections)
    assert len(tracks) == 1
    track = tracks[0]
    assert track.track_id == 0
    assert track.start_f == 0
    assert track.end_f == 2
    assert len(track.boxes) == 3
    assert track.boxes[-1] == Box(2, 0, 10, 10)


def test_track_faces_keeps_distant_faces_apart() -> None:
    detections = [
        [Box(0, 0, 10, 10), Box(100, 100, 10, 10)],
        [Box(1, 0, 10, 10), Box(101, 100, 10, 10)],
    ]
    tracks = track_faces(detections)
    assert [t.track_id for t in tracks] == [0, 1]
    assert all(len(t.boxes) == 2 for t in tracks)
    assert tracks[0].boxes[0].x == 0
    assert tracks[1].boxes[0].x == 100


def test_track_faces_survives_max_gap() -> None:
    detections = [
        [Box(0, 0, 10, 10)],
        [],
        [],
        [Box(0, 0, 10, 10)],
    ]
    tracks = track_faces(detections, max_gap=2)
    assert len(tracks) == 1
    assert tracks[0].start_f == 0
    assert tracks[0].end_f == 3
    # boxes hold matched frames only; the two missed frames are bridged
    assert len(tracks[0].boxes) == 2


def test_track_faces_drops_after_max_gap() -> None:
    detections = [
        [Box(0, 0, 10, 10)],
        [],
        [],
        [Box(0, 0, 10, 10)],
    ]
    tracks = track_faces(detections, max_gap=1)
    assert len(tracks) == 2
    assert tracks[1].track_id == 1
    assert tracks[1].start_f == 3


def test_track_faces_greedy_takes_best_overlap_first() -> None:
    # Frame 0: track A at x=0, track B at x=5.
    # Frame 1: d0 overlaps B best, d1 overlaps A best. Greedy must pair d1-A
    # (IoU 1.0) before d0-B (IoU ~0.82), not assign A-d0 first.
    detections = [
        [Box(0, 0, 10, 10), Box(5, 0, 10, 10)],
        [Box(4, 0, 10, 10), Box(0, 0, 10, 10)],
    ]
    tracks = track_faces(detections)
    assert len(tracks) == 2
    assert tracks[0].boxes[-1] == Box(0, 0, 10, 10)
    assert tracks[1].boxes[-1] == Box(4, 0, 10, 10)


def test_track_faces_respects_iou_threshold() -> None:
    # Shift of 8 px leaves IoU 2*10 / (100 + 100 - 20) = 0.111
    detections = [[Box(0, 0, 10, 10)], [Box(8, 0, 10, 10)]]
    assert len(track_faces(detections, iou_threshold=0.3)) == 2
    assert len(track_faces(detections, iou_threshold=0.1)) == 1


def test_primary_track() -> None:
    assert primary_track([]) is None
    short_big = Track(track_id=0, boxes=[Box(0, 0, 20, 20)], start_f=0, end_f=0)
    long_small = Track(track_id=1, boxes=[Box(0, 0, 10, 10)] * 3, start_f=0, end_f=2)
    # 400 * 1 = 400 vs 300 * 3 = 900
    assert primary_track([short_big, long_small]) is long_small
    assert primary_track([long_small, short_big]) is long_small


def test_primary_track_tie_keeps_first() -> None:
    first = Track(track_id=0, boxes=[Box(0, 0, 10, 10)], start_f=0, end_f=0)
    second = Track(track_id=1, boxes=[Box(50, 50, 10, 10)], start_f=0, end_f=0)
    assert primary_track([first, second]) is first


def test_smooth_track_moving_average_of_centres() -> None:
    track = Track(
        track_id=7,
        boxes=[Box(0, 0, 10, 10), Box(100, 0, 10, 10), Box(200, 0, 10, 10)],
        start_f=0,
        end_f=2,
    )
    smoothed = smooth_track(track, window=3)
    assert smoothed.track_id == 7
    assert smoothed.start_f == 0
    assert smoothed.end_f == 2
    assert len(smoothed.boxes) == 3
    # centres 5, 105, 205; averaged with clamped edges: 55, 105, 155
    assert [b.x for b in smoothed.boxes] == pytest.approx([50.0, 100.0, 150.0])
    assert all(b.w == 10 and b.h == 10 for b in smoothed.boxes)
    # the input track is untouched
    assert track.boxes[0] == Box(0, 0, 10, 10)


def test_smooth_track_window_one_is_a_copy() -> None:
    track = Track(track_id=0, boxes=[Box(3, 4, 10, 10)], start_f=0, end_f=0)
    smoothed = smooth_track(track, window=1)
    assert smoothed == track
    assert smoothed is not track
    assert smoothed.boxes is not track.boxes


def test_smooth_track_preserves_score() -> None:
    track = Track(track_id=0, boxes=[Box(0, 0, 10, 10, score=0.4), Box(10, 0, 10, 10, score=0.9)], start_f=0, end_f=1)
    smoothed = smooth_track(track, window=3)
    assert [b.score for b in smoothed.boxes] == [0.4, 0.9]


def test_to_dict() -> None:
    tracks = [
        Track(track_id=0, boxes=[Box(1, 2, 3, 4, score=0.5)], start_f=0, end_f=0),
        Track(track_id=1, boxes=[Box(5, 6, 7, 8), Box(9, 10, 11, 12)], start_f=2, end_f=3),
    ]
    data = to_dict(tracks)
    assert len(data) == 2
    assert data[0] == {
        "track_id": 0,
        "start_f": 0,
        "end_f": 0,
        "boxes": [{"x": 1, "y": 2, "w": 3, "h": 4, "score": 0.5}],
    }
    assert data[1]["track_id"] == 1
    assert data[1]["start_f"] == 2
    assert data[1]["end_f"] == 3
    assert len(data[1]["boxes"]) == 2
    assert data[1]["boxes"][1]["x"] == 9
