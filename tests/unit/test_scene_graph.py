"""Tests for the scene graph planning."""

from __future__ import annotations

import pytest

from vicp.core.scene_graph import (
    Scene,
    ScenePlan,
    auto_duration,
    plan_scenes,
    scene_at,
    to_dict,
    validate,
)


def test_plan_sequential() -> None:
    plan = plan_scenes([2.0, 3.0, 4.0])
    assert [scene.name for scene in plan.scenes] == ["scene_1", "scene_2", "scene_3"]
    assert [(scene.start_s, scene.end_s) for scene in plan.scenes] == [(0.0, 2.0), (2.0, 5.0), (5.0, 9.0)]
    assert plan.overlaps_s == 0.0
    assert plan.total_s == pytest.approx(9.0)
    assert plan.crossfades == []


def test_plan_custom_names() -> None:
    plan = plan_scenes([1.0, 2.0], names=["intro", "outro"])
    assert [scene.name for scene in plan.scenes] == ["intro", "outro"]


def test_plan_names_must_match_lengths() -> None:
    with pytest.raises(ValueError, match="names"):
        plan_scenes([1.0], names=["a", "b"])


def test_plan_rejects_negative_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        plan_scenes([1.0], overlap_s=-0.5)


def test_plan_empty() -> None:
    plan = plan_scenes([])
    assert plan.scenes == []
    assert plan.total_s == 0.0
    assert plan.crossfades == []


def test_plan_overlaps_and_crossfades() -> None:
    plan = plan_scenes([4.0, 4.0, 4.0], overlap_s=1.0)
    assert [(scene.start_s, scene.end_s) for scene in plan.scenes] == [(0.0, 4.0), (3.0, 7.0), (6.0, 10.0)]
    assert plan.overlaps_s == 1.0
    assert plan.total_s == pytest.approx(10.0)  # 12 s of scenes minus 2 joins of 1 s
    assert plan.crossfades == [("scene_1", "scene_2", 1.0), ("scene_2", "scene_3", 1.0)]


def test_plan_single_scene_has_no_crossfade() -> None:
    plan = plan_scenes([3.0], overlap_s=1.0)
    assert plan.total_s == pytest.approx(3.0)
    assert plan.crossfades == []


def test_scene_at_inside() -> None:
    plan = plan_scenes([2.0, 3.0])
    assert scene_at(plan, 0.5) == plan.scenes[0]
    assert scene_at(plan, 3.5) == plan.scenes[1]


def test_scene_at_boundaries() -> None:
    plan = plan_scenes([2.0, 3.0])
    # The start of the plan belongs to the first scene...
    assert scene_at(plan, 0.0) == plan.scenes[0]
    # ...a join to the later scene (last wins)...
    assert scene_at(plan, 2.0) == plan.scenes[1]
    # ...and the end of the plan to the last scene.
    assert scene_at(plan, 5.0) == plan.scenes[1]


def test_scene_at_outside() -> None:
    plan = plan_scenes([2.0, 3.0])
    assert scene_at(plan, -0.1) is None
    assert scene_at(plan, 5.1) is None
    assert scene_at(plan_scenes([]), 0.0) is None


def test_scene_at_overlap_last_wins() -> None:
    plan = plan_scenes([4.0, 4.0], overlap_s=1.0)
    # 3.5 s lies in both scenes; the incoming scene wins.
    assert scene_at(plan, 3.5) == plan.scenes[1]
    assert scene_at(plan, 2.5) == plan.scenes[0]


def test_auto_duration_without_overlap_matches_total() -> None:
    plan = plan_scenes([2.0, 3.0, 4.0])
    assert auto_duration(plan) == pytest.approx(9.0)
    assert auto_duration(plan) == pytest.approx(plan.total_s)


def test_auto_duration_sums_lengths_with_overlap() -> None:
    plan = plan_scenes([4.0, 4.0, 4.0], overlap_s=1.0)
    assert auto_duration(plan) == pytest.approx(12.0)
    assert auto_duration(plan) == pytest.approx(plan.total_s + 2 * plan.overlaps_s)


def test_auto_duration_empty() -> None:
    assert auto_duration(plan_scenes([])) == 0.0


def test_validate_ok() -> None:
    assert validate(plan_scenes([2.0, 3.0], overlap_s=0.5)) == []


def test_validate_empty() -> None:
    assert validate(plan_scenes([])) == ["plan has no scenes"]


def test_validate_negative_length() -> None:
    plan = ScenePlan(scenes=[Scene("bad", 0.0, -1.0)], total_s=-1.0)
    errors = validate(plan)
    assert any("negative length" in error and "bad" in error for error in errors)


def test_validate_overlap_swallows_scene() -> None:
    plan = plan_scenes([1.0, 5.0], overlap_s=1.0)  # overlap == shortest length
    errors = validate(plan)
    assert any("overlap" in error for error in errors)


def test_validate_unordered_starts() -> None:
    plan = ScenePlan(scenes=[Scene("late", 2.0, 4.0), Scene("early", 0.0, 3.0)], total_s=4.0)
    errors = validate(plan)
    assert any("early" in error and "before" in error for error in errors)


def test_to_dict() -> None:
    plan = plan_scenes([2.0, 3.0], names=["a", "b"], overlap_s=0.5)
    data = to_dict(plan)
    assert data["overlaps_s"] == 0.5
    assert data["total_s"] == pytest.approx(4.5)
    assert data["scenes"] == [
        {"name": "a", "start_s": 0.0, "end_s": 2.0},
        {"name": "b", "start_s": 1.5, "end_s": 4.5},
    ]
    assert data["crossfades"] == [{"from": "a", "to": "b", "duration_s": 0.5}]
