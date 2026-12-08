"""Tests for the storyboard semantic diff."""

from __future__ import annotations

import json

import pytest

from vicp.core.storyboard_diff import SceneChange, StoryboardDiff, diff_storyboards, summarize, to_dict

OLD = [
    {"id": "s1", "shot_type": "wide", "prompt": "city"},
    {"id": "s2", "shot_type": "close", "prompt": "face"},
    {"id": "s3", "shot_type": "detail", "prompt": "chart"},
]

NEW = [
    {"id": "s1", "shot_type": "wide", "prompt": "city"},  # unchanged
    {"id": "s2", "shot_type": "close", "prompt": "smile"},  # changed: prompt
    {"id": "s4", "shot_type": "action", "prompt": "launch"},  # added; s3 removed
]


def test_diff_classifies_scenes() -> None:
    diff = diff_storyboards(OLD, NEW)
    assert diff.unchanged == ["s1"]
    assert diff.changed == ["s2"]
    assert diff.added == ["s4"]
    assert diff.removed == ["s3"]


def test_changes_carry_kind_and_fields() -> None:
    diff = diff_storyboards(OLD, NEW)
    assert diff.changes == [
        SceneChange(scene_id="s2", kind="changed", fields=["prompt"]),
        SceneChange(scene_id="s4", kind="added"),
        SceneChange(scene_id="s3", kind="removed"),
    ]


def test_nested_value_change_marks_top_level_field() -> None:
    old = [{"id": "s1", "visual": {"palette": ["red", "blue"], "camera": "wide"}}]
    new = [{"id": "s1", "visual": {"palette": ["red", "green"], "camera": "wide"}}]
    diff = diff_storyboards(old, new)
    assert diff.changed == ["s1"]
    assert diff.changes[0].fields == ["visual"]


def test_field_missing_on_one_side_counts_as_changed() -> None:
    old = [{"id": "s1", "prompt": "a", "duration_s": 2.0}]
    new = [{"id": "s1", "prompt": "a"}]
    diff = diff_storyboards(old, new)
    assert diff.changes == [SceneChange(scene_id="s1", kind="changed", fields=["duration_s"])]


def test_missing_field_differs_from_explicit_none() -> None:
    old = [{"id": "s1", "note": None}]
    new = [{"id": "s1"}]
    assert diff_storyboards(old, new).changes[0].fields == ["note"]


def test_scene_without_key_field_is_rejected() -> None:
    with pytest.raises(ValueError, match="missing the key field 'id'"):
        diff_storyboards([{"id": "s1"}], [{"shot_type": "wide"}])


def test_custom_key() -> None:
    old = [{"scene_id": "a", "value": 1}]
    new = [{"scene_id": "a", "value": 2}]
    diff = diff_storyboards(old, new, key="scene_id")
    assert diff.changes == [SceneChange(scene_id="a", kind="changed", fields=["value"])]


def test_non_string_ids_are_coerced() -> None:
    diff = diff_storyboards([{"id": 1, "value": 1}], [{"id": 1, "value": 2}])
    assert diff.changed == ["1"]


def test_empty_storyboards() -> None:
    assert diff_storyboards([], []) == StoryboardDiff()


def test_from_empty_to_full_is_all_added() -> None:
    diff = diff_storyboards([], NEW)
    assert diff.added == ["s1", "s2", "s4"]
    assert diff.changes == [
        SceneChange(scene_id="s1", kind="added"),
        SceneChange(scene_id="s2", kind="added"),
        SceneChange(scene_id="s4", kind="added"),
    ]


def test_summarize_counts_each_kind() -> None:
    assert summarize(diff_storyboards(OLD, NEW)) == "4 scenes: 1 added, 1 removed, 1 changed, 1 unchanged"


def test_summarize_empty() -> None:
    assert summarize(diff_storyboards([], [])) == "0 scenes: 0 added, 0 removed, 0 changed, 0 unchanged"


def test_to_dict_is_json_ready() -> None:
    data = to_dict(diff_storyboards(OLD, NEW))
    assert data == {
        "changes": [
            {"scene_id": "s2", "kind": "changed", "fields": ["prompt"]},
            {"scene_id": "s4", "kind": "added", "fields": []},
            {"scene_id": "s3", "kind": "removed", "fields": []},
        ],
        "added": ["s4"],
        "removed": ["s3"],
        "changed": ["s2"],
        "unchanged": ["s1"],
    }
    assert json.loads(json.dumps(data)) == data
