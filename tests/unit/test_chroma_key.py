"""Tests for the chroma key matting plan."""

from __future__ import annotations

import json

import pytest

from vicp.core.chroma_key import BLUE, GREEN, KeyPlan, ffmpeg_filter, plan, to_dict, validate


def test_constants() -> None:
    assert GREEN == (0, 255, 0)
    assert BLUE == (0, 0, 255)


def test_plan_defaults() -> None:
    key_plan = plan()
    assert isinstance(key_plan, KeyPlan)
    assert key_plan == KeyPlan(color=GREEN, similarity=0.1, blend=0.1, despill=0.5)
    assert validate(key_plan) == []


def test_plan_custom() -> None:
    key_plan = plan(color=BLUE, similarity=0.2, blend=0.3, despill=0.4)
    assert key_plan.color == BLUE
    assert (key_plan.similarity, key_plan.blend, key_plan.despill) == (0.2, 0.3, 0.4)


def test_plan_bounds_are_inclusive() -> None:
    assert validate(plan(color=(0, 0, 0), similarity=0.0, blend=0.0, despill=0.0)) == []
    assert validate(plan(color=(255, 255, 255), similarity=1.0, blend=1.0, despill=1.0)) == []


def test_plan_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="similarity"):
        plan(similarity=-0.1)
    with pytest.raises(ValueError, match="blend"):
        plan(blend=1.5)
    with pytest.raises(ValueError, match="despill"):
        plan(despill=float("nan"))
    with pytest.raises(ValueError, match="color channel 1 256"):
        plan(color=(0, 256, 0))


def test_validate_reports_every_error() -> None:
    errors = validate(KeyPlan(color=(-1, 300, 0), similarity=-1.0, blend=2.0, despill=float("inf")))
    assert len(errors) == 5
    assert any("color channel 0" in error for error in errors)
    assert any("color channel 1" in error for error in errors)
    assert any(error.startswith("similarity") for error in errors)
    assert any(error.startswith("blend") for error in errors)
    assert any(error.startswith("despill") for error in errors)


def test_ffmpeg_filter_green() -> None:
    assert ffmpeg_filter(plan()) == "chromakey=0x00FF00:0.1:0.1,despill=type=green:mix=0.5"


def test_ffmpeg_filter_blue_and_formatting() -> None:
    assert ffmpeg_filter(plan(color=BLUE, similarity=0.25, blend=1.0, despill=0.0)) == (
        "chromakey=0x0000FF:0.25:1,despill=type=blue:mix=0"
    )


def test_to_dict_is_json_friendly() -> None:
    data = to_dict(plan())
    assert data == {"color": [0, 255, 0], "similarity": 0.1, "blend": 0.1, "despill": 0.5}
    assert json.loads(json.dumps(data)) == data
