"""Tests for the chroma key matting plan."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from vicp.core.chroma_key import BLUE, GREEN, KeyPlan, apply_key, ffmpeg_filter, plan, to_dict, validate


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


def test_apply_key_makes_the_key_colour_transparent() -> None:
    out = apply_key(Image.new("RGBA", (2, 3), (0, 255, 0, 255)), plan())
    assert out.mode == "RGBA"
    assert (np.asarray(out)[..., 3] == 0).all()


def test_apply_key_keeps_non_key_colours() -> None:
    out = np.asarray(apply_key(Image.new("RGBA", (2, 2), (255, 0, 0, 255)), plan()))
    assert (out[..., 3] == 255).all()
    assert (out[..., :3] == [255, 0, 0]).all()  # a red subject has no green spill to remove


def test_apply_key_soft_edge_follows_blend() -> None:
    edge = Image.new("RGBA", (1, 1), (0, 190, 0, 255))  # distance ~0.147: inside 0.1 .. 0.1 + 0.1
    soft = np.asarray(apply_key(edge, plan(similarity=0.1, blend=0.1)))[0, 0, 3]
    hard = np.asarray(apply_key(edge, plan(similarity=0.1, blend=0.0)))[0, 0, 3]
    assert 0 < soft < 255
    assert hard == 255  # zero blend is a hard threshold
    assert np.asarray(apply_key(edge, plan(similarity=0.3)))[0, 0, 3] == 0  # inside similarity


def test_apply_key_despill_reduces_the_key_channel() -> None:
    spill = Image.new("RGBA", (1, 1), (0, 200, 100, 255))
    channel = lambda d: int(np.asarray(apply_key(spill, plan(despill=d)))[0, 0, 1])
    assert (channel(0.0), channel(0.5), channel(1.0)) == (200, 150, 100)  # 1.0 clamps to max(red, blue)
    assert (np.asarray(apply_key(spill, plan(despill=0.5)))[0, 0, [0, 2]] == [0, 100]).all()


def test_apply_key_preserves_the_source_alpha() -> None:
    kept = np.asarray(apply_key(Image.new("RGBA", (1, 1), (255, 0, 0, 128)), plan()))
    keyed = np.asarray(apply_key(Image.new("RGBA", (1, 1), (0, 255, 0, 128)), plan()))
    assert kept[0, 0, 3] == 128
    assert keyed[0, 0, 3] == 0


def test_apply_key_preserves_size() -> None:
    out = apply_key(Image.new("RGBA", (7, 3), (0, 0, 0, 0)), plan())
    assert out.size == (7, 3)


def test_apply_key_rejects_an_invalid_plan() -> None:
    bad = KeyPlan(color=(0, 256, 0), similarity=-0.5, blend=0.1, despill=0.5)
    with pytest.raises(ValueError, match="color channel 1 256"):
        apply_key(Image.new("RGBA", (1, 1), (0, 255, 0, 255)), bad)
