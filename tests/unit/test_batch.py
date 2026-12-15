"""Batch recipes: validation, naming, cache keys and planning."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from vicp.core.batch import ALLOWED_STEPS, BatchRecipe, BatchStep, cache_key, plan_batch
from vicp.core.media import ffmpeg_tools


def recipe(**extra: object) -> BatchRecipe:
    return BatchRecipe.model_validate({"steps": [{"tool": "cut_ranges", "args": {"ranges": [[0, 1]]}}], **extra})


def test_every_allowed_step_takes_input_and_output_paths() -> None:
    for name in ALLOWED_STEPS:
        params = inspect.signature(getattr(ffmpeg_tools, name)).parameters
        assert "input_path" in params and "output_path" in params, name


def test_step_validation() -> None:
    with pytest.raises(ValidationError, match="unknown batch step"):
        BatchStep(tool="not_a_tool")
    with pytest.raises(ValidationError, match="supplied by the batch runner"):
        BatchStep(tool="cut_ranges", args={"input_path": "x.mp4"})
    with pytest.raises(ValidationError, match="unexpected keyword argument"):
        BatchStep(tool="cut_ranges", args={"ranges": [[0, 1]], "nope": 1})


def test_recipe_validation_and_naming() -> None:
    with pytest.raises(ValidationError, match="not paths"):
        recipe(glob="../*.mp4")
    with pytest.raises(ValidationError, match="not paths"):
        recipe(suffix="/evil")
    with pytest.raises(ValidationError, match="not paths"):
        recipe(output_ext="../mp4")
    with pytest.raises(ValidationError):
        recipe(steps=[])
    custom = recipe(glob="*.mp4", suffix="_done", output_ext="mov")
    assert custom.matches("a.mp4") and not custom.matches("a.png")
    assert not custom.matches("a_done.mp4")  # never re-process our own outputs
    assert recipe(glob="*.mp4", skip_outputs=False).matches("a_batch.mp4")
    assert recipe(glob="*.mp4", suffix="").matches("a_batch.mp4")
    assert custom.output_name("a.mp4") == "a_done.mov"
    assert recipe(output_ext=None).output_name("clip.webm") == "clip_batch.webm"
    assert recipe().output_name("noext") == "noext_batch.mp4"
    assert recipe(suffix="").output_name("a.mp4") == "a.mp4"


def test_digest_is_canonical_and_cache_key_combines_input() -> None:
    one = BatchRecipe.model_validate(
        {"steps": [{"tool": "cut_ranges", "args": {"ranges": [[0, 1]], "overwrite": True}}]}
    )
    two = BatchRecipe.model_validate(
        {"steps": [{"tool": "cut_ranges", "args": {"overwrite": True, "ranges": [[0, 1]]}}]}
    )
    assert one.digest() == two.digest()  # argument order does not matter
    assert cache_key("a" * 64, one) == cache_key("a" * 64, two)
    assert cache_key("a" * 64, one) != cache_key("b" * 64, one)
    assert len(cache_key("a" * 64, one)) == 32


def test_plan_batch_marks_cache_hits_only_while_outputs_exist() -> None:
    r = recipe(glob="*.mp4")
    assets = [("a.mp4", "a" * 64), ("b.mp4", "b" * 64), ("notes.txt", "c" * 64)]
    cache = {cache_key("a" * 64, r): "a_batch.mp4", cache_key("b" * 64, r): "b_batch.mp4"}
    plan = plan_batch(assets, r, cache, known={"a.mp4", "b.mp4", "a_batch.mp4"})
    assert [item["asset"] for item in plan["items"]] == ["a.mp4", "b.mp4"]  # glob filters
    assert [item["status"] for item in plan["items"]] == ["cached", "pending"]  # b's output is gone
    assert plan["cached"] == 1 and plan["pending"] == 1 and plan["recipe"] == r.digest()
    forced = plan_batch(assets, r, cache, known={"a_batch.mp4", "b_batch.mp4"}, force=True)
    assert all(item["status"] == "pending" for item in forced["items"])
