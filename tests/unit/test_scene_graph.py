"""Tests for the scene graph planning."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from PIL import Image

from vicp.core.scene_graph import (
    Scene,
    ScenePlan,
    _scene_view,
    auto_duration,
    get_scene_info,
    plan_scenes,
    render_scenes,
    scene_at,
    to_dict,
    validate,
)
from vicp.core.schemas import ColorSource, Layer, Timeline, Transition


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


RED, BLUE = "#ff0000", "#0000ff"


class FakeCompositor:
    """Duck-typed compositor: a real timeline and solid-colour frames."""

    def __init__(self, tl: Timeline, colors: list[str], *, as_array: bool = False) -> None:
        self.tl = tl
        self.colors = colors
        self.as_array = as_array
        self.calls: list[tuple[int, int]] = []  # (frame, timeline end the compositor saw)

    def frame(self, f: int) -> Any:
        self.calls.append((f, self.tl.duration_f))
        img = Image.new("RGB", (8, 8), self.colors[len(self.calls) - 1])
        return np.asarray(img) if self.as_array else img


def _pixels(images: list[Image.Image]) -> list[tuple[int, ...]]:
    return [image.convert("RGB").getpixel((0, 0)) for image in images]


def test_get_scene_info_inside() -> None:
    plan = plan_scenes([2.0, 3.0])
    assert get_scene_info(plan, 0.5) == {
        "name": "scene_1",
        "index": 0,
        "start_s": 0.0,
        "end_s": 2.0,
        "local_t": 0.5,
        "progress": 0.25,
    }
    second = get_scene_info(plan, 3.5)
    assert second["name"] == "scene_2"
    assert second["index"] == 1
    assert second["local_t"] == pytest.approx(1.5)
    assert second["progress"] == pytest.approx(0.5)


def test_get_scene_info_boundaries() -> None:
    plan = plan_scenes([2.0, 3.0])
    start = get_scene_info(plan, 0.0)
    assert (start["name"], start["progress"]) == ("scene_1", 0.0)
    # A join belongs to the later scene, which starts there with no progress yet.
    join = get_scene_info(plan, 2.0)
    assert (join["name"], join["index"], join["local_t"], join["progress"]) == ("scene_2", 1, 0.0, 0.0)
    end = get_scene_info(plan, 5.0)
    assert (end["name"], end["progress"]) == ("scene_2", 1.0)


def test_get_scene_info_outside() -> None:
    plan = plan_scenes([2.0, 3.0])
    assert get_scene_info(plan, -0.1) == {}
    assert get_scene_info(plan, 5.1) == {}
    assert get_scene_info(plan_scenes([]), 0.0) == {}


def test_get_scene_info_overlap_reports_incoming_scene() -> None:
    plan = plan_scenes([4.0, 4.0], overlap_s=1.0)
    info = get_scene_info(plan, 3.5)
    assert info["name"] == "scene_2"
    assert info["local_t"] == pytest.approx(0.5)
    assert info["progress"] == pytest.approx(0.125)


def test_render_scenes_no_overlap_count_and_unchanged() -> None:
    tl = Timeline(fps=10, duration_f=50)
    plan = plan_scenes([2.0, 3.0])
    blended = render_scenes(FakeCompositor(tl, [RED] * 20 + [BLUE] * 30), plan)
    hard = render_scenes(FakeCompositor(tl, [RED] * 20 + [BLUE] * 30), plan, crossfade=False)
    assert len(blended) == 50
    assert _pixels(blended) == _pixels(hard)


def test_render_scenes_crossfades_overlap() -> None:
    tl = Timeline(fps=10, duration_f=30)
    plan = plan_scenes([2.0, 2.0], overlap_s=1.0)  # 30 frames, overlap frames 10..19
    frames = render_scenes(FakeCompositor(tl, [RED] * 20 + [BLUE] * 20), plan)
    assert len(frames) == 30
    assert frames[9].getpixel((0, 0)) == (255, 0, 0)
    assert frames[20].getpixel((0, 0)) == (0, 0, 255)
    first, middle, last = (frames[f].getpixel((0, 0)) for f in (10, 15, 19))
    for pixel in (first, middle, last):
        assert pixel not in {(255, 0, 0), (0, 0, 255)}  # a blend, not either pure colour
    # The blend moves from the outgoing colour to the incoming one.
    assert first[0] > middle[0] > last[0]
    assert first[2] < middle[2] < last[2]


def test_render_scenes_without_crossfade_hard_cuts_overlap() -> None:
    tl = Timeline(fps=10, duration_f=30)
    plan = plan_scenes([2.0, 2.0], overlap_s=1.0)
    frames = render_scenes(FakeCompositor(tl, [RED] * 20 + [BLUE] * 20), plan, crossfade=False)
    assert len(frames) == 30
    assert frames[9].getpixel((0, 0)) == (255, 0, 0)
    assert frames[10].getpixel((0, 0)) == (0, 0, 255)  # the later scene wins in the overlap


def test_render_scenes_sets_each_scene_range_and_restores_the_timeline() -> None:
    tl = Timeline(fps=10, duration_f=30)
    plan = plan_scenes([2.0, 2.0], overlap_s=1.0)
    fake = FakeCompositor(tl, [RED] * 20 + [BLUE] * 20)
    render_scenes(fake, plan)
    assert fake.tl is tl
    assert [f for f, _ in fake.calls] == list(range(0, 20)) + list(range(10, 30))
    assert {end for _, end in fake.calls} == {20, 30}  # each scene rendered under its own range


def test_render_scenes_accepts_array_frames() -> None:
    tl = Timeline(fps=10, duration_f=20)
    plan = plan_scenes([2.0])
    colors = [RED] * 20
    from_image = render_scenes(FakeCompositor(tl, colors), plan)
    from_array = render_scenes(FakeCompositor(tl, colors, as_array=True), plan)
    assert _pixels(from_image) == _pixels(from_array)


def test_scene_view_narrows_layers_and_transitions() -> None:
    inside = Layer(id="inside", start_f=5, end_f=25, source=ColorSource(color=RED))
    outside = Layer(id="outside", start_f=25, end_f=40, source=ColorSource(color=BLUE))
    tl = Timeline(
        fps=10,
        duration_f=40,
        layers=[inside, outside],
        transitions=[Transition(at_f=10, type="flash"), Transition(at_f=30, type="wipe")],
    )
    view = _scene_view(tl, 0, 20)
    assert view.duration_f == 20
    assert [layer.id for layer in view.layers] == ["inside"]
    assert [transition.at_f for transition in view.transitions] == [10]
    # The source timeline is untouched.
    assert [layer.id for layer in tl.layers] == ["inside", "outside"]
