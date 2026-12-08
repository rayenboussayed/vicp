"""Tests for animated transform values."""

from __future__ import annotations

import pytest

from vicp.core.schemas import Transform
from vicp.core.transform_anim import ANIMATABLE, TransformTrack, from_keyframes, merge, sample, samples, to_dict


def _track() -> TransformTrack:
    """``x`` from 10 at t=1 to 30 at t=3, ``opacity`` from 1 at t=0 to 0 at t=2."""
    return from_keyframes(
        {
            "x": [{"t": 1.0, "value": 10.0}, {"t": 3.0, "value": 30.0}],
            "opacity": [{"t": 0.0, "value": 1.0}, {"t": 2.0, "value": 0.0}],
        }
    )


def test_animatable_names_real_transform_fields() -> None:
    assert set(ANIMATABLE) <= set(Transform.model_fields)
    assert len(ANIMATABLE) == len(set(ANIMATABLE))


def test_from_keyframes_builds_one_sorted_track_per_property() -> None:
    track = from_keyframes(
        {
            "x": [{"t": 1.0, "value": 5.0, "easing": "ease_in"}, {"t": 0.0, "value": 0.0}],
            "rotation": [{"t": 0.0, "value": 90.0}],
        }
    )
    assert set(track.tracks) == {"x", "rotation"}
    assert track.tracks["x"].property_name == "x"
    assert [(k.t, k.value, k.easing) for k in track.tracks["x"].keyframes] == [
        (0.0, 0.0, "linear"),
        (1.0, 5.0, "ease_in"),
    ]


def test_from_keyframes_empty() -> None:
    assert from_keyframes({}) == TransformTrack(tracks={})


def test_from_keyframes_rejects_unknown_property() -> None:
    with pytest.raises(ValueError, match="not animatable"):
        from_keyframes({"bogus": [{"t": 0.0, "value": 1.0}]})


def test_from_keyframes_rejects_duplicate_times() -> None:
    with pytest.raises(ValueError, match=r"duplicate keyframe time 1\.0"):
        from_keyframes({"x": [{"t": 1.0, "value": 0.0}, {"t": 1.0, "value": 1.0}]})


def test_sample_clamps_before_and_after() -> None:
    track = from_keyframes({"x": [{"t": 1.0, "value": 10.0}, {"t": 3.0, "value": 30.0}]})
    assert sample(track, 0.0).x == pytest.approx(10.0)
    assert sample(track, 1.0).x == pytest.approx(10.0)
    assert sample(track, 2.0).x == pytest.approx(20.0)
    assert sample(track, 3.0).x == pytest.approx(30.0)
    assert sample(track, 4.0).x == pytest.approx(30.0)


def test_sample_uses_left_keyframe_easing() -> None:
    track = from_keyframes({"x": [{"t": 1.0, "value": 10.0, "easing": "ease_in"}, {"t": 3.0, "value": 30.0}]})
    # ease_in at u=0.5 gives 0.125.
    assert sample(track, 2.0).x == pytest.approx(10.0 + 20.0 * 0.125)


def test_sample_multiple_properties() -> None:
    result = sample(_track(), 1.0)
    assert result.x == pytest.approx(10.0)
    assert result.opacity == pytest.approx(0.5)


def test_sample_keeps_transform_defaults_for_unsampled_properties() -> None:
    result = sample(from_keyframes({"x": [{"t": 0.0, "value": 0.25}]}), 1.0)
    defaults = Transform()
    assert result.x == pytest.approx(0.25)
    assert result.y == defaults.y == 0.5
    assert result.anchor == (0.5, 0.5)
    assert result.width is None
    assert result.height is None
    assert result.fit == "contain"
    assert result.scale == 1.0
    assert result.rotation == 0.0
    assert result.rotation_x == 0.0
    assert result.rotation_y == 0.0
    assert result.z == 0.0
    assert result.opacity == 1.0


def test_sample_empty_track_is_the_default_transform() -> None:
    assert sample(TransformTrack(tracks={}), 1.5) == Transform()


def test_samples_follows_the_frame_grid() -> None:
    track = _track()
    frames = samples(track, 2.0, fps=10)
    assert len(frames) == 20
    assert [frame for frame, _ in frames] == list(range(20))
    for frame, transform in frames:
        assert transform.x == pytest.approx(sample(track, frame / 10).x)
        assert transform.opacity == pytest.approx(sample(track, frame / 10).opacity)


def test_samples_zero_duration() -> None:
    assert samples(_track(), 0.0) == []


def test_samples_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="fps"):
        samples(_track(), 1.0, fps=0)
    with pytest.raises(ValueError, match="duration_s"):
        samples(_track(), -1.0)


def test_merge_endpoints() -> None:
    a = Transform(x=0.1, y=0.2, width=0.3, opacity=0.4, rotation=10.0, fit="contain")
    b = Transform(x=0.5, y=0.6, width=0.9, opacity=1.0, rotation=50.0, fit="cover")
    assert merge(a, b, 0.0) == a
    assert merge(a, b, 1.0) == b


def test_merge_midpoint_blends_every_numeric_field() -> None:
    a = Transform(
        x=0.1,
        y=0.2,
        anchor=(0.0, 1.0),
        width=0.2,
        height=0.4,
        scale=1.0,
        rotation=0.0,
        rotation_x=0.0,
        rotation_y=0.0,
        z=0.0,
        opacity=0.0,
    )
    b = Transform(
        x=0.5,
        y=0.6,
        anchor=(1.0, 0.0),
        width=0.6,
        height=0.8,
        scale=3.0,
        rotation=90.0,
        rotation_x=45.0,
        rotation_y=-45.0,
        z=100.0,
        opacity=1.0,
    )
    blended = merge(a, b, 0.5)
    assert (blended.x, blended.y, blended.scale) == pytest.approx((0.3, 0.4, 2.0))
    assert (blended.rotation, blended.rotation_x, blended.rotation_y) == pytest.approx((45.0, 22.5, -22.5))
    assert (blended.z, blended.opacity) == pytest.approx((50.0, 0.5))
    assert blended.anchor == pytest.approx((0.5, 0.5))
    assert blended.width == pytest.approx(0.4)
    assert blended.height == pytest.approx(0.6)


def test_merge_optional_sizes() -> None:
    blended = merge(Transform(width=None, height=0.4), Transform(width=0.8, height=None), 0.5)
    assert blended.width == pytest.approx(0.8)
    assert blended.height == pytest.approx(0.4)
    unset = merge(Transform(), Transform(), 0.5)
    assert unset.width is None
    assert unset.height is None


def test_merge_fit_snaps_to_the_nearest_side() -> None:
    a, b = Transform(fit="contain"), Transform(fit="cover")
    assert merge(a, b, 0.49).fit == "contain"
    assert merge(a, b, 0.5).fit == "cover"
    assert merge(a, b, 1.0).fit == "cover"


def test_merge_rejects_weight_outside_unit_interval() -> None:
    with pytest.raises(ValueError, match="weight"):
        merge(Transform(), Transform(), -0.1)
    with pytest.raises(ValueError, match="weight"):
        merge(Transform(), Transform(), 1.1)


def test_to_dict() -> None:
    track = from_keyframes({"x": [{"t": 1.0, "value": 2.0, "easing": "ease_in"}, {"t": 0.0, "value": 1.0}]})
    assert to_dict(track) == {
        "x": [
            {"t": 0.0, "value": 1.0, "easing": "linear"},
            {"t": 1.0, "value": 2.0, "easing": "ease_in"},
        ]
    }


def test_to_dict_round_trips_through_from_keyframes() -> None:
    track = _track()
    assert from_keyframes(to_dict(track)) == track
