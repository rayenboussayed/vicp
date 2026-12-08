"""Hold stage of the ducking envelope (fframes audit #30)."""

from __future__ import annotations

import math

import pytest

from vicp.core.ducking import DuckConfig, duck_envelope, ffmpeg_sidechain_filter, plan_ducking


def test_hold_defaults_to_zero_and_keeps_the_existing_envelope() -> None:
    config = DuckConfig()
    assert config.hold_s == 0.0
    assert duck_envelope([(1.0, 2.0)], config, 3.0) == [
        (0.0, 0.0),
        (0.95, 0.0),
        (1.0, -12.0),
        (2.0, -12.0),
        (2.35, 0.0),
        (3.0, 0.0),
    ]
    # empty and inverted segments are dropped before the hold stage
    assert duck_envelope([(1.0, 1.0), (2.0, 1.5)], config, 3.0) == [(0.0, 0.0), (3.0, 0.0)]


def test_hold_extends_the_duck_window_before_release() -> None:
    config = DuckConfig(hold_s=0.5)
    assert duck_envelope([(1.0, 2.0)], config, 4.0) == [
        (0.0, 0.0),
        (0.95, 0.0),
        (1.0, -12.0),
        (2.5, -12.0),
        (2.85, 0.0),
        (4.0, 0.0),
    ]
    assert plan_ducking([(1.0, 2.0)], -18.0, config, 4.0) == [
        {"t": 0.0, "gain_db": -18.0},
        {"t": 0.95, "gain_db": -18.0},
        {"t": 1.0, "gain_db": -30.0},
        {"t": 2.5, "gain_db": -30.0},
        {"t": 2.85, "gain_db": -18.0},
        {"t": 4.0, "gain_db": -18.0},
    ]


def test_hold_merges_close_segments() -> None:
    # 0.45 s apart: too far for the plain attack+release merge (0.4 s), inside the 0.5 s hold.
    config = DuckConfig(hold_s=0.5)
    assert duck_envelope([(1.0, 2.0), (2.45, 3.0)], config, 4.0) == [
        (0.0, 0.0),
        (0.95, 0.0),
        (1.0, -12.0),
        (3.5, -12.0),
        (3.85, 0.0),
        (4.0, 0.0),
    ]


def test_hold_keeps_far_segments_separate() -> None:
    config = DuckConfig(hold_s=0.5)
    assert duck_envelope([(1.0, 2.0), (3.0, 4.0)], config, 5.0) == [
        (0.0, 0.0),
        (0.95, 0.0),
        (1.0, -12.0),
        (2.5, -12.0),
        (2.85, 0.0),
        (2.95, 0.0),
        (3.0, -12.0),
        (4.5, -12.0),
        (4.85, 0.0),
        (5.0, 0.0),
    ]


def test_hold_is_clipped_to_the_timeline() -> None:
    config = DuckConfig(hold_s=0.5)
    assert duck_envelope([(2.0, 3.0)], config, 3.0) == [
        (0.0, 0.0),
        (1.95, 0.0),
        (2.0, -12.0),
        (3.0, -12.0),
    ]


def test_ffmpeg_filter_has_no_hold_control() -> None:
    # sidechaincompress cannot express a hold; it is planned into the envelope points instead.
    assert ffmpeg_sidechain_filter(DuckConfig(hold_s=2.0)) == ffmpeg_sidechain_filter(DuckConfig())


@pytest.mark.parametrize("hold_s", [-0.1, -1e-9, math.nan, math.inf, -math.inf])
def test_hold_validation_rejects_negative_or_non_finite(hold_s: float) -> None:
    with pytest.raises(ValueError):
        DuckConfig(hold_s=hold_s)


def test_hold_accepts_zero_and_positive() -> None:
    assert DuckConfig(hold_s=0.0).hold_s == 0.0
    assert DuckConfig(hold_s=1.25).hold_s == 1.25
