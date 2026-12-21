"""Unit tests for the closed-form bouncing-body motion."""

from __future__ import annotations

import pytest

from vicp.core.physics3d import bounce_height


def test_free_fall_reaches_the_floor_at_the_impact_time() -> None:
    gravity = 9.8
    height, velocity = bounce_height(1.0, 0.0, gravity, 0.5, (2.0 / gravity) ** 0.5)
    assert height == pytest.approx(0.0, abs=1e-6)
    assert velocity < 0.0


def test_rebound_reaches_a_quarter_of_the_height() -> None:
    gravity = 10.0
    impact_s = (2.0 / gravity) ** 0.5  # fall from height 1
    rebound_speed = gravity * impact_s * 0.5  # half the impact speed
    apex = bounce_height(1.0, 0.0, gravity, 0.5, impact_s + rebound_speed / gravity)
    assert apex[0] == pytest.approx(0.25, abs=1e-6)  # energy loss: a quarter of the height
    assert apex[1] == pytest.approx(0.0, abs=1e-6)


def test_launched_from_the_floor() -> None:
    height, velocity = bounce_height(0.0, 3.0, 10.0, 0.5, 0.1)
    assert height == pytest.approx(0.25)
    assert velocity == pytest.approx(2.0)


def test_edge_cases() -> None:
    assert bounce_height(1.0, 2.0, 9.8, 0.5, -1.0) == (1.0, 2.0)  # before the start: initial state
    assert bounce_height(1.0, 2.0, 0.0, 0.5, 0.5) == (2.0, 2.0)  # no gravity: straight line
    assert bounce_height(0.0, 0.0, 9.8, 0.5, 5.0) == (0.0, 0.0)  # already at rest
    assert bounce_height(1.0, 0.0, 9.8, 0.0, 10.0) == (0.0, 0.0)  # no restitution: rests after impact


def test_long_horizon_settles_at_the_floor() -> None:
    height, velocity = bounce_height(2.0, 1.0, 9.8, 0.6, 100.0)
    assert height == 0.0 and velocity == 0.0
