"""Tests for multicam angle alignment, switch planning, validation and export."""

from __future__ import annotations

import pytest

from vicp.core.multicam import Angle, MulticamPlan, Switch, align, plan_switches, to_dict, validate


def test_align_earliest_starts_at_zero() -> None:
    angles = [Angle("b", 2.5, 30.0), Angle("a", 0.5, 30.0)]
    aligned = align(angles)
    assert [a.offset_s for a in aligned] == [2.0, 0.0]
    assert [a.name for a in aligned] == ["b", "a"]


def test_align_reference_offset_subtracted() -> None:
    angles = [Angle("a", 0.5, 30.0), Angle("b", 2.5, 30.0)]
    aligned = align(angles, reference="b")
    assert [a.offset_s for a in aligned] == [-2.0, 0.0]


def test_align_unknown_reference_falls_back_to_earliest() -> None:
    angles = [Angle("a", 1.0, 30.0), Angle("b", 3.0, 30.0)]
    assert [a.offset_s for a in align(angles, reference="nope")] == [0.0, 2.0]


def test_align_empty() -> None:
    assert align([]) == []


def test_plan_switches_round_robin() -> None:
    angles = [Angle("wide", 0.0, 60.0), Angle("close", 0.0, 60.0)]
    plan = plan_switches(angles, duration_s=20.0, switch_every_s=8.0)
    assert plan.duration_s == 20.0
    assert [(s.at_s, s.angle) for s in plan.switches] == [(0.0, "wide"), (8.0, "close"), (16.0, "wide")]
    assert [s.reason for s in plan.switches] == ["start", "cadence", "end"]


def test_plan_switches_single_shot_is_end() -> None:
    plan = plan_switches([Angle("a", 0.0, 5.0)], duration_s=5.0, switch_every_s=8.0)
    assert len(plan.switches) == 1
    assert plan.switches[0].reason == "end"


def test_plan_switches_empty_angles_or_zero_duration() -> None:
    assert plan_switches([], duration_s=10.0).switches == []
    assert plan_switches([Angle("a", 0.0, 5.0)], duration_s=0.0).switches == []


def test_plan_switches_rejects_non_positive_cadence() -> None:
    with pytest.raises(ValueError):
        plan_switches([Angle("a", 0.0, 5.0)], duration_s=5.0, switch_every_s=0.0)


def test_validate_valid_plan() -> None:
    plan = plan_switches([Angle("a", 0.0, 10.0), Angle("b", 0.0, 10.0)], duration_s=10.0)
    assert validate(plan) == []


def test_validate_reports_every_problem() -> None:
    plan = MulticamPlan(
        angles=[Angle("a", 0.0, -1.0), Angle("a", 0.0, 5.0)],
        switches=[Switch(-1.0, "ghost", "cadence"), Switch(11.0, "a", "end")],
        duration_s=10.0,
    )
    errors = validate(plan)
    assert any("duplicate" in e for e in errors)
    assert any("negative duration" in e for e in errors)
    assert any("outside" in e for e in errors)
    assert any("unknown angle" in e for e in errors)


def test_validate_negative_plan_duration() -> None:
    assert any("negative" in e for e in validate(MulticamPlan([], [], -1.0)))


def test_to_dict() -> None:
    plan = MulticamPlan([Angle("a", 0.0, 10.0)], [Switch(0.0, "a", "end")], 10.0)
    assert to_dict(plan) == {
        "angles": [{"name": "a", "offset_s": 0.0, "duration_s": 10.0}],
        "switches": [{"at_s": 0.0, "angle": "a", "reason": "end"}],
        "duration_s": 10.0,
    }
