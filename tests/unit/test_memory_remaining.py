"""Memory smoke tests for core modules no other ``test_memory*.py`` covers yet.

Same style as ``test_memory_parity.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

The suggested ``shot_list``, ``shot_validator``, ``transition_planner``,
``script_check``, ``profile_list``, ``media_profiles`` and ``loudness`` APIs are left
out because those modules are already covered by another ``test_memory*.py``. This
file covers ``env_keys`` (``parse_env``/``dump_env``), ``action_timeline``
(``validate`` + round-trip), ``artifacts`` (``validate``), ``composition_validator``
(``validate_composition``), ``playback`` (``ClipTransform``), ``silence_cutter``
(``cut_plan``), ``stock_sources`` (lookups) and ``precompose`` (``precompose_gate``).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_env_keys_parse_dump_does_not_grow_memory() -> None:
    from vicp.core.env_keys import dump_env, mask_value, parse_env, set_key, validate_required

    text = "A=1\n# comment line\nB='two'\nnot-an-assignment\n"
    env = parse_env(text)  # warm-up: string splitting and quoting paths
    assert env == {"A": "1", "B": "two"}
    assert dump_env(env) == "A=1\nB=two\n"

    tracemalloc.start()
    for _ in range(2000):
        parsed = parse_env(text)
        assert parsed["B"] == "two"
        assert set_key(parsed, "C", "3")["C"] == "3"
        assert "A=1" in dump_env(parsed)
        assert validate_required(parsed, ["A", "Z"]) == ["Z"]
        assert mask_value("supersecretvalue") == "supe********alue"
    _, peak = tracemalloc.get_traced_memory()
    del parsed
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_action_timeline_validate_does_not_grow_memory() -> None:
    from vicp.core.action_timeline import Action, ActionTimeline, from_dict, to_dict, validate

    timeline = ActionTimeline("hero", [Action("idle", 0, 30), Action("wave", 30, 60)], 30)
    assert validate(timeline) == []  # warm-up: easing table lookup
    assert validate(ActionTimeline("hero", [Action("idle", 10, 10, "nope")])) != []

    # Nothing at module level may keep a timeline alive once the caller drops it.
    probe = ActionTimeline("probe", [Action("idle", 0, 10)])
    timeline_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        assert validate(timeline) == []
        round_trip = from_dict(to_dict(timeline))
        assert round_trip.character_id == "hero" and len(round_trip.actions) == 2
    _, peak = tracemalloc.get_traced_memory()
    del round_trip
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert timeline_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_artifacts_validate_does_not_grow_memory() -> None:
    from vicp.core.artifacts import list_types, validate

    assert validate("brief", {"title": "Launch"}).valid  # warm-up: required-key table
    assert list_types()

    # Nothing at module level may keep a validated artifact alive.
    probe = validate("render_report", {"output": "out.mp4"})
    artifact_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        artifact = validate("scene_plan", {"scenes": []})
        assert artifact.valid and not artifact.errors
        assert not validate("unknown_type", {}).valid
    _, peak = tracemalloc.get_traced_memory()
    del artifact
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert artifact_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_composition_validate_does_not_grow_memory() -> None:
    from vicp.core.composition_validator import validate_composition

    comp = {
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "layers": [{"start": 0, "end": 30}, {"start": 30, "end": 60}],
        "audio": [{"gain_db": 3}],
    }
    assert validate_composition(comp).ok  # warm-up: issue dataclasses
    assert not validate_composition({"layers": []}).ok

    # Nothing at module level may keep a validation result alive.
    probe = validate_composition(comp)
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        result = validate_composition(comp)
        assert result.ok and not result.issues
        bad = validate_composition({"width": 1, "height": 1, "layers": [{"start": 5, "end": 5}]})
        assert not bad.ok and bad.issues
    _, peak = tracemalloc.get_traced_memory()
    del result, bad
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_playback_clip_transform_does_not_grow_memory() -> None:
    from vicp.core.playback import ClipTransform, VolumePoint

    transform = ClipTransform(speed=8.0, reverse=True, volume_points=[VolumePoint(0.0, -6.0)])
    assert transform.ffmpeg_atempo().startswith("areverse,")  # warm-up: atempo chaining
    assert transform.to_dict()["volume_points"] == [{"t": 0.0, "gain_db": -6.0}]

    # Nothing at module level may keep a transform alive once the caller drops it.
    probe = ClipTransform(speed=2.0)
    transform_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        built = ClipTransform(
            speed=0.5 + index % 10,
            reverse=index % 2 == 0,
            volume_points=[VolumePoint(float(index % 10), -3.0)],
        )
        assert "atempo=" in built.ffmpeg_atempo()
        assert built.to_dict()["speed"] == 0.5 + index % 10
    _, peak = tracemalloc.get_traced_memory()
    del built
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert transform_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_silence_cut_plan_does_not_grow_memory() -> None:
    from vicp.core.silence_cutter import cut_plan

    intervals = [{"start": 1.0, "end": 2.0}, {"start": 5.0, "end": 6.0}]
    assert cut_plan(intervals, 10.0) == [(0.0, 1.0), (2.0, 5.0), (6.0, 10.0)]  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        kept = cut_plan(intervals, 10.0)
        assert len(kept) == 3
        assert cut_plan([], 10.0) == [(0.0, 10.0)]
    _, peak = tracemalloc.get_traced_memory()
    del kept
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_stock_sources_lookup_does_not_grow_memory() -> None:
    from vicp.core.stock_sources import StockSource, free_sources, list_sources, sources_for

    assert list_sources() and sources_for("audio")  # warm-up: module-level table
    assert all(not source.requires_key for source in free_sources())

    # Nothing at module level may keep a source alive once the caller drops it.
    probe = StockSource("probe", "https://example.com", "CC0")
    source_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        media_type = ("video", "image", "audio")[index % 3]
        found = sources_for(media_type)
        assert found and all(media_type in source.media_types for source in found)
        assert len(free_sources()) <= len(list_sources())
    _, peak = tracemalloc.get_traced_memory()
    del found
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert source_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_precompose_gate_does_not_grow_memory() -> None:
    from vicp.core.delivery_promise import DeliveryPromise, PromiseType
    from vicp.core.precompose import precompose_gate

    promise = DeliveryPromise(PromiseType.MOTION_LED, min_motion_ratio=0.7)
    assert precompose_gate(promise=promise, motion_ratio=0.8).ok  # warm-up
    assert not precompose_gate(promise=promise, motion_ratio=0.1).ok

    # Nothing at module level may keep a gate result alive.
    probe = precompose_gate(promise=promise, motion_ratio=0.8)
    gate_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        gate = precompose_gate(
            promise=promise,
            motion_ratio=0.8,
            renderer_available=index % 2 == 0,
            slideshow_risk={"repetition": (index % 10) / 20.0},
        )
        assert gate.ok or gate.blockers
    _, peak = tracemalloc.get_traced_memory()
    del gate
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert gate_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
