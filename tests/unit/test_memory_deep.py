"""Deep memory/leak tests for pure core modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_remaining.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated loop,
plus a weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

The suggested ``transition_lib``, ``layouts``, ``typography``, ``palettes``,
``text_layout``, ``sound_design`` and film-parser APIs are left out because those
modules are already covered by another ``test_memory*.py``. ``subtitle_burn`` is
left out too: its only API shells out to ffmpeg, there is no pure filter builder to
loop over. This file covers ``audio_mixer`` (``atempo_chain``), ``frame_sampler``
(``plan_samples``/``clamp_positions``/``contact_sheet_grid``), ``provider_contracts``
(lookups + ``to_dict``), ``rig_plan`` (validate + round-trip), ``transcript_edit``
(``words_from_cues``/``delete_words``/``keep_ranges``/``ffmpeg_trim_filter``),
``eval_harness`` (``compare``/``run_case``/``summarize``), ``compatible_playbooks``
(lookups + ``validate_playbook``) and ``screen_capture`` (``select_method``).
"""

from __future__ import annotations

import gc
import math
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_audio_mixer_atempo_chain_does_not_grow_memory() -> None:
    from vicp.core.audio_mixer import Track, atempo_chain

    assert atempo_chain(4.0) == [2.0, 2.0]  # warm-up: factor splitting
    assert atempo_chain(0.25) == [0.5, 0.5]

    # Nothing at module level may keep a track alive once the caller drops it.
    probe = Track("probe.wav")
    track_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        speed = 0.1 + (index % 1000) / 10.0
        factors = atempo_chain(speed)
        assert all(0.5 <= factor <= 2.0 for factor in factors)
        assert math.isclose(math.prod(factors), speed)
        track = Track("mix.wav", gain_db=(index % 13) - 6.0, pan=((index % 5) - 2) / 2.0)
        assert track.rate == 1.0 and track.duck_under is None
    _, peak = tracemalloc.get_traced_memory()
    del factors, track
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert track_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_frame_sampler_plans_do_not_grow_memory() -> None:
    from vicp.core.frame_sampler import clamp_positions, contact_sheet_grid, plan_samples

    assert plan_samples(10.0, 5, "keyframes").positions == [0.0, 2.5, 5.0, 7.5, 10.0]  # warm-up
    assert clamp_positions([-1.0, 5.0, 99.0], 10.0) == [0.0, 5.0, 10.0]
    assert contact_sheet_grid(7) == (3, 3)

    # Nothing at module level may keep a plan alive once the caller drops it.
    probe = plan_samples(10.0, 4)
    plan_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        strategy = ("uniform", "keyframes", "scene_midpoints", "bogus")[index % 4]
        plan = plan_samples(float(index % 90), index % 12, strategy)
        assert plan.count == len(plan.positions)
        assert plan.positions == sorted(plan.positions)
        cols, rows = contact_sheet_grid(plan.count)
        if plan.count == 0:
            assert (cols, rows) == (0, 0)
        else:
            assert cols * rows >= plan.count
    _, peak = tracemalloc.get_traced_memory()
    del plan
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert plan_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_provider_contracts_lookup_does_not_grow_memory() -> None:
    from vicp.core.provider_contracts import (
        ModelContract,
        ProviderContract,
        cheapest,
        contracts_for,
        get_contract,
        list_contracts,
        to_dict,
    )

    names = list_contracts()
    assert "fal" in names  # warm-up: module-level table
    assert get_contract("fal") is not None and get_contract("nope") is None
    assert cheapest("tts") is not None

    # Nothing at module level may keep a freshly built contract alive.
    probe = ProviderContract("probe", "Probe", False, ("tts",), (ModelContract("probe-tts", "tts", 0.0),))
    contract_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        capability = ("video_gen", "image_gen", "tts", "stock", "nope")[index % 5]
        found = contracts_for(capability)
        assert all(capability in contract.capabilities for contract in found)
        best = cheapest(capability)
        assert (best is None) == (not found)
        contract = get_contract(names[index % len(names)])
        assert contract is not None
        payload = to_dict(contract)
        assert payload["provider"] == contract.provider and len(payload["models"]) == len(contract.models)
    _, peak = tracemalloc.get_traced_memory()
    del found, best, contract, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert contract_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_rig_plan_round_trip_does_not_grow_memory() -> None:
    from vicp.core.rig_plan import RigPart, RigPlan, from_dict, to_dict, validate

    rig = RigPlan("hero", [RigPart("torso", (0.5, 0.2)), RigPart("arm", (0.5, 0.5), "torso")], ["front"])
    assert validate(rig) == []  # warm-up
    assert validate(RigPlan("", [], []))

    # Nothing at module level may keep a plan alive once the caller drops it.
    probe = RigPlan("probe", [RigPart("root", (0.0, 0.0))], ["front"])
    rig_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        round_trip = from_dict(to_dict(rig))
        assert round_trip.character_id == "hero"
        assert [part.name for part in round_trip.parts] == ["torso", "arm"]
        assert validate(round_trip) == []
        broken = RigPlan("hero", [RigPart("a", (0.0, 0.0), "missing"), RigPart("a", (1.0, 1.0))], [])
        assert len(validate(broken)) == 3
    _, peak = tracemalloc.get_traced_memory()
    del round_trip, broken
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert rig_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_transcript_edit_delete_words_does_not_grow_memory() -> None:
    from vicp.core.transcript_edit import (
        delete_words,
        ffmpeg_trim_filter,
        keep_ranges,
        total_kept_s,
        words_from_cues,
    )

    cues = [(0.0, 4.0, "one two three four"), (4.0, 6.0, "five six")]
    words = words_from_cues(cues)  # warm-up: cue splitting
    assert len(words) == 6
    decisions = delete_words(words, {1, 2})
    assert keep_ranges(decisions) and total_kept_s(decisions) > 0.0
    assert "concat=n=2" in ffmpeg_trim_filter(keep_ranges(decisions))

    # Nothing at module level may keep a decision alive once the caller drops it.
    probe = delete_words(words, {3})
    decision_ref = weakref.ref(probe[0])
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        spans = words_from_cues(cues)
        cut = delete_words(spans, {index % len(spans)})
        kept = keep_ranges(cut)
        assert total_kept_s(cut) <= max(span.end_s for span in spans)
        flt = ffmpeg_trim_filter(kept)
        assert flt == "" or flt.endswith("[vout][aout]")
    _, peak = tracemalloc.get_traced_memory()
    del spans, cut, kept, flt
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert decision_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_eval_harness_compare_does_not_grow_memory() -> None:
    from vicp.core.eval_harness import EvalCase, compare, run_case, run_suite, summarize

    def replay(_data: dict[str, int]) -> dict[str, object]:
        return {"score": 10.0, "label": "ok"}

    passing = EvalCase("pass", {"x": 1}, {"score": 10.0, "label": "ok"}, tolerance=0.5)
    failing = EvalCase("fail", {"x": 1}, {"score": 11.0, "label": "ok"})
    assert compare({"score": 10.2, "label": "ok"}, {"score": 10.0, "label": "ok"}, 0.5) == (True, [])  # warm-up
    assert run_case(passing, replay).passed and not run_case(failing, replay).passed
    assert summarize([])["pass_rate"] == 0.0

    # Nothing at module level may keep a result alive once the caller drops it.
    probe = run_case(passing, replay)
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        case = (passing, failing)[index % 2]
        result = run_case(case, replay)
        assert result.passed == (index % 2 == 0)
        ok, diff = compare(result.actual, case.expected, case.tolerance)
        assert ok == result.passed and bool(diff) == (not result.passed)
        summary = summarize(run_suite([passing, failing], replay))
        assert summary["total"] == 2 and summary["failed"] == 1
    _, peak = tracemalloc.get_traced_memory()
    del case, result, ok, diff, summary
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_compatible_playbooks_validate_does_not_grow_memory() -> None:
    from vicp.core.compatible_playbooks import Playbook, compatible, get_playbook, to_dict, validate_playbook

    playbook = get_playbook("clean-professional")
    assert playbook is not None  # warm-up: module-level table
    assert validate_playbook(playbook) == []
    assert compatible("talking_head") == ["clean-professional"]

    # Nothing at module level may keep a freshly built playbook alive.
    probe = Playbook("probe", "pipeline", {"a": 1}, {"b": 2}, {"c": 3}, {"d": 4}, {"e": 5})
    playbook_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        name = ("clean-professional", "flat-motion-graphics", "minimalist-diagram")[index % 3]
        found = get_playbook(name)
        assert found is not None and validate_playbook(found) == []
        data = to_dict(found)
        assert data["name"] == name
        assert compatible(str(data["pipeline"]))
        empty = Playbook("", "", {}, {}, {}, {}, {})
        assert len(validate_playbook(empty)) == 7
    _, peak = tracemalloc.get_traced_memory()
    del found, data, empty
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert playbook_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_screen_capture_select_method_does_not_grow_memory() -> None:
    from vicp.core.screen_capture import CaptureMethod, list_methods, select_method, validate_method

    assert select_method("linux") is not None  # warm-up
    assert select_method("linux", available=["playwright"]).name == "playwright"
    assert select_method("linux", available=["nope"]) is None

    # Nothing at module level may keep a freshly built method alive.
    probe = CaptureMethod("probe", "all", True, 1)
    method_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        platform = ("linux", "macos", "windows", "all", "solaris")[index % 5]
        methods = list_methods(platform)
        chosen = select_method(platform, available=["playwright"] if index % 2 else None)
        assert chosen is None or chosen in methods
        assert validate_method("playwright") and not validate_method("nope")
    _, peak = tracemalloc.get_traced_memory()
    del methods, chosen
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert method_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
