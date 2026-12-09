"""Memory/leak tests for modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest2.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

The suggested ``atlas_gateway``, ``provider_contracts``, ``interchange``,
``scene_graph``, ``timeline_waveform`` and ``plugin_runtime`` APIs are left out
because those modules are already covered by another ``test_memory*.py``. This
file covers ``lipsync_render`` (mouth states from the audio envelope),
``local_video_gen`` (generation plans), ``chroma_key``, ``face_enhance`` and
``beauty`` (plan / validate / ffmpeg filter), ``editor_state`` (transport,
selection, undo/redo and serialisation), ``character_design`` and
``character_qa`` (validation and serialise/deserialise round trips).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

import numpy as np

MIB = 1024 * 1024


def test_lipsync_mouth_states_do_not_grow_memory() -> None:
    from vicp.core.lipsync_render import mouth_states

    samples = (np.sin(np.arange(16000) / 8.0) * 8000).astype(np.int16)
    assert len(mouth_states(samples, 16000, fps=30)) == 30  # warm-up
    assert mouth_states(samples[:0], 16000, fps=30) == []

    # Nothing at module level may keep a derived pose alive once the caller drops it.
    probe = mouth_states(samples, 16000, fps=30)
    state_ref = weakref.ref(probe[0])
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(500):
        states = mouth_states(samples, 16000, fps=15 + index % 16, smoothing=(index % 10) / 10)
        assert states and states[0].at_s == 0.0
        assert all(0.0 <= state.openness <= 1.0 and 0.6 <= state.width_scale <= 1.4 for state in states)
        assert states == sorted(states, key=lambda state: state.at_s)
    _, peak = tracemalloc.get_traced_memory()
    del states
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert state_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_local_video_gen_plan_does_not_grow_memory() -> None:
    from vicp.core.local_video_gen import plan

    assert plan("a cat").frames == 49  # warm-up

    # Nothing at module level may keep a plan alive once the caller drops it.
    probe = plan("probe", seed=1)
    plan_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        generation = plan(
            f"a cat number {index}",
            negative="blurry" if index % 2 else "",
            width=320 + 2 * (index % 50),
            height=240 + 2 * (index % 40),
            frames=8 + index % 24,
            fps=1 + index % 60,
            seed=index,
        )
        assert generation.width % 2 == 0 and generation.height % 2 == 0
        assert 1 <= generation.fps <= 60
        assert generation.prompt == f"a cat number {index}"
    _, peak = tracemalloc.get_traced_memory()
    del generation
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert plan_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_chroma_key_plan_does_not_grow_memory() -> None:
    from vicp.core.chroma_key import ffmpeg_filter, plan, to_dict, validate

    key = plan()
    assert validate(key) == []  # warm-up
    assert "chromakey" in ffmpeg_filter(key)

    # Nothing at module level may keep a plan alive once the caller drops it.
    probe = plan((0, 0, 255), 0.2, 0.1, 0.4)
    key_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        key = plan(
            (index % 256, (index * 3) % 256, (index * 7) % 256),
            similarity=(index % 10) / 10,
            blend=(index % 5) / 5,
            despill=(index % 11) / 10,
        )
        assert validate(key) == []
        chain = ffmpeg_filter(key)
        assert chain.startswith("chromakey=0x") and "despill=type=" in chain
        payload = to_dict(key)
        assert payload["color"] == list(key.color)
    _, peak = tracemalloc.get_traced_memory()
    del key, chain, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert key_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_face_enhance_plan_does_not_grow_memory() -> None:
    from vicp.core.face_enhance import ffmpeg_filter, plan, to_dict, validate

    assert validate(plan()) == []  # warm-up
    assert "unsharp" in ffmpeg_filter(plan())

    tracemalloc.start()
    for index in range(2000):
        enhance = plan(
            model="gfpgan" if index % 2 else "codeformer",
            strength=(index % 11) / 10,
            sharpen=(index % 6) / 5,
            denoise=(index % 3) / 2,
        )
        assert validate(enhance) == []
        assert "hqdn3d" in ffmpeg_filter(enhance)
        payload = to_dict(enhance)
        assert payload["model"] == enhance.model
    _, peak = tracemalloc.get_traced_memory()
    del enhance, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_beauty_plan_does_not_grow_memory() -> None:
    from vicp.core.beauty import ffmpeg_filter, plan, to_dict, validate

    assert validate(plan()) == []  # warm-up
    assert "smartblur" in ffmpeg_filter(plan())

    tracemalloc.start()
    for index in range(2000):
        beauty = plan(
            smoothing=(index % 11) / 10,
            sharpen=(index % 6) / 5,
            brightness=((index % 21) - 10) / 10,
            warmth=((index % 11) - 5) / 5,
        )
        assert validate(beauty) == []
        chain = ffmpeg_filter(beauty)
        assert chain and (("smartblur" in chain) == (beauty.smoothing > 0.0))
        payload = to_dict(beauty)
        assert payload["smoothing"] == beauty.smoothing
    _, peak = tracemalloc.get_traced_memory()
    del beauty, chain, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_editor_state_round_trip_does_not_grow_memory() -> None:
    from vicp.core.editor_state import (
        from_dict,
        new_state,
        pause,
        play,
        push_undo,
        redo,
        seek,
        select,
        set_rate,
        to_dict,
        undo,
    )

    start = new_state(120)
    assert seek(play(start), 500).transport.position_f == 120  # warm-up: clamped

    # Nothing at module level may keep a state alive once the caller drops it.
    probe = select(start, layer_ids=["probe"], scene_id="s1")
    state_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        state = new_state(60 + index % 30)
        state = set_rate(play(state), 0.5 + (index % 10) / 2)
        state = seek(state, index % 200)
        state = select(state, layer_ids=[f"layer-{index % 4}"], clip_ids=[], scene_id=f"scene-{index % 3}")
        state = push_undo(state, "cut")
        state, undone = undo(state)
        assert undone == "cut"
        state, redone = redo(state)
        assert redone == "cut"
        state = pause(state)
        assert not state.transport.playing
        assert 0 <= state.transport.position_f <= state.transport.duration_f
        payload = to_dict(state)
        restored = from_dict(payload)
        assert restored == state
    _, peak = tracemalloc.get_traced_memory()
    del state, payload, restored
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert state_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_character_design_round_trip_does_not_grow_memory() -> None:
    from vicp.core.character_design import from_dict, to_dict, validate

    raw = {"id": "c1", "name": "Nova", "palette": ["#fff"], "proportions": {"head": 1.0}}
    design = from_dict(raw)
    assert validate(design) == []  # warm-up

    # Nothing at module level may keep a design alive once the caller drops it.
    probe = from_dict({"id": "probe", "name": "Probe"})
    design_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(1000):
        design = from_dict(
            {
                "id": f"c{index}",
                "name": "Nova",
                "palette": [f"#{index % 256:02x}0000", "#00ff00"],
                "proportions": {"head": 1.0 + index % 3, "body": 0.5},
                "notes": "n" * 40,
            }
        )
        assert validate(design) == []
        payload = to_dict(design)
        assert payload["id"] == f"c{index}"
        assert from_dict(payload) == design
        payload["palette"].append("#000000")  # serialised collections are copies
        assert len(design.palette) == 2
    _, peak = tracemalloc.get_traced_memory()
    del design, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert design_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_character_qa_round_trip_does_not_grow_memory() -> None:
    from vicp.core.character_qa import build_qa, from_dict, to_dict

    assert build_qa("c1", True, True, True).verdict == "pass"  # warm-up
    assert build_qa("c1", True, False, True).verdict == "fail"

    tracemalloc.start()
    for index in range(2000):
        qa = build_qa(
            f"c{index}",
            index % 2 == 0,
            index % 3 != 0,
            index % 5 != 0,
            issues=[f"issue-{index % 4}"] if index % 7 == 0 else None,
        )
        expected = "pass" if (index % 2 == 0 and index % 3 != 0 and index % 5 != 0) else "fail"
        assert qa.verdict == expected
        payload = to_dict(qa)
        assert payload["character_id"] == f"c{index}"
        assert from_dict(payload) == qa
    _, peak = tracemalloc.get_traced_memory()
    del qa, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB
