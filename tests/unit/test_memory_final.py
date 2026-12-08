"""Memory smoke tests for the remaining modules: bounded state, no retained payloads.

Same style as ``test_memory_batch.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

Candidates verified with grep and dropped because they are already covered:
``previewer`` (the bounded LRU cache, in ``test_memory_newest.py``),
``editor_commands`` and ``proxy_media`` (``test_memory_modules.py``),
``plugin_runtime`` (``test_memory_batch.py``) and ``artifact_schema``
(``validate_named``, ``test_memory_modules.py``). ``audio_dsp`` has memory
coverage only for ``shelf_eq``, so ``limiter`` and ``resample_sinc`` join here;
``checkpoint`` is covered through ``CheckpointStore`` but not ``stage_policy``.
``stage_skills``, ``backlot_board``, ``backlot_sim`` and ``creative_gates`` had
no memory coverage at all.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

import numpy as np

MIB = 1024 * 1024

SKILL_TEXT = """\
# Research

## Instructions
Gather sources and read them before writing a word.

## Tools
- web_search
- browser

## Success Criteria
- Three sources cited.
"""


def test_audio_limiter_does_not_grow_memory() -> None:
    from vicp.core.audio_dsp import limiter

    rate = 8000
    t = np.arange(4000, dtype=np.float64) / rate
    loud = (0.9 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    quiet = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    limited = limiter(loud, rate)  # warm-up: oversampling and true-peak detector
    assert limited.shape == loud.shape
    assert float(np.max(np.abs(limited))) <= 1.0

    tracemalloc.start()
    for i in range(200):
        out = limiter(
            loud if i % 2 else quiet,
            rate,
            ceiling_db=-1.0 - i % 3,
            lookahead_ms=2.0 + i % 5,
            release_ms=20.0 + i % 30,
        )
        assert out.shape == loud.shape
    _, peak = tracemalloc.get_traced_memory()
    del out
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 5 * MIB


def test_audio_resample_sinc_does_not_grow_memory() -> None:
    from vicp.core.audio_dsp import resample_sinc

    tone = (0.5 * np.sin(2 * np.pi * 300 * np.arange(2000) / 8000)).astype(np.float32)
    upsampled = resample_sinc(tone, 8000, 12000)  # warm-up: kernel table and polyphase loop
    assert upsampled.shape[0] == 3000

    tracemalloc.start()
    for i in range(300):
        out = resample_sinc(tone, 8000, 12000 + (i % 4) * 1000, taps=8 + i % 9)
        assert out.shape[0] >= 2000
    _, peak = tracemalloc.get_traced_memory()
    del out
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 5 * MIB


def test_stage_skills_parse_and_render_do_not_grow_memory() -> None:
    from vicp.core.stage_skills import parse_skill, render_skill, validate_skill

    skill = parse_skill(SKILL_TEXT)  # warm-up: section parsing and slugify
    assert skill.stage == "research"
    assert validate_skill(skill) == []

    probe = parse_skill(SKILL_TEXT)
    skill_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        parsed = parse_skill(SKILL_TEXT.replace("Research", f"Research {i}"))
        assert parsed.stage == f"research_{i}"
        assert len(parsed.tools) == 2
        rendered = render_skill(parsed)
        assert rendered.startswith(f"# Research {i}")
        assert validate_skill(parsed) == []
    _, peak = tracemalloc.get_traced_memory()
    del parsed, rendered
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert skill_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_backlot_board_state_updates_do_not_grow_memory() -> None:
    from vicp.core.backlot_board import derive_state, from_dict, to_dict, update_stage

    stages = [
        {"name": "script", "status": "completed", "cost_usd": 0.5, "duration_s": 12.0},
        {"name": "voice", "status": "running", "cost_usd": 1.0, "duration_s": 30.0},
        {"name": "edit", "status": "pending", "cost_usd": 0.0, "duration_s": 0.0},
    ]
    state = derive_state("demo", stages)  # warm-up: stage coercion and totals
    assert len(state.stages) == 3
    assert state.total_cost_usd == 1.5
    assert from_dict(to_dict(state)).project == "demo"

    probe = derive_state("demo", stages)
    state_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    board = derive_state("demo", stages)
    for i in range(2000):
        update_stage(
            board,
            "script",
            "completed" if i % 2 else "running",
            cost_usd=0.1 * (i % 5),
            duration_s=float(i % 7),
        )
        snapshot = to_dict(board)
        restored = from_dict(snapshot)
        assert restored.project == "demo"
    _, peak = tracemalloc.get_traced_memory()
    del snapshot, restored
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert state_ref() is None
    # 2000 updates of an existing stage never append a duplicate.
    assert len(board.stages) == 3
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_checkpoint_stage_policy_does_not_grow_memory() -> None:
    from vicp.core.checkpoint import CheckpointPolicy, stage_policy

    assert stage_policy("script", CheckpointPolicy.MANUAL_ALL, creative=False) == "awaiting_human"  # warm-up

    tracemalloc.start()
    for i in range(2000):
        policy = (
            CheckpointPolicy.GUIDED,
            CheckpointPolicy.AUTO_NONCREATIVE,
            CheckpointPolicy.MANUAL_ALL,
        )[i % 3]
        status = stage_policy(f"stage-{i}", policy, creative=bool(i % 2))
        assert status in {"awaiting_human", "in_progress"}
    _, peak = tracemalloc.get_traced_memory()
    del status
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_backlot_sim_run_does_not_grow_memory() -> None:
    from vicp.core.backlot_sim import simulate_run

    names = ["research", "script", "voice", "edit"]
    run = simulate_run("demo", names)  # warm-up
    assert len(run.stages) == 4
    assert run.total_cost_usd > 0.0

    probe = simulate_run("demo", names)
    run_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        simulated = simulate_run("demo", names)
        assert len(simulated.stages) == 4
        assert simulated.total_duration_s > 0.0
    _, peak = tracemalloc.get_traced_memory()
    del simulated
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert run_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_creative_gate_hold_and_answer_do_not_grow_memory() -> None:
    from vicp.core.creative_gates import CreativeGate, answer, hold, is_waiting, pending_gates, to_dict

    probe = CreativeGate(name="probe", waiting=False, reason="", answer=None)
    assert is_waiting(hold(probe, "pick a look"))  # warm-up: hold sets waiting
    assert not is_waiting(answer(probe, "warm"))

    fresh_probe = CreativeGate(name="probe", waiting=False, reason="", answer=None)
    gate_ref = weakref.ref(fresh_probe)
    del fresh_probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        fresh = [CreativeGate(name=f"gate-{k}", waiting=False, reason="", answer=None) for k in range(3)]
        held = [hold(gate, f"reason-{i}") for gate in fresh]
        assert len(pending_gates(held)) == 3
        resolved = answer(held[0], f"choice-{i}")
        assert not is_waiting(resolved)
        snapshot = to_dict(resolved)
        assert snapshot["answer"] == f"choice-{i}"
    _, peak = tracemalloc.get_traced_memory()
    del held, resolved, snapshot
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert gate_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
