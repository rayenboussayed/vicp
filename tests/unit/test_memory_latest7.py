"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest6.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Of the suggested
APIs, ``color_scopes.apply_wheels`` (``test_memory_last.py`` covers
``curve_lut``), ``agent_skills.resolve_requirements`` (``test_memory_latest6.py``),
``playback.ClipTransform`` (``test_memory_remaining.py``),
``backlot replay frames_at`` (``test_memory_recent.py``) and
``editor_state.to_dict`` (``test_phase3_memory.py``) belong to modules another
memory test already covers, so they are left out. There is no "actions
registry" module: the only ``Action`` classes live in ``action_timeline``
(covered by ``test_memory_remaining.py``), ``character`` and ``db``.
What remains here is uncovered: ``job_events``, the canvas board →
timeline conversion, the provider selector, ``media.transitions``,
``jobs.ModelCache``, the bounded function cache, ``decision_log`` and the
Backlot ``EventLog``. ``JobEventLog.append`` fsyncs on every write (~0.12 s
here), so 2000 durable appends would take minutes; the log gets 50 real
appends and the read path carries the repetition instead.
"""

from __future__ import annotations

import gc
import time
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def test_job_event_log_append_and_read_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.job_events import JobEventLog, event, from_dict, to_dict

    log = JobEventLog(tmp_path / "events.jsonl")
    log.append(event("job", "started", at=0.0, message="warm up"))  # warm-up

    probe = event("probe", "log", at=0.0)
    event_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    # Each append is one fsync'd write, so 50 durable appends then 2000 reads.
    for index in range(50):
        item = event(
            "job",
            "progress",
            progress=(index % 120) / 100.0,
            message=f"step {index}",
            payload={"i": index},
            at=float(index),
        )
        log.append(item)
        assert from_dict(to_dict(item)) == item
    for _ in range(2000):
        newest = log.read("job", limit=10)
        everything = log.read(limit=0)
        fresh = log.since("job", 40.0)
        latest = log.latest("job")
        assert len(newest) == 10 and newest[-1].at == 49.0
        assert everything == []
        assert len(fresh) == 9  # at 41..49, strictly after 40
        assert latest is not None and latest.at == 49.0
    _, peak = tracemalloc.get_traced_memory()
    del newest, everything, fresh, latest
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert event_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_canvas_board_to_timeline_does_not_grow_memory() -> None:
    from vicp.server.web.canvas_editor import board_to_timeline, validate_board_timeline

    warm_nodes = [{"id": "n0", "kind": "note", "text": "warm", "start": 0, "end": 10}]
    board_to_timeline(warm_nodes, [])  # warm-up

    probe = board_to_timeline([{"id": "probe", "kind": "note"}], [])
    timeline_ref = weakref.ref(probe)
    del probe
    gc.collect()

    kinds = ("note", "image", "clip", "voice", "text")
    tracemalloc.start()
    for index in range(500):
        board = [
            {
                "id": f"n{step}",
                "kind": kinds[(step + index) % len(kinds)],
                "x": step * 160,
                "y": step * 90,
                "text": f"node {step} pass {index}",
                "start": step * 12,
                "end": step * 12 + 10,
                "asset": "media/clip.mp4",
            }
            for step in range(6)
        ]
        wired = index % 6
        wires = [{"source": "n0", "target": f"n{wired}"}]
        timeline = board_to_timeline(board, wires, fps=30, width=1920, height=1080)
        assert validate_board_timeline(board, wires) == []
        assert len(timeline.layers) == 6
        assert timeline.layers[wired].enter is not None
        assert all(layer.enter is None for step, layer in enumerate(timeline.layers) if step != wired)
        assert timeline.duration_f == 70  # last node: start 60 + 10 frames
        assert all(0.0 <= layer.transform.x <= 1.0 for layer in timeline.layers)
        assert all(0.0 <= layer.transform.y <= 1.0 for layer in timeline.layers)
    _, peak = tracemalloc.get_traced_memory()
    del timeline
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert timeline_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_provider_selector_does_not_grow_memory() -> None:
    from vicp.core.providers.selector import ProviderScore, ProviderSpec, select_provider

    warm = [ProviderSpec(name="warm", capabilities={"video_gen"})]
    best_warm = select_provider("video_gen", warm)
    assert best_warm is not None and best_warm.provider == "warm"  # warm-up

    probe = ProviderScore(provider="probe", total=0.0)
    score_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        candidates = [
            ProviderSpec(
                name=f"p{step}",
                capabilities={"video_gen"} if step % 2 == 0 else {"tts"},
                quality=(index + step) % 10 / 10.0,
                cost_per_unit=float(step),
                latency_ms=100.0 + step,
                agent_skills=[f"skill-{step}"],
            )
            for step in range(5)
        ]
        best = select_provider("video_gen", candidates)
        required = select_provider("video_gen", candidates, required_capabilities={"blender"})
        capped = select_provider("video_gen", candidates, budget_cap_usd=0.5)
        assert best is not None and 0.0 < best.total <= 1.0
        assert required is None
        assert capped is not None and capped.provider == "p0"
    _, peak = tracemalloc.get_traced_memory()
    del candidates, best, required, capped, best_warm
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert score_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_transition_apply_does_not_grow_memory() -> None:
    import numpy as np

    from vicp.core.media.transitions import apply
    from vicp.core.schemas import Transition

    frame = np.zeros((48, 64, 3), np.uint8)
    transitions = [
        Transition(at_f=10, type="flash", frames=8),
        Transition(at_f=10, type="wipe", frames=10, direction="left"),
        Transition(at_f=10, type="whip", frames=8, direction="down"),
        Transition(at_f=10, type="glitch", frames=6, seed=3),
    ]
    assert apply(frame, 10, transitions).shape == frame.shape  # warm-up

    probe = Transition(at_f=0, type="flash")
    transition_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(500):
        current = np.full((48, 64, 3), index % 255, np.uint8)
        result = apply(current, index % 20, transitions)
        assert result.shape == current.shape and result.dtype == np.uint8
    _, peak = tracemalloc.get_traced_memory()
    del result, current
    gc.collect()
    current_bytes, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert transition_ref() is None
    assert peak < 10 * MIB
    assert current_bytes < 5 * MIB


def test_model_cache_lease_does_not_grow_memory() -> None:
    from vicp.core.jobs import ModelCache

    class Model:
        pass

    cache = ModelCache()
    with cache.lease("model", Model, 1) as warm:
        assert isinstance(warm, Model)  # warm-up
    assert cache.loaded() == {"model": 1}

    tracemalloc.start()
    for index in range(2000):
        with cache.lease("model", Model, 1) as model:
            assert isinstance(model, Model)
        if index % 100 == 99:
            assert cache.clear() == 1
            assert cache.loaded() == {}
    del model
    with cache.lease("model", Model, 1) as last:
        last_ref = weakref.ref(last)
    del last
    _, peak = tracemalloc.get_traced_memory()
    assert cache.clear() == 1
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert cache.loaded() == {}
    assert last_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_function_cache_lru_does_not_grow_memory() -> None:
    from vicp.core import cache

    class Cached:
        pass

    cache.clear_memory()
    cache.reset_stats()

    @cache.cached()
    def compute(index: int) -> Cached:
        return Cached()

    first = compute(0)
    first_ref = weakref.ref(first)
    del first
    assert cache.stats()["memory_size"] == 1  # warm-up

    tracemalloc.start()
    for index in range(2000):
        value = compute(index)
        assert cache.make_key(compute, (index,), {}) == compute.make_key(index)
        assert value is compute(index)  # second call is a hit
    stats = cache.stats()
    assert stats["memory_size"] == stats["memory_max"] == 256
    assert stats["misses"] == 2000 and stats["hits"] == 2001  # index 0 was a hit twice, from the warm-up
    _, peak = tracemalloc.get_traced_memory()
    del value
    cache.clear_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    cache.reset_stats()
    tracemalloc.stop()

    assert first_ref() is None  # evicted from the bounded LRU long before the end
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_decision_log_append_and_read_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.decision_log import Decision, DecisionLog

    log = DecisionLog(tmp_path / "decisions.json")
    log.append(Decision(stage="warm", choice="warm up"))  # warm-up

    probe = Decision(stage="probe", choice="probe")
    decision_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(100):
        log.append(
            Decision(
                stage=f"stage-{index % 7}",
                choice=f"choice-{index}",
                alternatives=[f"alt-{step}" for step in range(index % 3)],
                confidence=(index % 10) / 10.0,
                reasoning=f"why {index}",
                timestamp=float(index),
            )
        )
    items = log.read()
    stage = log.for_stage("stage-3")
    assert len(items) == 101 and len(stage) == 14
    assert stage[0]["choice"] == "choice-3" and stage[-1]["choice"] == "choice-94"
    _, peak = tracemalloc.get_traced_memory()
    del items, stage
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert decision_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_board_event_log_emit_and_read_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.events import BoardEvent, EventLog

    log = EventLog(tmp_path / "board.json")
    log.emit("warm", {"n": 0})  # warm-up

    probe = BoardEvent(kind="probe")
    event_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(100):
        emitted = log.emit(f"kind-{index % 5}", {"index": index, "tags": [f"t{step}" for step in range(index % 4)]})
        assert emitted.kind == f"kind-{index % 5}"
    items = log.read()
    recent = log.since(0.0)
    none_yet = log.since(time.time() + 3600)
    assert len(items) == 101 and len(recent) == 101 and none_yet == []
    assert items[-1]["payload"]["index"] == 99
    _, peak = tracemalloc.get_traced_memory()
    del items, recent, none_yet, emitted
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert event_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
