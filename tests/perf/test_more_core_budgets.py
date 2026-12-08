"""Performance budgets for core modules not covered by the other perf suites.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


@pytest.mark.perf
def test_transcript_parse_and_format_1000_cues_budget() -> None:
    from vicp.core.transcript import parse_transcript, to_srt, to_words

    srt = "\n\n".join(
        f"{i + 1}\n00:00:{i % 60:02d},000 --> 00:00:{i % 60:02d},800\ncue {i} with a few words in it"
        for i in range(1000)
    )
    cues = parse_transcript(srt)

    def work() -> None:
        for _ in range(50):
            parse_transcript(srt)
        for _ in range(500):
            to_srt(cues)
            to_words(cues)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_stock_sources_1000_lookups_budget() -> None:
    from vicp.core.stock_sources import free_sources, list_sources, sources_for

    def work() -> None:
        for _ in range(1000):
            list_sources()
            sources_for("video")
            free_sources()

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_stock_search_1000_plans_budget() -> None:
    from vicp.core.stock_search import plan_search, search_sources

    def work() -> None:
        for _ in range(1000):
            plan_search("ocean waves", sources=["pexels", "pixabay"])
            search_sources("image")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_video_tags_1000_scene_builds_on_1000_frames_budget() -> None:
    from vicp.core.video_tags import FrameTags, build_scene, to_dict

    frames = [
        FrameTags(
            timestamp_s=i / 30.0,
            brightness=100.0,
            contrast=20.0,
            dominant_color=(10, 10, 10),
            is_black=False,
            is_static=i % 2 == 0,
        )
        for i in range(1000)
    ]

    def work() -> None:
        for _ in range(1000):
            to_dict(build_scene(0.0, 1000 / 30.0, frames))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_scoring_1000_ranks_on_50_providers_budget() -> None:
    from vicp.core.scoring import rank_providers, score_provider

    dims = {
        "task_fit": 0.5,
        "output_quality": 0.5,
        "control": 0.5,
        "reliability": 0.5,
        "cost_efficiency": 0.5,
        "latency": 0.5,
        "continuity": 0.5,
    }

    def work() -> None:
        for _ in range(1000):
            rank_providers([score_provider(f"p{i}", dims) for i in range(50)])

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_selectors_1000_selects_budget() -> None:
    from vicp.core.selectors import FALLBACKS, find_fallback, select

    capabilities = sorted(FALLBACKS)

    def work() -> None:
        for i in range(1000):
            capability = capabilities[i % len(capabilities)]
            chain = FALLBACKS[capability].providers
            if not chain:
                continue
            select(capability, chain)
            select(capability, chain, user_pref=chain[-1])
            find_fallback(capability, chain[0], chain)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_budget_modes_1000_decisions_budget() -> None:
    from vicp.core.budget_modes import BudgetMode, decide, mode_from_str

    def work() -> None:
        for i in range(1000):
            decide(BudgetMode.CAP, i * 0.01, 5.0, 0.5)
            decide(BudgetMode.WARN, i * 0.01, 5.0, 0.5)
            mode_from_str("cap")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_cost_tracker_1000_cycles_budget() -> None:
    from vicp.core.budget import BudgetMode
    from vicp.core.cost_tracker import CostTracker

    def work() -> None:
        tracker = CostTracker(cap_usd=100.0, mode=BudgetMode.WARN)
        for i in range(1000):
            entry = tracker.estimate("render", 0.01 + (i % 5) * 0.001)
            tracker.reserve(entry, entry.estimated)
            tracker.reconcile(entry, entry.estimated * 0.8)
        tracker.total_spent()
        tracker.over_cap()

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_delivery_promise_1000_classifies_budget() -> None:
    from vicp.core.delivery_promise import classify_promise, validate_promise

    def work() -> None:
        for i in range(1000):
            promise = classify_promise(has_source_media=i % 2 == 0, data_heavy=i % 3 == 0)
            validate_promise(promise, motion_ratio=(i % 100) / 100)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_slideshow_risk_1000_scores_budget() -> None:
    from vicp.core.slideshow_risk import DIMS, score, to_dict

    dims = dict.fromkeys(DIMS, 0.3)

    def work() -> None:
        for _ in range(1000):
            to_dict(score(dims))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_precompose_1000_gates_budget() -> None:
    from vicp.core.delivery_promise import classify_promise
    from vicp.core.precompose import precompose_gate

    promise = classify_promise()

    def work() -> None:
        for _ in range(1000):
            precompose_gate(
                promise=promise,
                motion_ratio=0.8,
                slideshow_risk={"repetition": 0.1, "weak_motion": 0.1},
            )

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_composition_validator_1000_validations_budget() -> None:
    from vicp.core.composition_validator import validate_composition

    comp: dict[str, Any] = {
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "layers": [{"start": i * 10, "end": i * 10 + 30} for i in range(10)],
        "audio": [{"gain_db": 0}],
    }

    def work() -> None:
        for _ in range(1000):
            validate_composition(comp)

    assert best_of(3, work) < 1.0
