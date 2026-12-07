"""Performance budgets for the Phase 3 modules (generous; catches pathological regressions)."""

from __future__ import annotations

import time


def test_provider_and_contract_lookup_speed() -> None:
    from vicp.core.provider_contracts import contracts_for, get_contract
    from vicp.core.providers.adapters import all_providers, providers_for

    began = time.perf_counter()
    for _ in range(20_000):
        get_contract("fal")
        contracts_for("video_gen")
        providers_for("video_gen")
        all_providers()
    elapsed = time.perf_counter() - began
    assert elapsed < 3.0, f"provider lookups too slow: {elapsed:.2f}s"


def test_pacing_and_stock_speed() -> None:
    from vicp.core.pacing import analyze_pacing
    from vicp.core.stock_search import plan_search

    durations = [1.0, 2.0, 3.0, 4.0, 5.0]
    began = time.perf_counter()
    for _ in range(5_000):
        analyze_pacing(durations)
        plan_search("ocean")
    elapsed = time.perf_counter() - began
    assert elapsed < 5.0, f"pacing/stock too slow: {elapsed:.2f}s"
