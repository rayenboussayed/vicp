"""Performance budgets for the HTTP editor endpoint handlers, called directly.

The endpoint functions in ``vicp.server.web.editors`` are plain Python wrappers around the core
modules, so they are timed here in-process - no TestClient, no server startup, no network. Budgets
are generous upper bounds (1-2 s per batch) meant to catch pathological regressions (an accidental
O(n^2) loop, a per-call re-parse, a whole-file read), not to measure micro-optimisations. Every
measurement is the best of a few runs so a noisy neighbour on a shared box cannot fail the suite.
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
def test_editor_state_transport_budget() -> None:
    from vicp.server.web.editors import EditorStateBody, editor_state_transport

    body = EditorStateBody(duration_f=120, frame=42)

    def work() -> None:
        for i in range(1000):
            editor_state_transport(body, action="seek" if i % 2 else "play")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_commands_search_endpoint_budget() -> None:
    from vicp.server.web.editors import commands_search_endpoint

    queries = ("", "undo", "zoom")

    def work() -> None:
        for i in range(1000):
            commands_search_endpoint(queries[i % len(queries)])

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_chroma_key_and_beauty_endpoints_budget() -> None:
    from vicp.server.web.editors import BeautyBody, ChromaKeyBody, beauty_endpoint, chroma_key_endpoint

    def work() -> None:
        for _ in range(100):
            chroma_key_endpoint(ChromaKeyBody())
            beauty_endpoint(BeautyBody())

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_proxy_endpoint_4k_budget() -> None:
    from vicp.server.web.editors import ProxyBody, proxy_endpoint

    body = ProxyBody(source_width=3840, source_height=2160, preset="half")

    def work() -> None:
        for _ in range(200):
            proxy_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_multicam_endpoint_20_angles_budget() -> None:
    from vicp.server.web.editors import MulticamBody, multicam_endpoint

    body = MulticamBody(
        angles=[{"name": f"cam{i}", "offset_s": float(i), "duration_s": 600.0} for i in range(20)],
        duration_s=600.0,
        switch_every_s=5.0,
    )

    def work() -> None:
        for _ in range(100):
            multicam_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_interchange_edl_endpoint_budget() -> None:
    from vicp.server.web.editors import InterchangeBody, interchange_edl_endpoint

    body = InterchangeBody(
        timeline={
            "fps": 30,
            "width": 320,
            "height": 180,
            "duration_f": 60,
            "layers": [{"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi"}}],
        }
    )

    def work() -> None:
        for _ in range(100):
            interchange_edl_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_audio_waveform_endpoint_10k_samples_budget() -> None:
    from vicp.server.web.editors import WaveformBody, audio_waveform_endpoint

    body = WaveformBody(samples=[((i * 37) % 200 - 100) / 100.0 for i in range(10_000)], buckets=100)

    def work() -> None:
        for _ in range(500):
            audio_waveform_endpoint(body)

    assert best_of(3, work) < 2.0
