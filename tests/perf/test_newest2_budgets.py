"""Performance budgets for the newest modules.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``provider_contracts``,
``face_tracking`` and ``stock_fetch`` already have perf tests for other APIs, but
``provider_contracts.refresh``, ``face_tracking.detections_to_boxes`` and
``stock_fetch.search_all`` with the live gate off are covered here; ``page_render``,
``atlas_gateway``, ``screen_recorder``, ``config.load_yaml_config`` and
``analysis_tools.semantic_search`` had no perf coverage at all.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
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
def test_page_render_render_page_frame_50_frames_budget() -> None:
    from vicp.core.film_html import timeline_to_film_html
    from vicp.core.page_render import render_page_frame
    from vicp.core.schemas import Layer, TextSource, Timeline

    timeline = Timeline(
        fps=30,
        width=160,
        height=90,
        duration_f=60,
        background="#000000",
        layers=[
            Layer(id="first", start_f=0, end_f=60, source=TextSource(text="one")),
            Layer(id="late", start_f=30, end_f=60, source=TextSource(text="two")),
        ],
    )
    declaration = "<script>window.film = { width: 160, height: 90, duration: 2.0, ready: true };</script>"
    html = timeline_to_film_html(timeline).replace("</head>", declaration + "</head>")

    def work() -> None:
        for frame in range(50):
            rendered = render_page_frame(html, frame)
            assert rendered.index == frame
            assert rendered.image.shape == (90, 160, 3)
            assert rendered.timeline_summary["layers"] == 2

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_provider_contracts_refresh_1000_calls_budget() -> None:
    from vicp.core.provider_contracts import CONTRACTS, refresh, to_catalog

    catalog = to_catalog()

    def work() -> None:
        for _ in range(1000):
            report = refresh(catalog)
            assert report["providers"] == len(CONTRACTS)
            assert report["models_added"] == 0 and report["models_updated"] == 0
            assert report["errors"] == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_atlas_gateway_request_for_1000_calls_budget() -> None:
    from vicp.core.atlas_gateway import ATLAS_BASE_URL, atlas_gateway, request_for

    gateway = atlas_gateway()
    payload = {"prompt": "a deterministic frame", "duration": 5}

    def work() -> None:
        for _ in range(1000):
            request = request_for(gateway, "video", payload)
            assert request["url"].startswith(ATLAS_BASE_URL)
            assert request["method"] == "POST"
            assert request["headers"] == {}
            assert request["json"] == payload

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_screen_recorder_record_available_5000_calls_budget() -> None:
    from vicp.core.screen_recorder import plan, record_available

    capture = plan("ffmpeg_x11grab", region=(0, 0, 1280, 720), fps=30)

    def work() -> None:
        for _ in range(5000):
            available, reason = record_available(capture)
            assert isinstance(available, bool)
            assert "x11grab" in reason

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_config_load_yaml_config_1000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.config import load_yaml_config

    path = tmp_path / "config.yaml"
    path.write_text("server:\n  host: 127.0.0.1\n  port: 4000\nbudget:\n  total_usd: 5.0\n", encoding="utf-8")

    def work() -> None:
        for _ in range(1000):
            config = load_yaml_config(path)
            assert config["server"]["port"] == 4000
            assert config["budget"]["total_usd"] == 5.0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_stock_fetch_search_all_live_off_1000_calls_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.stock_fetch import live_enabled, search_all

    monkeypatch.delenv("VICP_STOCK_LIVE", raising=False)

    def work() -> None:
        for _ in range(1000):
            assert live_enabled() is False
            assert search_all("nebula") == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_analysis_tools_semantic_search_1000_calls_budget() -> None:
    from vicp.core.analysis_tools import semantic_search

    index = {
        f"frame_{n:03d}.png": [[(n + d) / 100.0 for d in range(16)], [(n - d) / 100.0 for d in range(16)]]
        for n in range(50)
    }
    query = [0.5] * 16

    def work() -> None:
        for _ in range(1000):
            hits = semantic_search(index, query, k=5)
            assert len(hits) == 5
            assert hits[0][1] >= hits[-1][1]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_face_tracking_detections_to_boxes_5000_calls_budget() -> None:
    from vicp.core.face_tracking import detections_to_boxes

    detections = [
        [
            {"x": float(10 * frame), "y": 20.0, "w": 60.0, "h": 60.0, "score": 0.9},
            {"x": 90.0, "y": 20.0, "w": 40.0, "h": 40.0},
        ]
        for frame in range(10)
    ]

    def work() -> None:
        for _ in range(5000):
            frames = detections_to_boxes(detections)
            assert len(frames) == 10
            assert frames[0][1].score == 1.0
            assert len(frames[9]) == 2

    assert best_of(3, work) < 1.0
