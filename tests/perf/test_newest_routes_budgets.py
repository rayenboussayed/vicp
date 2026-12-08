"""Performance budgets for the newest editor routes, called as plain functions.

Like ``test_server_helpers_budgets.py``: no TestClient, no server startup and no
network - the endpoint functions behind the routes run in-process, so the budget
times the real Python work (merge, resolve, request planning, CSS placement,
shot-list parsing, scoring). Budgets are generous upper bounds (1 s per batch)
that catch pathological regressions, and every measurement is the best of a few
runs so a noisy neighbour on a shared box cannot fail the suite.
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
def test_version_merge_endpoint_budget() -> None:
    from vicp.server.web.editors import VersionMergeBody, version_merge_endpoint

    body = VersionMergeBody(
        base={"title": "v1", "layers": {"intro": {"start": 0}, "outro": {"start": 90}}},
        ours={"title": "v2", "layers": {"intro": {"start": 5}, "outro": {"start": 90}}, "extra": [1, 2]},
        theirs={"title": "v1", "layers": {"intro": {"start": 0}, "outro": {"start": 100}}},
    )

    def work() -> None:
        for _ in range(1000):
            version_merge_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_duration_resolve_endpoint_budget() -> None:
    from vicp.server.web.editors import DurationBody, duration_resolve_endpoint

    body = DurationBody(kind="frames", value=90.0, fps=30.0, scene_total_s=12.0)

    def work() -> None:
        for _ in range(1000):
            duration_resolve_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_frame_protocol_requests_endpoint_budget() -> None:
    from vicp.server.web.editors import FrameRequestsBody, frame_protocol_requests_endpoint

    # 10 s at 30 fps: 300 frame requests per call.
    body = FrameRequestsBody(duration_s=10.0, fps=30.0, how="export")

    def work() -> None:
        for _ in range(200):
            assert len(frame_protocol_requests_endpoint(body)["requests"]) == 300

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_css_placement_endpoint_budget() -> None:
    from vicp.server.web.editors import CssPlacementBody, css_placement_endpoint

    body = CssPlacementBody(x=0.25, y=0.1, w=0.5, h=0.4, rotate=5.0, z=20.0, rx=3.0, ry=-4.0, opacity=0.9)

    def work() -> None:
        for _ in range(1000):
            css_placement_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_shot_list_endpoint_budget() -> None:
    from vicp.server.web.editors import ShotListBody, shot_list_endpoint

    text = "\n".join(f"{i}. Shot {i} of the scene (dur: {i * 0.5}s) [35mm]" for i in range(1, 21))
    body = ShotListBody(text=text)

    def work() -> None:
        for _ in range(500):
            assert len(shot_list_endpoint(body)["shots"]) == 20

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_scoring_endpoint_budget() -> None:
    from vicp.server.web.editors import ScoringBody, scoring_endpoint

    body = ScoringBody(
        provider="fal",
        dims={"task_fit": 0.9, "output_quality": 0.8, "control": 0.6, "reliability": 0.7, "latency": 0.5},
    )

    def work() -> None:
        for _ in range(1000):
            scoring_endpoint(body)

    assert best_of(3, work) < 1.0
