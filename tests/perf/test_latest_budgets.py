"""Performance budgets for the latest modules not covered by the other perf suites.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Modules from the candidate list that are absent from the codebase were dropped:
``interchange.from_edl``/``from_fcpxml`` (only ``to_edl``/``to_fcpxml`` exist) and
``enhance.plan_matting`` (the enhance package exposes upscale/remove_background/restore_face).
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
def test_provider_client_build_request_newest_providers_1000_calls_budget() -> None:
    from vicp.core.provider_client import build_request

    # The providers added after fal/elevenlabs/openai, each with one capability it serves.
    pairs = [
        ("kling", "video_gen"),
        ("seedance", "video_gen"),
        ("runway", "video_gen"),
        ("veo", "video_gen"),
        ("grok", "image_gen"),
        ("heygen", "tts"),
        ("mureka", "music"),
    ]
    payload = {"prompt": "a cat"}

    def work() -> None:
        seen: set[str] = set()
        for i in range(1000):
            provider, capability = pairs[i % len(pairs)]
            request = build_request(provider, capability, payload, api_key="sk-test")
            seen.add(request.provider)
        assert seen == {provider for provider, _ in pairs}

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_timeline_edit_gain_speed_and_fades_1000_calls_budget() -> None:
    from vicp.core.schemas import Layer, Timeline, VideoSource
    from vicp.core.timeline_edit import set_fades, set_source_gain, set_speed

    base = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[Layer(id="vid", start_f=0, end_f=60, source=VideoSource(asset="v.mp4"))],
    )

    def work() -> None:
        for i in range(1000):
            gained = set_source_gain(base, "vid", 0.5 + (i % 4) * 0.5)
            sped = set_speed(base, "vid", 0.5 + (i % 10) / 2)
            faded = set_fades(base, "vid", (i % 5) / 10, (i % 7) / 10)
        assert gained.layers[0].id == sped.layers[0].id == faded.layers[0].id == "vid"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_artifact_schema_validate_named_1000_calls_budget() -> None:
    from vicp.core.artifact_schema import SCHEMAS, validate_named

    names = sorted(SCHEMAS)
    payloads: dict[str, dict[str, Any]] = {
        "script": {"lines": ["a", "b"], "word_count": 2},
        "render_report": {"output": "out.mp4", "ok": True, "duration_s": 1.5},
        "review": {"verdict": "ok", "score": 0.9, "notes": ["n"]},
    }

    def work() -> None:
        for i in range(1000):
            name = names[i % len(names)]
            errors = validate_named(name, payloads.get(name, {}))
            if name in payloads:
                assert not errors
        assert validate_named("missing-schema", {}) == ["unknown artifact schema: missing-schema"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_routing_route_provider_1000_calls_budget() -> None:
    from vicp.core.routing import route_provider

    capabilities = ["tts", "video_gen", "image_gen", "music"]

    def work() -> None:
        for i in range(1000):
            routed = route_provider(capabilities[i % len(capabilities)])
        assert routed["provider"]
        assert isinstance(routed["request_template"], dict)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_project_scaffold_list_projects_100_calls_on_10_projects_budget(tmp_path: Path) -> None:
    from vicp.core.project_scaffold import create_project, list_projects

    root = tmp_path / "projects"
    for i in range(10):
        create_project(root / f"project-{i:02d}")

    def work() -> list[dict[str, Any]]:
        return list_projects(root)

    rows = work()
    assert len(rows) == 10
    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_version_history_merge3_1000_calls_budget() -> None:
    from vicp.core.version_history import merge3

    base = {"title": "first", "nested": {"a": 1, "b": 2}, "tags": ["x"]}
    ours = {"title": "ours", "nested": {"a": 9, "b": 2}, "tags": ["x", "y"]}
    theirs = {"title": "first", "nested": {"a": 5, "b": 3}, "tags": ["z"]}

    def work() -> None:
        for i in range(1000):
            merged, conflicts = merge3(base, {**ours, "title": f"ours-{i}"}, theirs)
        assert merged["nested"] == {"a": 9, "b": 3}
        assert conflicts == ["conflict at 'nested.a': kept ours", "conflict at 'tags': kept ours"]

    assert best_of(3, work) < 1.0
