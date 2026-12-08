"""Performance budgets for server-side helpers not covered by the other perf suites.

Every endpoint function is called directly - no TestClient, no server startup, no network - so
these budgets time the plain Python work behind the routes (filesystem scans, serializers, parsers)
in-process. Budgets are generous upper bounds (1-2 s per batch) meant to catch pathological
regressions (an accidental O(n^2) loop, a per-call re-parse, a whole-file read), not to measure
micro-optimisations. Every measurement is the best of a few runs so a noisy neighbour on a shared
box cannot fail the suite.
"""

from __future__ import annotations

import json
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
def test_library_productions_endpoint_budget(tmp_path: Path) -> None:
    from vicp.server.web.editors import library_productions_endpoint

    for i in range(5):
        production = tmp_path / f"production-{i}"
        production.mkdir()
        (production / "project.json").write_text(
            json.dumps({"name": f"production-{i}", "status": "done", "updated_at": 1000.0 + i, "size_bytes": 10 * i}),
            encoding="utf-8",
        )

    def work() -> None:
        for _ in range(1000):
            library_productions_endpoint(str(tmp_path))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_backlot_derive_state_budget() -> None:
    from vicp.core.backlot_board import derive_state, to_dict

    stages: list[dict[str, Any]] = [
        {
            "name": f"stage-{i}",
            "status": "done" if i % 2 else "running",
            "cost_usd": i * 0.5,
            "duration_s": i * 2.0,
            "updated_at": float(i),
        }
        for i in range(10)
    ]

    def work() -> None:
        for _ in range(1000):
            to_dict(derive_state("perf-project", stages))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_interchange_fcpxml_endpoint_budget() -> None:
    from vicp.server.web.editors import InterchangeBody, interchange_fcpxml_endpoint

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
        for _ in range(500):
            interchange_fcpxml_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_keyframes_endpoint_3_keyframes_budget() -> None:
    from vicp.server.web.editors import KeyframeBody, keyframes_endpoint

    body = KeyframeBody(
        property_name="scale",
        keyframes=[
            {"t": 0.0, "value": 0.5},
            {"t": 1.0, "value": 1.25, "easing": "ease-in-out"},
            {"t": 2.0, "value": 1.0},
        ],
        t=0.75,
    )

    def work() -> None:
        for _ in range(500):
            keyframes_endpoint(body)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_autosave_save_endpoint_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.autosave import Autosaver
    from vicp.server.web.editors import AutosaveBody, autosave_save_endpoint

    save_dir = tmp_path / "autosave"
    monkeypatch.setattr(
        "vicp.core.autosave.Autosaver",
        lambda _directory, keep=10, interval_s=60.0: Autosaver(save_dir, keep=keep, interval_s=interval_s),
    )
    body = AutosaveBody(payload={"layers": [{"id": f"l{i}", "start_f": i} for i in range(10)]}, label="perf", keep=5)

    def work() -> None:
        for _ in range(500):
            autosave_save_endpoint(body)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_editor_scene_endpoints_budget() -> None:
    from vicp.server.web.editors import SceneBody, ScenesBody, editor_state_scenes, editor_state_scenes_set

    scenes = ScenesBody(
        scenes=[
            SceneBody(scene_id=f"s{i}", label=f"Scene {i}", start_s=float(i), end_s=float(i + 1), clip_ids=[f"c{i}"])
            for i in range(10)
        ]
    )

    def work() -> None:
        for _ in range(500):
            editor_state_scenes_set(scenes)
            editor_state_scenes()

    try:
        assert best_of(3, work) < 1.0
    finally:
        editor_state_scenes_set(ScenesBody())


@pytest.mark.perf
def test_profiles_list_endpoint_budget() -> None:
    from vicp.server.web.editors import profiles_list_endpoint

    def work() -> None:
        for _ in range(1000):
            profiles_list_endpoint()

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_env_parse_endpoint_20_keys_budget() -> None:
    from vicp.server.web.editors import EnvKeysBody, env_parse_endpoint

    text = "\n".join(f"KEY_{i}=value-{i}" for i in range(20))
    body = EnvKeysBody(text=text, required=[f"KEY_{i}" for i in range(20)] + ["MISSING_KEY"])

    def work() -> None:
        for _ in range(1000):
            env_parse_endpoint(body)

    assert best_of(3, work) < 1.0
