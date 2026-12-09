"""Performance budgets for the newest modules, last round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``page_render.protocol_preamble``,
``plugin_runtime.service_status`` and ``determinism.digest_frames`` had no perf test of their own
(``page_render.render_page_frame``, ``plugin_runtime.registry_state`` and
``determinism.compare_runs`` are covered for other APIs). ``lipsync_render.mouth_states``,
``local_video_gen.plan``, ``atlas_gateway.request_for`` and ``color.Color.to_css`` already had
budgets; the ones here pin the exact volumes requested (100, 5000, 2000 and 5000 calls).
``text_layout.metrics`` was dropped: ``text_layout`` has no ``metrics`` API -- it exposes
``measure``, whose no-font fallback is already budgeted at 5000 calls in ``test_deep_budgets.py``.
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
def test_lipsync_render_mouth_states_10s_audio_100_calls_budget() -> None:
    import numpy as np

    from vicp.core.lipsync_render import mouth_states

    rate = 16_000
    samples = np.sin(np.arange(rate * 10, dtype=np.float64) / 40.0)

    def work() -> None:
        for _ in range(100):
            states = mouth_states(samples, rate)
            assert len(states) == 300
            assert states[0].at_s == 0.0 and states[-1].at_s == pytest.approx(299 / 30)
            assert all(0.0 <= state.openness <= 1.0 for state in states)
            assert all(0.6 <= state.width_scale <= 1.4 for state in states)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_local_video_gen_plan_5000_calls_budget() -> None:
    from vicp.core.local_video_gen import plan

    def work() -> None:
        for index in range(5000):
            request = plan(f"prompt {index}", width=320, height=192, frames=9, fps=8, model="wan", seed=index)
            assert request.width == 320 and request.height == 192
            assert request.frames == 9 and request.fps == 8
            assert request.model == "wan" and request.seed == index
            assert request.prompt == f"prompt {index}"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_page_render_protocol_preamble_5000_calls_budget() -> None:
    from vicp.core.page_render import protocol_preamble

    def work() -> None:
        for _ in range(5000):
            preamble = protocol_preamble()
            assert preamble.startswith("// Browser execution")
            assert "globalThis.FILM_CLOCK" in preamble and "Math.random" in preamble

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_plugin_runtime_service_status_5000_calls_budget() -> None:
    from vicp.core.plugin_runtime import ServiceDescriptor, service_status

    descriptor = ServiceDescriptor(
        name="atlas",
        plugin="atlas-plugin",
        api_key_env="VICP_PERF_UNSET_KEY",
        models=["image-model", "video-model"],
        base_url="https://atlas.example.test",
    )

    def work() -> None:
        for _ in range(5000):
            status = service_status(descriptor)
            assert status == {
                "name": "atlas",
                "configured": False,
                "models": ["image-model", "video-model"],
                "base_url": "https://atlas.example.test",
            }
            assert status["models"] is not descriptor.models

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_atlas_gateway_request_for_2000_calls_budget() -> None:
    from vicp.core.atlas_gateway import ATLAS_BASE_URL, atlas_gateway, request_for

    gateway = atlas_gateway()
    payload = {"prompt": "a deterministic frame", "duration": 5}

    def work() -> None:
        for _ in range(2000):
            request = request_for(gateway, "video", payload, api_key="perf-key")
            assert request["url"].startswith(ATLAS_BASE_URL)
            assert request["method"] == "POST"
            assert request["headers"] == {"Authorization": "Bearer perf-key"}
            assert request["json"] == payload and request["json"] is not payload

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_determinism_digest_frames_50_pngs_100_calls_budget(tmp_path: Path) -> None:
    from PIL import Image

    from vicp.core.determinism import digest_frames

    paths: list[str] = []
    for index in range(50):
        path = tmp_path / f"frame_{index:04d}.png"
        Image.new("RGB", (4, 3), (index % 256, 10, 20)).save(path)
        paths.append(str(path))

    def work() -> None:
        for _ in range(100):
            digests = digest_frames(paths)
            assert len(digests) == 50
            assert digests[0].index == 0 and digests[-1].index == 49
            assert digests[0].size == (4, 3) and len(digests[0].sha256) == 64

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_color_to_css_5000_calls_budget() -> None:
    from vicp.core.color import Color

    def work() -> None:
        for index in range(5000):
            alpha = 0.5 if index % 3 == 0 else 1.0
            css = Color((index % 255) / 255, ((index * 7) % 255) / 255, ((index * 13) % 255) / 255, alpha).to_css()
            assert css.startswith("rgba(" if alpha != 1.0 else "rgb(")

    assert best_of(3, work) < 1.0
