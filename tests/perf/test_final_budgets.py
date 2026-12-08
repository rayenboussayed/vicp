"""Performance budgets for the newest modules (final round).

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Every API from the candidate list is present in this codebase, so nothing was dropped:
``provider_engine.generate`` (dry run) and ``provider_engine.engine_status``,
``plugin_runtime.registry_state``, ``reframe.face_centered_plan`` on 100 frames,
``stock_fetch.search_all`` with the live gate off, ``interchange.from_fcpxml`` on a 20-clip
document and ``artifact_schema.validate_named``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

PLUGIN_ENTRY = """\
def run(params):
    return {"params": params, "ok": True}
"""


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


def _clear_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset every provider key so ``generate`` is guaranteed to take the dry-run path."""
    from vicp.core.routing import PROVIDER_ENV_KEYS

    for variable in PROVIDER_ENV_KEYS.values():
        monkeypatch.delenv(variable, raising=False)


def _write_plugin_tree(root: Path, count: int) -> None:
    """Write ``count`` minimal plugins under ``root``, each declaring one workbench, service and connector."""
    for index in range(count):
        folder = root / f"plugin-{index:02d}"
        folder.mkdir()
        manifest: dict[str, object] = {
            "name": f"plugin-{index:02d}",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "workbenches": [f"workbench-{index:02d}"],
            "services": [{"name": f"service-{index:02d}", "kind": "speech"}],
            "connectors": [f"connector-{index:02d}"],
        }
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "main.py").write_text(PLUGIN_ENTRY, encoding="utf-8")


def _fcpxml_doc(clips: int) -> str:
    """A valid FCPXML 1.10 document with ``clips`` one-second asset-clips on the sequence spine."""
    assets = "\n".join(
        f'    <asset id="a{index}" name="clip-{index}.mp4" start="0s" duration="3000/3000s" hasVideo="1" format="r1"/>'
        for index in range(clips)
    )
    spine = "\n".join(
        f'            <asset-clip ref="a{index}" offset="{3000 * index}/3000s" start="0s" '
        f'duration="3000/3000s" name="clip-{index}.mp4"/>'
        for index in range(clips)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<fcpxml version="1.10">\n'
        "  <resources>\n"
        '    <format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080"/>\n'
        f"{assets}\n"
        "  </resources>\n"
        '  <library><event name="demo"><project name="demo">\n'
        f'    <sequence format="r1" duration="{3000 * clips}/3000s" tcStart="0s" tcFormat="NDF">\n'
        "      <spine>\n"
        f"{spine}\n"
        "      </spine>\n"
        "    </sequence>\n"
        "  </project></event></library>\n"
        "</fcpxml>\n"
    )


@pytest.mark.perf
def test_provider_engine_generate_dry_run_1000_calls_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.provider_engine import generate

    _clear_provider_keys(monkeypatch)

    def work() -> None:
        for index in range(1000):
            result = generate("tts", {"text": f"hello {index}"})
            assert result.ok and result.dry_run
            assert result.meta["request"]["path"] == "/v1/text-to-speech"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_provider_engine_engine_status_1000_calls_budget() -> None:
    from vicp.core.provider_engine import engine_status

    def work() -> None:
        for _ in range(1000):
            status = engine_status()
            assert "providers" in status and "local_engines" in status

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_plugin_runtime_registry_state_1000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry, registry_state

    _write_plugin_tree(tmp_path, 10)
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 10

    def work() -> None:
        for _ in range(1000):
            state = registry_state(registry)
            assert state["summary"] == {"workbench": 10, "service": 10, "connector": 10}
            assert len(state["plugins"]) == 10

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_reframe_face_centered_plan_100_frames_100_calls_budget() -> None:
    from vicp.core.face_tracking import Box
    from vicp.core.reframe import face_centered_plan

    detections = [[Box(200.0 + 8 * index, 100.0, 160.0, 160.0)] for index in range(100)]

    def work() -> None:
        for _ in range(100):
            plan = face_centered_plan(detections, 1920, 1080, 1080, 1920)
            assert len(plan["frames"]) == 100

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_stock_fetch_search_all_offline_1000_calls_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.stock_fetch import search_all

    monkeypatch.delenv("VICP_STOCK_LIVE", raising=False)

    def work() -> None:
        for _ in range(1000):
            assert search_all("nebula") == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_interchange_from_fcpxml_20_clips_100_calls_budget() -> None:
    from vicp.core.interchange import from_fcpxml

    document = _fcpxml_doc(20)

    def work() -> None:
        for _ in range(100):
            timeline = from_fcpxml(document)
            assert len(timeline.layers) == 20
            assert timeline.duration_f == 600

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_artifact_schema_validate_named_2000_calls_budget() -> None:
    from vicp.core.artifact_schema import SCHEMAS, validate_named

    names = sorted(SCHEMAS)
    payloads: dict[str, dict[str, Any]] = {
        "script": {"lines": ["a", "b"], "word_count": 2},
        "render_report": {"output": "out.mp4", "ok": True, "duration_s": 1.5},
        "review": {"verdict": "ok", "score": 0.9, "notes": ["n"]},
    }

    def work() -> None:
        for index in range(2000):
            name = names[index % len(names)]
            errors = validate_named(name, payloads.get(name, {}))
            if name in payloads:
                assert not errors
        assert validate_named("missing-schema", {}) == ["unknown artifact schema: missing-schema"]

    assert best_of(3, work) < 1.0
