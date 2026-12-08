"""Memory smoke tests for the server endpoint layer.

Same style as ``test_memory_modules.py`` and ``test_phase3_memory.py``: a warm-up
call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.
"""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path

import pytest

MIB = 1024 * 1024


def test_editor_state_transport_does_not_accumulate() -> None:
    from vicp.server.web.editors import EditorStateBody, editor_state_transport

    body = EditorStateBody(duration_f=300, frame=42, rate=1.5)
    editor_state_transport(body, action="seek")  # warm-up: lazy imports and caches

    tracemalloc.start()
    for _ in range(2000):
        editor_state_transport(body, action="seek")
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_commands_search_endpoint_does_not_accumulate() -> None:
    from vicp.server.web.editors import commands_search_endpoint

    commands_search_endpoint("play")  # warm-up: lazy imports and caches

    tracemalloc.start()
    for _ in range(2000):
        commands_search_endpoint("play")
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_audio_waveform_endpoint_releases_svg_strings() -> None:
    from vicp.server.web.editors import WaveformBody, audio_waveform_endpoint

    body = WaveformBody(samples=[(i % 200) / 100.0 - 1.0 for i in range(10_000)], buckets=100)
    first = audio_waveform_endpoint(body)  # warm-up, and prove the response really carries an SVG
    assert first["svg"].startswith("<svg")
    del first

    tracemalloc.start()
    for _ in range(500):
        audio_waveform_endpoint(body)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_interchange_edl_endpoint_does_not_accumulate() -> None:
    from vicp.server.web.editors import InterchangeBody, interchange_edl_endpoint

    timeline = {
        "fps": 30,
        "width": 1920,
        "height": 1080,
        "duration_f": 120,
        "layers": [
            {"id": "a", "start_f": 0, "end_f": 60, "z": 0, "source": {"kind": "color", "color": "#101018"}},
            {"id": "b", "start_f": 30, "end_f": 120, "z": 1, "source": {"kind": "text", "text": "hello"}},
        ],
    }
    body = InterchangeBody(timeline=timeline)
    interchange_edl_endpoint(body)  # warm-up: pydantic builds and caches its validators

    tracemalloc.start()
    for _ in range(500):
        interchange_edl_endpoint(body)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_autosave_save_endpoint_caps_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import autosave as autosave_mod
    from vicp.server.web.editors import AutosaveBody, autosave_save_endpoint

    real = autosave_mod.Autosaver

    def isolated(directory: Path, keep: int = 10, interval_s: float = 60.0) -> autosave_mod.Autosaver:
        # The endpoint hardcodes /tmp/vicp-autosave; redirect it into this test's tmp_path.
        return real(tmp_path, keep=keep, interval_s=interval_s)

    monkeypatch.setattr(autosave_mod, "Autosaver", isolated)

    counts = [
        autosave_save_endpoint(AutosaveBody(payload={"n": i}, label=f"save-{i}", keep=5))["count"] for i in range(50)
    ]

    assert counts[-1] == 5
    assert max(counts) == 5
    assert len(list(tmp_path.glob("*.json"))) == 5
