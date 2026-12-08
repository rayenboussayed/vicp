"""Memory smoke tests for the final modules: bounded state, no retained payloads.

Same style as ``test_memory_final.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

The remaining candidates all had memory coverage written for other modules only, never
for these call shapes: ``provider_engine.generate`` dry runs, ``plugin_runtime``
``registry_state`` snapshots, ``reframe.face_centered_plan``, ``stock_fetch.search_all``
with the live gate off, ``interchange.from_fcpxml`` imports and ``subtitle_sync.parse_vtt``.
"""

from __future__ import annotations

import gc
import json
import tracemalloc
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024

PLUGIN_ENTRY = """\
def run(params):
    return {"params": params, "ok": True}
"""

VTT_SAMPLE = """WEBVTT

00:00:01.000 --> 00:00:03.500
Hello there

00:00:04.000 --> 00:00:06.000
second line
"""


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


def test_provider_engine_dry_runs_do_not_grow_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.provider_engine import generate

    _clear_provider_keys(monkeypatch)
    result = generate("tts", {"text": "hello"})  # warm-up: routing, adapters and request templates
    assert result.ok and result.dry_run

    # Nothing at module level may keep a result alive once the caller drops it.
    probe = generate("tts", {"text": "probe"})
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        result = generate("tts", {"text": f"hello {index}"})
        assert result.ok and result.dry_run
        assert result.meta["request"]["path"] == "/v1/text-to-speech"
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_plugin_runtime_registry_state_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry, registry_state

    _write_plugin_tree(tmp_path, 10)
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 10  # warm-up: manifest parsing and entry registration
    assert registry_state(registry)["summary"] == {"workbench": 10, "service": 10, "connector": 10}

    # registry_state returns plain dicts (not weakref-able); the registry itself is meant to keep
    # its plugins, so only unbounded growth of the snapshots is checked here.
    tracemalloc.start()
    for _ in range(2000):
        state = registry_state(registry)
        assert len(state["plugins"]) == 10
        assert state["summary"]["workbench"] == 10
    _, peak = tracemalloc.get_traced_memory()
    del state
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_reframe_face_centered_plan_does_not_grow_memory() -> None:
    from vicp.core.face_tracking import Box
    from vicp.core.reframe import face_centered_plan

    detections = [[Box(200.0 + 8 * index, 100.0, 160.0, 160.0)] for index in range(100)]
    plan = face_centered_plan(detections, 1920, 1080, 1080, 1920)  # warm-up: track association and smoothing
    assert len(plan["frames"]) == 100

    # The plan is a plain dict (not weakref-able); only unbounded growth is checked.
    tracemalloc.start()
    for _ in range(500):
        plan = face_centered_plan(detections, 1920, 1080, 1080, 1920)
        assert len(plan["frames"]) == 100
    _, peak = tracemalloc.get_traced_memory()
    del plan
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_stock_fetch_search_all_offline_does_not_grow_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.stock_fetch import search_all

    monkeypatch.delenv("VICP_STOCK_LIVE", raising=False)
    assert search_all("nebula") == []  # warm-up: URL building for every archive

    tracemalloc.start()
    for _ in range(2000):
        hits = search_all("nebula")
        assert hits == []
    _, peak = tracemalloc.get_traced_memory()
    del hits
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_interchange_import_does_not_grow_memory() -> None:
    from vicp.core.interchange import from_fcpxml

    document = _fcpxml_doc(3)
    timeline = from_fcpxml(document)  # warm-up: ElementTree and the schemas' validators
    assert len(timeline.layers) == 3

    # Nothing at module level may keep a parsed Timeline alive once the caller drops it.
    probe = from_fcpxml(document)
    timeline_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(1000):
        timeline = from_fcpxml(document)
        assert len(timeline.layers) == 3
        assert timeline.duration_f == 90
    _, peak = tracemalloc.get_traced_memory()
    del timeline
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert timeline_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_subtitle_sync_parse_vtt_does_not_grow_memory() -> None:
    from vicp.core.subtitle_sync import parse_vtt

    cues = parse_vtt(VTT_SAMPLE)  # warm-up: timestamp regex and block splitting
    assert [cue.text for cue in cues] == ["Hello there", "second line"]

    # Nothing at module level may keep a parsed Cue alive once the caller drops it.
    probe = parse_vtt(VTT_SAMPLE)
    cue_ref = weakref.ref(probe[0])
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        cues = parse_vtt(VTT_SAMPLE)
        assert len(cues) == 2
        assert cues[0].start_s == 1.0 and cues[1].end_s == 6.0
    _, peak = tracemalloc.get_traced_memory()
    del cues
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert cue_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
