"""Memory smoke tests for currently uncovered modules: bounded state, no retained payloads.

Same style as ``test_memory_latest_modules.py`` and ``test_memory_server_latest.py``: a
warm-up call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.

Modules dropped from the candidate list: ``transform_anim`` and ``timeline_waveform``
do not exist in the codebase, and ``editor_commands`` registry validation plus
``proxy_media`` planning are already covered by ``test_memory_extra_modules.py``.
``plugin_runtime`` is the ``vicp.core.plugins`` loader. ``interchange`` joins because
the existing test covers export only (``to_edl``/``to_fcpxml``), and
``enhance.plan_matting``, ``pose_library``, ``tool_registry``, ``atlas_gateway`` and
``beats`` join because they had no memory coverage either.
"""

from __future__ import annotations

import gc
import json
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def test_plugin_loader_loads_do_not_retain_manifests(tmp_path: Path) -> None:
    from vicp.core.plugins import discover_plugins, load_plugin

    root = tmp_path / "plugins"
    for i in range(8):
        folder = root / f"plugin-{i:02d}"
        folder.mkdir(parents=True)
        (folder / "plugin.json").write_text(
            json.dumps(
                {
                    "name": f"plugin-{i}",
                    "version": "1.0.0",
                    "requires": ["base"],
                    "provides": [f"cap-{i}"],
                    "permissions": ["read"],
                    "entry": "main.py",
                    "unknown": "stripped",
                }
            ),
            encoding="utf-8",
        )
    (root / "no-manifest").mkdir()
    (root / "stray.txt").write_text("not a plugin", encoding="utf-8")
    assert len(discover_plugins(root)) == 8  # warm-up: json decoding and Path handling

    # Nothing at module level may keep a manifest alive once the caller drops it.
    probe = load_plugin(root / "plugin-00")
    assert probe is not None
    manifest_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(200):
        loaded = load_plugin(root / f"plugin-{i % 8:02d}")
        assert loaded is not None
        assert loaded.name == f"plugin-{i % 8}"
    _, peak = tracemalloc.get_traced_memory()
    del loaded
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert manifest_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_matting_plan_does_not_grow_memory() -> None:
    from vicp.core.enhance import MattingQuality, plan_matting

    qualities = tuple(MattingQuality)
    plan_matting()  # warm-up: the mapping and enum construction

    tracemalloc.start()
    for i in range(2000):
        planned = plan_matting(qualities[i % len(qualities)])
        assert planned["model"] in {"u2netp", "u2net", "isnet"}
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_interchange_import_roundtrip_does_not_grow_memory() -> None:
    from vicp.core.interchange import from_edl, from_fcpxml, to_edl, to_fcpxml
    from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

    timeline = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=120,
        layers=[
            Layer(id="vid", start_f=0, end_f=60, source=VideoSource(asset="v.mp4", start_s=1.0)),
            Layer(id="img", start_f=30, end_f=90, source=ImageSource(asset="i.png")),
            Layer(id="txt", start_f=60, end_f=120, source=TextSource(text="Hello & <world>")),
        ],
    )
    # Warm-up: timecode parsing, ElementTree and the schemas' validators.
    assert len(from_edl(to_edl(timeline)).layers) == 3
    assert len(from_fcpxml(to_fcpxml(timeline)).layers) == 3

    tracemalloc.start()
    for _ in range(1000):
        parsed_edl = from_edl(to_edl(timeline))
        parsed_fcpxml = from_fcpxml(to_fcpxml(timeline))
        assert len(parsed_edl.layers) == 3
        assert len(parsed_fcpxml.layers) == 3
    _, peak = tracemalloc.get_traced_memory()
    del parsed_edl, parsed_fcpxml
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 10 * MIB


def test_pose_library_roundtrip_does_not_grow_memory() -> None:
    from vicp.core.pose_library import Pose, PoseLibrary, from_dict, get_pose, to_dict, validate

    library = PoseLibrary(
        character_id="hero",
        poses=[Pose(f"pose-{i}", {"head": (i, i + 1.0), "hand": (0.5, 0.25)}, expression="smile") for i in range(10)],
    )
    payload = to_dict(library)
    assert validate(library) == []  # warm-up

    # Nothing at module level may keep a deserialized library alive.
    probe = from_dict(payload)
    library_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        assert validate(library) == []
        data = to_dict(library)
        restored = from_dict(data)
        assert get_pose(restored, "pose-3") is not None
    _, peak = tracemalloc.get_traced_memory()
    del data, restored
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert library_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_tool_registry_register_and_lookup_does_not_grow_memory() -> None:
    from vicp.core.tool_registry import ToolRegistry, ToolSpec

    def cycle(i: int) -> dict[str, object]:
        registry = ToolRegistry()
        for j in range(5):
            registry.register(
                ToolSpec(
                    f"tool-{j}",
                    capabilities={f"cap-{j % 3}"},
                    available=bool(j % 2),
                    fallback=f"tool-{(j + 1) % 5}",
                )
            )
        assert registry.get("tool-0") is not None
        registry.get_by_capability(f"cap-{i % 3}")
        registry.get_available()
        registry.find_fallback("tool-1")
        return registry.as_dict()

    cycle(0)  # warm-up
    # Nothing at module level may keep a registry alive once the caller drops it.
    probe = ToolRegistry()
    registry_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        snapshot = cycle(i)
        assert "tool-0" in snapshot
    _, peak = tracemalloc.get_traced_memory()
    del snapshot
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert registry_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_atlas_gateway_lookup_does_not_grow_memory() -> None:
    from vicp.core.atlas_gateway import atlas_gateway, cheapest, find_route, routes_for, validate_gateway

    gateway = atlas_gateway()
    # Warm-up: the catalog is built per call, lookups are plain scans.
    assert find_route(gateway, "seedance-2.0") is not None
    assert routes_for(gateway, "video")
    assert cheapest(gateway, "video") is not None
    assert validate_gateway(gateway) == []

    # Nothing at module level may keep a gateway alive once the caller drops it.
    probe = atlas_gateway()
    gateway_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        assert find_route(gateway, "kling-2.6") is not None
        assert routes_for(gateway, "tts")
        route = cheapest(gateway, ("video", "image", "tts")[i % 3])
        assert route is not None
        assert validate_gateway(gateway) == []
    _, peak = tracemalloc.get_traced_memory()
    del route
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert gateway_ref() is None
    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_beats_nearest_beat_does_not_grow_memory() -> None:
    from vicp.core.beats import nearest_beat

    grid = [round(i * 0.5, 3) for i in range(120)]
    nearest_beat(grid, 3.3)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        assert nearest_beat(grid, (i % 600) / 10) in grid
        assert nearest_beat([], float(i)) == float(i)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB
