"""Memory smoke tests for the newest server-side modules: bounded state, no retained payloads.

Same style as ``test_memory_latest.py`` and ``test_server_memory.py``: a warm-up
call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.

Modules dropped from the candidate list because they are already covered:
``provider_client`` (``test_memory_newest.py``) and ``plugin_manifest``
(``test_memory_newest.py`` / ``test_memory_extra_modules.py``, including
``discover``). ``timeline_edit`` is only exercised by ``test_memory_modules.py``
for ``split``/``summary``, so its gain/speed/fade edits are covered here.
``version_diff`` joins the set because it shares version-history state with
``version_history`` and had no memory coverage either.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def test_project_scaffold_create_and_list_does_not_retain_trees(tmp_path: Path) -> None:
    from vicp.core.project_scaffold import ScaffoldedProject, create_project, list_projects

    root = tmp_path / "projects"
    create_project(root / "warmup")
    list_projects(root)  # warm-up: pipeline manifests, film.html helpers and library scan caches

    # Nothing at module level may keep a scaffold tree alive once the caller drops it.
    probe = create_project(root / "probe")
    assert isinstance(probe, ScaffoldedProject)
    project_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    rows: list[dict[str, object]] = []
    for i in range(200):
        created = create_project(root / f"project-{i:03d}")
        assert created.path.is_dir()
        rows = list_projects(root)
        assert len(rows) == i + 3
    _, peak = tracemalloc.get_traced_memory()
    del created, rows
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert project_ref() is None
    assert peak < 20 * MIB
    assert current < 20 * MIB


def test_routing_route_provider_does_not_grow_memory() -> None:
    from vicp.core.routing import route_provider

    route_provider("tts")  # warm-up: provider descriptors and scoring are imported lazily

    tracemalloc.start()
    for _ in range(2000):
        routed = route_provider("tts")
        assert routed["provider"]
        assert isinstance(routed["request_template"], dict)
    _, peak = tracemalloc.get_traced_memory()
    del routed
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_artifact_schema_validate_named_does_not_grow_memory() -> None:
    from vicp.core.artifact_schema import validate_named

    validate_named("script", {"lines": []})  # warm-up: SCHEMAS is built at import

    tracemalloc.start()
    for i in range(2000):
        assert validate_named("script", {"lines": [f"line-{i}"], "word_count": i}) == []
        assert validate_named("render_report", {"output": "out.mp4", "ok": True, "duration_s": float(i)}) == []
        assert validate_named("script", {"lines": "not-a-list"})
        assert validate_named("missing-schema", {})
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_version_history_merge3_does_not_grow_memory() -> None:
    from vicp.core.version_history import merge3

    base = {"title": "first", "nested": {"a": 1, "b": 2}, "tags": ["x"]}
    ours = {"title": "ours", "nested": {"a": 9, "b": 2}, "tags": ["x", "y"]}
    theirs = {"title": "first", "nested": {"a": 5, "b": 3}, "tags": ["z"]}
    merge3(base, ours, theirs)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        merged, conflicts = merge3(base, {**ours, "title": f"ours-{i}"}, theirs)
        assert merged["nested"] == {"a": 9, "b": 3}
        assert conflicts == ["conflict at 'nested.a': kept ours", "conflict at 'tags': kept ours"]
    _, peak = tracemalloc.get_traced_memory()
    del merged, conflicts
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_version_diff_does_not_grow_memory() -> None:
    from vicp.core.version_diff import diff_content, diff_versions, summarize

    old_files = [f"file-{i}.json" for i in range(20)]
    new_files = [f"file-{i}.json" for i in range(10, 30)]
    old_text = "\n".join(f"line-{i}" for i in range(50))
    new_text = "\n".join(f"line-{i}" for i in range(25, 75))
    summarize(diff_versions(old_files, new_files))  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        diff = diff_versions(old_files, new_files)
        lines = diff_content(old_text, new_text)
        text = summarize(diff)
        assert len(diff.added) == 10
        assert len(lines["added_lines"]) == 25
        assert text
    _, peak = tracemalloc.get_traced_memory()
    del diff, lines, text
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_timeline_edit_gain_speed_and_fades_do_not_grow_memory() -> None:
    from vicp.core.schemas import Layer, Timeline, VideoSource
    from vicp.core.timeline_edit import set_fades, set_source_gain, set_speed

    base = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[Layer(id="vid", start_f=0, end_f=60, source=VideoSource(asset="v.mp4"))],
    )
    set_source_gain(base, "vid", 1.5)  # warm-up: pydantic validators and motion mappings

    # Each edited timeline is a fresh copy; nothing may retain the previous one.
    probe = set_fades(set_speed(set_source_gain(base, "vid", 1.5), "vid", 2.0), "vid", 0.2, 0.3)
    probe_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        gained = set_source_gain(base, "vid", 0.5 + (i % 4) * 0.5)
        sped = set_speed(base, "vid", 0.5 + (i % 10) / 2)
        faded = set_fades(base, "vid", (i % 5) / 10, (i % 7) / 10)
        assert gained.layers[0].id == sped.layers[0].id == faded.layers[0].id == "vid"
    _, peak = tracemalloc.get_traced_memory()
    del gained, sped, faded
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert probe_ref() is None
    assert peak < 20 * MIB
    assert current < 20 * MIB
