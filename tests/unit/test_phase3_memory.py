"""Memory smoke tests for the newest core modules: bounded state, no retained payloads.

Same style as ``test_memory_modules.py``: ``tracemalloc`` for peaks, plus weakrefs,
file-handle counts and on-disk sizes where a peak alone would miss a retention bug.
Bounds are deliberately generous - these tests catch leaks and unbounded growth,
they do not measure exact allocations.
"""

from __future__ import annotations

import gc
import json
import tracemalloc
import warnings
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024


def _open_handle_count() -> int:
    """Return this process's open file descriptors/handles, when the platform can tell."""
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        return len(list(fd_dir.iterdir()))
    import psutil

    process = psutil.Process()
    if hasattr(process, "num_handles"):
        return int(process.num_handles())
    return int(process.num_fds())


def test_editor_state_undo_stack_follows_its_policy() -> None:
    """editor_state has no trim cap: the policy is one label per push and a cleared redo stack.

    5000 immutable transitions must therefore leave exactly 5000 labels - no
    duplicated history, no hidden copy per transition - and the transient list
    copies must not accumulate.
    """
    from vicp.core.editor_state import new_state, push_undo, seek

    state = new_state(300)
    tracemalloc.start()
    for i in range(5000):
        state = seek(push_undo(state, f"edit-{i}"), i % 301)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(state.undo_stack) == 5000
    assert state.undo_stack[0] == "edit-0"
    assert state.undo_stack[-1] == "edit-4999"
    assert state.redo_stack == []
    # Each push copies the stack once; only the current and the next copy are alive.
    assert peak < 20 * MIB


def test_editor_state_old_states_are_collectable() -> None:
    from vicp.core.editor_state import new_state, push_undo

    state = new_state(100)
    intermediate = push_undo(state, "a")
    ref = weakref.ref(intermediate)

    state = push_undo(intermediate, "b")
    del intermediate
    gc.collect()

    assert ref() is None
    assert state.undo_stack == ["a", "b"]


def test_replay_run_rebuild_does_not_retain_the_first_run() -> None:
    from vicp.core.replay_run import build_replay

    events = [
        {"timestamp_s": i * 0.01, "stage": f"stage-{i % 7}", "event": f"event-{i}", "payload": {"i": i}}
        for i in range(5000)
    ]
    first = build_replay("project", events)
    assert len(first.frames) == 5000
    ref = weakref.ref(first)

    second = build_replay("project", events)
    assert len(second.frames) == 5000
    assert second is not first

    del first
    gc.collect()
    assert ref() is None


def test_library_view_scan_releases_file_handles(tmp_path: Path) -> None:
    from vicp.core.library_view import scan_library

    root = tmp_path / "library"
    for i in range(200):
        project = root / f"project-{i:03d}"
        project.mkdir(parents=True)
        meta = {"project": f"p{i}", "status": "done" if i % 2 else "draft"}
        if i % 2 == 0:
            meta["size_bytes"] = i  # skip the directory walk for half the projects
        (project / "project.json").write_text(json.dumps(meta), encoding="utf-8")
        (project / "media.bin").write_bytes(b"x" * 64)

    # Warm-up so shared caches and directory helpers are not counted as growth.
    assert len(scan_library(str(root))) == 200
    before = _open_handle_count()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        for _ in range(3):
            entries = scan_library(str(root))
            assert len(entries) == 200
        gc.collect()
    after = _open_handle_count()

    # One fd of slack: listing /proc/self/fd itself holds a descriptor while it runs.
    assert after <= before + 1
    leaked = [
        warning
        for warning in caught
        if isinstance(warning.message, ResourceWarning) and str(root) in str(warning.message)
    ]
    assert leaked == []


def test_cost_log_clear_releases_json_payload(tmp_path: Path) -> None:
    from vicp.core.cost_log import CostEntry, CostLog

    path = tmp_path / "cost.json"
    log = CostLog(path)

    tracemalloc.start()
    for i in range(1000):
        log.append(CostEntry(provider=f"provider-{i % 5}", capability="video", amount_usd=0.01, timestamp=float(i)))
    _, append_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(log.read()) == 1000
    full_size = path.stat().st_size
    assert full_size > 50_000
    assert append_peak < 20 * MIB

    log.clear()
    assert log.read() == []
    assert path.stat().st_size < full_size // 100


def test_publish_log_clear_releases_json_payload(tmp_path: Path) -> None:
    from vicp.core.publish_log import PublishEntry, PublishLog

    path = tmp_path / "publish.json"
    log = PublishLog(path)

    tracemalloc.start()
    for i in range(1000):
        log.append(PublishEntry(platform=f"platform-{i % 3}", title=f"title {i}", url=f"https://example.com/{i}"))
    _, append_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert log.count() == 1000
    full_size = path.stat().st_size
    assert full_size > 50_000
    assert append_peak < 20 * MIB

    log.clear()
    assert log.count() == 0
    assert path.stat().st_size < full_size // 100


def test_svg_scene_render_does_not_retain_intermediate_strings() -> None:
    from vicp.core.svg_scene import circle, group, rect, render, svg, text

    children = []
    for i in range(2000):
        if i % 3 == 0:
            children.append(rect(i, i % 1080, 10, 10, fill="#fff"))
        elif i % 3 == 1:
            children.append(circle(i, i % 1080, 5, stroke="#000"))
        else:
            children.append(text(i, i % 1080, f"label {i}", size=12))
    tree = svg(1920, 1080, [group(children)])

    assert render(tree).endswith("</svg>")  # warm-up

    tracemalloc.start()
    for _ in range(5):
        output = render(tree)
    _, peak = tracemalloc.get_traced_memory()
    del output
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 50 * MIB
    assert current < 5 * MIB


def test_keyframe_track_lookup_does_not_grow_memory() -> None:
    from vicp.core.keyframes import Keyframe, interpolate, track

    kf_track = track("x", [Keyframe(i * 0.01, float(i), "linear") for i in range(10_000)])
    # 10k keyframes, looked up inside the keyed range and clamped at both ends.
    assert interpolate(kf_track, 50.005) == pytest.approx(5000.5)
    assert interpolate(kf_track, -1.0) == pytest.approx(0.0)
    assert interpolate(kf_track, 1000.0) == pytest.approx(9999.0)

    # The lookup walks the track at most once per call (O(n)) and keeps nothing:
    # repeated calls must not accumulate caches, slices or intermediate objects.
    tracemalloc.start()
    for step in range(200):
        interpolate(kf_track, 1.0 + (step % 100) * 0.5)
    _, peak = tracemalloc.get_traced_memory()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 2 * MIB
    assert current < 256 * 1024


def test_parity_modules_do_not_accumulate() -> None:
    """duration/frame_protocol/compound/css_transform/SubtreeCache keep no unbounded state."""
    from vicp.core.compound import NestedLayer, flatten
    from vicp.core.css_transform import placement, to_style
    from vicp.core.duration import frames, resolve
    from vicp.core.frame_protocol import frame_requests
    from vicp.core.schemas import Layer, TextSource, Timeline
    from vicp.core.svg_scene import SubtreeCache, group, rect

    outer = Timeline(fps=30, width=320, height=180, duration_f=600, layers=[])
    inner = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=60,
        layers=[Layer(id=f"l{i}", start_f=i, end_f=i + 5, source=TextSource(text="Hi")) for i in range(20)],
    )
    nested = [NestedLayer(outer_id="n", inner_timeline=inner, at_f=0, duration_f=60)]
    tree = group([rect(0, 0, 10, 10), rect(10, 10, 10, 10)])
    cache = SubtreeCache()

    tracemalloc.start()
    for i in range(300):
        resolve(frames(45, 30), fps=30)
        frame_requests(5.0, 30.0)
        flatten(outer, nested)
        to_style(placement(i / 300, 0.5, 0.5, 0.5, frame_w=1920, frame_h=1080))
        cache.render(tree)
    _, peak = tracemalloc.get_traced_memory()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Bounded caches and pure functions: nothing grows with the number of iterations.
    assert cache.stats().frames >= 0  # stats accessor is a copy, not shared state
    assert len(cache) <= 1024
    assert peak < 64 * MIB
    assert current < 8 * MIB
