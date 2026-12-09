"""Memory smoke tests for recently added modules: bounded state, no retained payloads.

Same style as ``test_memory_final2.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

Modules already covered by another ``test_memory*.py`` (``caption_edit``,
``storyboard_diff``, ``plugin_manifest``, ``editor_state``, ``subtitle_sync`` and
``film_html``) are not repeated here. This file covers ``frame_inspect``
(``every_times`` + ``inspect_frame_gaps``), the ``media.fx`` effect registry
(``parse`` + ``describe``), ``video_spec`` (``validate`` + ``to_dict`` +
``frame_context``), ``project_scan`` (``scan_project`` + ``summary``),
``loose_context`` (``normalize`` + ``to_dict``), ``ink_theater`` (``wobble`` +
``plan_scene`` + ``plan_mocap``), ``per_action_approval`` (``decide`` +
``validate_threshold``) and ``replay_run`` (``build_replay`` + ``frames_at``).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def _frame(elements: int = 3) -> dict[str, object]:
    """One clean frame description: text elements fully inside a 100x50 canvas."""
    return {
        "size": (100, 50),
        "elements": [
            {"tag": "text", "attrs": {}, "text": f"line {index}", "x": 10.0 + index, "y": 10.0, "w": 20.0, "h": 10.0}
            for index in range(elements)
        ],
        "fonts": [],
        "media": [],
    }


def _write_project_tree(root: Path) -> None:
    """Write 16 files (video and JSON) under three folders of ``root``."""
    for index in range(8):
        folder = root / f"assets-{index % 3}"
        folder.mkdir(exist_ok=True)
        (folder / f"clip-{index}.mp4").write_bytes(b"\x00" * (index + 1))
        (folder / f"note-{index}.json").write_text("{}", encoding="utf-8")


def test_frame_inspect_planning_and_gaps_do_not_grow_memory() -> None:
    from vicp.core.frame_inspect import every_times, inspect_frame_gaps

    frame = _frame()
    assert inspect_frame_gaps(frame) == []  # warm-up: font index and resource paths
    assert every_times(120.0, 0.25, 100) == [round(index * 0.25, 9) for index in range(100)]

    # Nothing at module level may keep an InspectIssue alive once the caller drops it.
    probe = inspect_frame_gaps({"elements": []})[0]
    issue_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        times = every_times(120.0, 0.25, 100)
        assert len(times) == 100 and times[1] == 0.25
        issues = inspect_frame_gaps(frame)
        assert issues == []
    _, peak = tracemalloc.get_traced_memory()
    del times, issues
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert issue_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_effect_registry_parse_and_describe_do_not_grow_memory() -> None:
    from vicp.core.media.fx import EFFECTS

    entry, params = EFFECTS.parse("brightness", {"amount": 1.5})  # warm-up: schemas and pydantic caches
    assert entry.name == "brightness" and params.model_dump() == {"amount": 1.5}
    assert len(EFFECTS.describe()) == len(EFFECTS.entries)

    # Nothing at module level may keep a validated parameter model alive once dropped.
    _, probe = EFFECTS.parse("brightness", {})
    params_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        entry, params = EFFECTS.parse("brightness", {"amount": 1.0 + index % 5})
        assert entry.engine == "numpy" and params.model_dump()["amount"] >= 1.0
        if index % 10 == 0:
            assert len(EFFECTS.describe()) == len(EFFECTS.entries)
    _, peak = tracemalloc.get_traced_memory()
    del entry, params
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert params_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_video_spec_context_and_validation_do_not_grow_memory() -> None:
    from vicp.core.video_spec import VideoSpec, frame_context, reverse_range, to_dict, validate

    spec = VideoSpec(fps=30.0, width=1920, height=1080, background="#000000", duration_s=2.0, audio_path=None)
    assert validate(spec) == []  # warm-up: hex color check and dataclass construction
    assert frame_context(spec, 7).seconds == 7 / 30

    # Nothing at module level may keep a FrameContext alive once the caller drops it.
    probe = frame_context(spec, 3)
    context_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        context = frame_context(spec, index % 60)
        assert context.index == index % 60
        assert validate(spec) == []
        assert to_dict(spec)["fps"] == 30.0
        assert reverse_range(0, 5) == [4, 3, 2, 1, 0]
    _, peak = tracemalloc.get_traced_memory()
    del context
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert context_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_project_scan_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.project_scan import scan_project, summary

    _write_project_tree(tmp_path)
    inventory = scan_project(tmp_path)  # warm-up: os.walk and stat
    assert len(inventory.files) == 16

    # Nothing at module level may keep a scanned inventory alive once the caller drops it.
    probe = scan_project(tmp_path)
    inventory_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(200):
        inventory = scan_project(tmp_path)
        assert summary(inventory)["total_files"] == 16
    _, peak = tracemalloc.get_traced_memory()
    del inventory
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert inventory_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_loose_context_normalize_does_not_grow_memory() -> None:
    from vicp.core.loose_context import normalize, to_dict

    context = normalize("Pixar-style animated short trailer")  # warm-up: regex and expansions
    assert context.intent == "short-form" and context.style == "3d-cartoon"

    # Nothing at module level may keep a normalized context alive once the caller drops it.
    probe = normalize("anime explainer")
    context_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        context = normalize("documentary style cinematic music video")
        assert context.style == "documentary"
        assert to_dict(context)["intent"] == "music-video"
    _, peak = tracemalloc.get_traced_memory()
    del context
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert context_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_ink_theater_planning_does_not_grow_memory() -> None:
    from vicp.core.ink_theater import InkStroke, plan_mocap, plan_scene, wobble

    points = [(float(index), float(index * 2)) for index in range(20)]
    strokes = [InkStroke(points=points, width=2.0, jitter=1.0)]
    assert len(wobble(points, seed=3)) == 20  # warm-up: LCG state

    # Nothing at module level may keep a planned scene alive once the caller drops it.
    probe = plan_scene(strokes, 2.5, puppet="hero")
    scene_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        jittered = wobble(points, seed=index, amplitude=1.5)
        scene = plan_scene(strokes, 2.5, puppet="hero")
        mocap = plan_mocap("hero", ["hip", "hip", "spine"], fps=30)
        assert len(jittered) == 20
        assert scene.duration_s == 2.5 and mocap.joint_map == {"hip": "hip", "spine": "spine"}
    _, peak = tracemalloc.get_traced_memory()
    del jittered, scene, mocap
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert scene_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_per_action_approval_decide_does_not_grow_memory() -> None:
    from vicp.core.per_action_approval import ApprovalThreshold, decide, validate_threshold

    threshold = ApprovalThreshold(threshold_usd=1.0, require_approval_above=True)
    assert decide(2.0, threshold) == (False, "approval required: cost exceeds threshold")
    assert validate_threshold(threshold) == []

    tracemalloc.start()
    for _ in range(2000):
        allowed, reason = decide(2.0, threshold)
        assert not allowed and reason
        allowed, reason = decide(2.0, threshold, approved=True)
        assert allowed and reason == "approved"
        assert validate_threshold(threshold) == []
    _, peak = tracemalloc.get_traced_memory()
    del allowed, reason
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_replay_run_build_does_not_grow_memory() -> None:
    from vicp.core.replay_run import build_replay, frames_at

    events = [
        {"ts": index * 0.5, "stage": "render", "event": "frame", "payload": {"index": index}} for index in range(20)
    ]
    run = build_replay("demo", events)  # warm-up: alias tables
    assert len(run.frames) == 20

    # Nothing at module level may keep a built run alive once the caller drops it.
    probe = build_replay("demo", events)
    run_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        run = build_replay("demo", events)
        assert len(frames_at(run, 4.5)) == 10
    _, peak = tracemalloc.get_traced_memory()
    del run
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert run_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
