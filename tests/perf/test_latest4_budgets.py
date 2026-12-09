"""Performance budgets for the newest modules, fourth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``Service.preview_frame``
with prefetch had no perf test of its own (``previewer`` is budgeted for prefetch and cache hits).
``film_html.film_to_timeline`` is budgeted for a plain document (``test_latest3_budgets.py``) but
not for caption-track import, which reads and parses a VTT file on every call.
``media.audio.atempo``, ``replay_run.frames_at``, ``editor_state.undo``/``redo`` and
``storyboard_diff.summarize`` had no perf test (``editor_state`` is covered for ``select``/``seek``,
``storyboard_diff`` for ``diff_storyboards``). ``plugin_runtime.registry_state`` was budgeted at
1000 calls (``test_final_budgets.py``) and ``caption_edit.merge`` inside the split/merge test
(``test_recent_budgets.py``); both are pinned again at the volumes requested here. Every API from
the candidate list exists, so nothing was dropped.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import FF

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


@pytest.mark.perf
def test_service_preview_with_prefetch_100_calls_budget(tmp_path: Path) -> None:
    from vicp.config import Settings
    from vicp.schemas import Timeline
    from vicp.service import Service

    settings = Settings(
        data_dir=tmp_path / "data",
        import_roots=[tmp_path],
        preview_prefetch=2,
        preview_buffer_frames=1,
    )
    service = Service(settings)
    try:
        session = service.create_session("preview")
        timeline = Timeline.model_validate(
            {
                "width": 64,
                "height": 36,
                "fps": 10,
                "duration_f": 30,
                "layers": [{"id": "t", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi"}}],
            }
        )
        service.save_timeline(session.id, "main", timeline)

        def work() -> None:
            for index in range(100):
                png = service.preview_frame(session.id, "main", index % 30, 32)
                assert png.startswith(b"\x89PNG")

        assert best_of(3, work) < 2.0
        assert service.preview_stats(session.id)["rendered"] > 0
    finally:
        asyncio.run(service.stop())


@pytest.mark.perf
def test_film_html_caption_import_100_calls_budget(tmp_path: Path) -> None:
    from vicp.core.film_html import film_to_timeline

    vtt = tmp_path / "subs.vtt"
    cues = "\n\n".join(
        f"00:00:{index + 1:02d}.000 --> 00:00:{index + 1:02d}.500\ncaption line {index}" for index in range(20)
    )
    vtt.write_text(f"WEBVTT\n\n{cues}\n", encoding="utf-8")
    document = (
        '<!doctype html><html><head><meta name="viewport" content="width=320,height=180"></head><body>\n'
        '<div class="stage" data-duration="30" data-fps="30">\n'
        '<section data-track="visual">\n'
        f'<video src="clip.mp4" data-at="0" data-end="10"><track kind="captions" src="{vtt}"></video>\n'
        "</section>\n</div></body></html>\n"
    )

    def work() -> None:
        for _ in range(100):
            timeline = film_to_timeline(document)
            assert len(timeline.layers) == 21  # one video clip plus one layer per VTT cue
            assert timeline.layers[1].source.kind == "text"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_media_audio_atempo_20_calls_budget() -> None:
    import numpy as np

    from vicp.media import audio

    samples = 48_000
    tone = audio.f32(np.stack([np.sin(np.arange(samples) / 10.0)] * 2, axis=1) * 0.5)

    def work() -> None:
        for _ in range(20):
            fast = audio.atempo(tone, 2.0, FF)
            assert fast.shape[1] == 2
            assert len(fast) == pytest.approx(samples / 2, rel=0.05)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_backlot_frames_at_5000_calls_budget() -> None:
    from vicp.core.replay_run import build_replay, frames_at

    run = build_replay(
        "perf",
        [
            {
                "timestamp_s": index * 0.5,
                "stage": f"stage-{index % 5}",
                "event": f"event-{index}",
                "payload": {"i": index},
            }
            for index in range(200)
        ],
    )

    def work() -> None:
        for index in range(5000):
            step = index % 240
            frames = frames_at(run, step * 0.5)
            assert len(frames) == min(200, step + 1)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_editor_state_undo_redo_chain_5000_calls_budget() -> None:
    from vicp.core.editor_state import new_state, push_undo, redo, undo

    state = new_state(300)
    for index in range(40):
        state = push_undo(state, f"edit-{index}")

    def work() -> None:
        current = state
        for _ in range(5000):
            current, undone = undo(current)
            assert undone is not None
            current, redone = redo(current)
            assert redone == undone
        assert current.undo_stack == state.undo_stack
        assert current.redo_stack == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_plugin_runtime_registry_state_2000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry, registry_state

    for index in range(3):
        folder = tmp_path / f"plugin-{index:02d}"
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
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 3

    def work() -> None:
        for _ in range(2000):
            state = registry_state(registry)
            assert state["summary"] == {"workbench": 3, "service": 3, "connector": 3}
            assert len(state["plugins"]) == 3

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_caption_edit_merge_2000_calls_budget() -> None:
    from vicp.core.caption_edit import merge
    from vicp.core.subtitle_sync import Cue

    cues: list[Cue] = []
    for index in range(100):
        base = 2.0 * index
        cues.append(Cue(base, base + 0.8, f"first half {index}"))
        cues.append(Cue(base + 0.9, base + 1.7, f"second half {index}"))

    def work() -> None:
        for _ in range(2000):
            merged = merge(cues, max_gap_s=0.2)  # pairs join at a 0.1 s gap; the 0.3 s gap between pairs holds
            assert len(merged) == 100
            assert merged[0].start_s == 0.0
            assert merged[-1].end_s == pytest.approx(199.7)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_storyboard_diff_summarize_5000_calls_budget() -> None:
    from vicp.core.storyboard_diff import diff_storyboards, summarize

    old = [{"id": f"scene-{index:03d}", "title": f"Scene {index}", "duration_s": 3.0} for index in range(100)]
    new = [dict(scene) for scene in old]
    for index in range(0, 100, 10):
        new[index]["title"] = f"Rewritten {index}"
    new = [scene for index, scene in enumerate(new) if index != 5]
    new.append({"id": "scene-extra", "title": "Extra", "duration_s": 2.0})
    diff = diff_storyboards(old, new)
    assert diff.added == ["scene-extra"] and diff.removed == ["scene-005"] and len(diff.changed) == 10

    def work() -> None:
        for _ in range(5000):
            assert summarize(diff) == "101 scenes: 1 added, 1 removed, 10 changed, 89 unchanged"

    assert best_of(3, work) < 1.0
