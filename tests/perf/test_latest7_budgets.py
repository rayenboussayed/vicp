"""Performance budgets for the newest modules, seventh round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): none of
``agent_skills.resolve_requirements``, ``job_events.JobEventLog`` (append/read),
``canvas_editor.board_to_timeline``, ``color_scopes.apply_wheels``,
``playback.ClipTransform.from_source`` or ``plugin_runtime.describe_services`` had a perf test
(``plugin_runtime`` is covered for load/registry_state/service_status/summary via
``test_latest5_budgets.py``). ``editor_commands.validate_registry`` is already budgeted at 5000
calls in ``test_latest6_budgets.py`` and is pinned again here at the requested volume. There is no
``makefile`` module to budget: the Makefile is a data file that ``tests/unit/test_makefile.py``
reads as text, so nothing was added for it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

PLUGIN_ENTRY = """\
def run(params):
    return params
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
def test_agent_skills_resolve_requirements_200_skills_100_calls_budget() -> None:
    from vicp.core.agent_skills import AgentSkill, resolve_requirements

    # 4 providers x 50 skills, each skill requiring the two before it: 200 nodes, 392 edges.
    skills: dict[tuple[str, str], AgentSkill] = {}
    for provider_index in range(4):
        provider = f"provider-{provider_index}"
        for index in range(50):
            name = f"skill-{index:02d}"
            skills[(provider, name)] = AgentSkill(
                name=name,
                provider=provider,
                description=f"demo skill {index}",
                path=f"/skills/{provider}/{name}.md",
                requires=[f"skill-{earlier:02d}" for earlier in range(max(0, index - 2), index)],
            )

    def work() -> None:
        for _ in range(100):
            ordered, errors = resolve_requirements(skills)
            assert errors == []
            assert len(ordered) == 200
            assert ordered[0].name == "skill-00"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_job_events_append_read_2000_events_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from vicp.core.job_events import JobEventLog, event

    # fsync is the OS durability cost (tens of ms on a disk-backed FS, microseconds on tmpfs),
    # not the log's own work: the budget guards JSON encoding, the atomic O_APPEND write and the
    # tolerant read/parse path, so the sync is neutralised here.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    log = JobEventLog(tmp_path / "events" / "job.jsonl")
    events = [
        event("job-1", "progress", progress=(index % 100) / 100.0, message=f"step {index}", at=float(index))
        for index in range(200)
    ]

    def work() -> None:
        log.path.unlink(missing_ok=True)
        for iteration in range(1, 11):
            for item in events:  # 200 appends a round: 2000 in total
                log.append(item)
            batch = log.read(limit=2000)
            assert len(batch) == 200 * iteration
            assert batch[-1].message == "step 199"
            assert batch[0].kind == "progress"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_canvas_editor_board_to_timeline_50_nodes_100_calls_budget() -> None:
    from vicp.server.web.canvas_editor import board_to_timeline

    kinds = ("note", "text", "image", "clip", "voice", "number", "data")
    nodes = [
        {
            "id": f"node-{index}",
            "kind": kinds[index % len(kinds)],
            "x": (index * 37) % 1920,
            "y": (index * 53) % 1080,
            "text": f"node {index}",
            "start": index * 30,
            "end": index * 30 + 30,
            "asset": f"media-{index}.mp4",
        }
        for index in range(50)
    ]
    wires = [{"source": f"node-{index}", "target": f"node-{index + 1}"} for index in range(0, 49, 2)]

    def work() -> None:
        for _ in range(100):
            timeline = board_to_timeline(nodes, wires)
            assert len(timeline.layers) == 50

    assert best_of(3, work) < 1.0
    timeline = board_to_timeline(nodes, wires)
    assert timeline.duration_f == 49 * 30 + 30
    assert timeline.layers[0].enter is None and timeline.layers[1].enter is not None


@pytest.mark.perf
def test_color_scopes_apply_wheels_256x256_100_calls_budget() -> None:
    import numpy as np
    from PIL import Image

    from vicp.core.color_scopes import ColorWheel, apply_wheels

    ramp = np.linspace(0, 255, 256, dtype=np.uint8)
    pixels = np.stack(
        [np.tile(ramp, (256, 1)), np.tile(ramp[:, None], (1, 256)), np.full((256, 256), 128, np.uint8)], axis=-1
    )
    image = Image.fromarray(pixels)
    lift = ColorWheel(hue=30.0, saturation=0.4, lift=0.1)
    gamma = ColorWheel(hue=140.0, saturation=0.3, lift=-0.05)
    gain = ColorWheel(hue=260.0, saturation=0.5, lift=0.08)

    def work() -> None:
        for _ in range(100):
            graded = apply_wheels(image, lift, gamma, gain)
            assert graded.size == (256, 256)
            assert graded.mode == "RGB"

    assert best_of(3, work) < 2.0
    neutral = apply_wheels(image, ColorWheel(), ColorWheel(), ColorWheel())
    assert neutral.tobytes() == image.tobytes()


@pytest.mark.perf
def test_playback_clip_transform_from_source_5000_calls_budget() -> None:
    from vicp.core.playback import ClipTransform
    from vicp.core.schemas import VideoSource

    source = VideoSource.model_validate({"asset": "clip.mp4", "speed": 2.5, "reverse": True, "volume_db": -3.0})

    def work() -> None:
        for _ in range(5000):
            view = ClipTransform.from_source(source)
            assert view.source is source  # wrapped, never copied
            assert view.speed == 2.5 and view.reverse is True

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_plugin_runtime_describe_services_2000_calls_budget(tmp_path: Path) -> None:
    import json

    from vicp.core.plugin_runtime import PluginRegistry

    for index in range(3):
        folder = tmp_path / f"plugin-{index:02d}"
        folder.mkdir()
        manifest: dict[str, object] = {
            "name": f"plugin-{index:02d}",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "services": [
                {
                    "name": f"tts-{index}",
                    "api_key_env": "TTS_KEY",
                    "models": "m1, m2",
                    "base_url": "https://api.example.com",
                },
                {"name": f"stt-{index}"},
            ],
        }
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "main.py").write_text(PLUGIN_ENTRY, encoding="utf-8")
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 3

    def work() -> None:
        for _ in range(2000):
            services = registry.describe_services()
            assert len(services) == 6
            assert services[0].plugin == "plugin-00" and services[0].models == ["m1", "m2"]
            assert services[1].name == "stt-0" and services[1].api_key_env is None

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_editor_commands_validate_registry_5000_calls_budget() -> None:
    from vicp.core.editor_commands import COMMANDS, validate_registry

    def work() -> None:
        for _ in range(5000):
            assert validate_registry() == []

    assert best_of(3, work) < 1.0
    assert len(COMMANDS) >= 12
