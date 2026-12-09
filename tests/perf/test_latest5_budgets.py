"""Performance budgets for the newest modules, fifth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``Service.preview_frame``
through the previewer is budgeted at 100 calls (``test_latest4_budgets.py``) and is pinned again
here at the requested 50; the film CSS rule parser had no perf test; ``metadata.build_metadata``,
``chapters.youtube_timestamps`` and ``thumbnails.plan_thumbnail`` are budgeted inside mixed tests
(``test_deep_budgets.py``) and are pinned again at the requested volumes;
``mcp_client.config_from_descriptor`` (the validating constructor of ``ConnectorConfig``),
``editor_state.to_dict``/``from_dict`` and ``PluginRegistry.loaded`` had no perf test
(``editor_state`` is covered for select/seek/undo/redo, ``plugin_runtime`` for
load/registry_state/service_status/summary).

There is no ``player`` module in this repository: the Screening page's preview player calls
``Service.preview_frame`` through the web ``/preview/frame`` route, and ``preview_frame`` through the
session's :class:`~vicp.core.previewer.Previewer` is the path that player drives, so that is the path
budgeted. ``film_html.parse_css_rules`` is the film CSS rule parser (the ``<style>`` subset the film
importer interprets) and is budgeted at the requested 500 calls.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

FILM_CSS = """\
/* film stylesheet: a mix of supported and unsupported rules */
.clip { left: 0; top: 0; width: 640px; height: 360px; }
#hero, video.clip {
  left: 12.5px;
  transform: translate(4px, 8px) rotate(5deg) scale(1.5);
  opacity: 0.8 !important;
  color: red;
}
.text { display: none; }
section .clip { left: 99px; }
@media (max-width: 600px) { .clip { left: 1px; } }
.empty { color: red; }
"""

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
def test_service_preview_frame_player_path_50_calls_budget(tmp_path: Path) -> None:
    from vicp.config import Settings
    from vicp.schemas import Timeline
    from vicp.service import Service

    # Prefetch and a compositor buffer are the settings an interactive player runs with.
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
            for index in range(50):
                png = service.preview_frame(session.id, "main", index % 30, 32)
                assert png.startswith(b"\x89PNG")

        assert best_of(3, work) < 2.0
        assert service.preview_stats(session.id)["rendered"] > 0
    finally:
        asyncio.run(service.stop())


@pytest.mark.perf
def test_film_css_rule_parsing_500_calls_budget() -> None:
    from vicp.core.film_html import parse_css_rules

    def work() -> None:
        for _ in range(500):
            rules = parse_css_rules(FILM_CSS)
            assert [rule.selector for rule in rules] == [".clip", "#hero", "video.clip", ".text"]
            assert rules[0].properties == {"left": "0", "top": "0", "width": "640px", "height": "360px"}
            assert rules[1].specificity == (1, 0, 0)
            assert rules[2].specificity == (0, 1, 1)
            assert rules[2].properties["opacity"] == "0.8"
            assert rules[3].properties == {"display": "none"}

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_metadata_build_metadata_2000_calls_budget() -> None:
    from vicp.core.metadata import build_metadata

    topic = "How a tiny rendering engine keeps every frame deterministic"
    summary = (
        "A deterministic renderer treats each frame as a pure function of time. "
        "It caches fonts, measures text once and reuses the same timeline math for previews and exports."
    )

    def work() -> None:
        for _ in range(2000):
            meta = build_metadata(topic, summary, platform="youtube", max_tags=6)
            assert meta.title.startswith("How a tiny rendering engine")
            assert meta.description.startswith("A deterministic renderer")
            assert meta.hashtags == ["#youtube", "#video"]
            assert 0 < len(meta.tags) <= 6
            assert all(tag == tag.lower() for tag in meta.tags)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_chapters_youtube_timestamps_5000_calls_budget() -> None:
    from vicp.core.chapters import Chapter, youtube_timestamps

    chapters = [Chapter(0.0, "Intro")] + [Chapter(index * 45.0, f"topic {index}") for index in range(1, 60)]

    def work() -> None:
        for _ in range(5000):
            text = youtube_timestamps(chapters)
            assert text.startswith("0:00 Intro")
            assert text.endswith("44:15 topic 59")
            assert text.count("\n") == len(chapters) - 1

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_thumbnails_plan_thumbnail_5000_calls_budget() -> None:
    from vicp.core.thumbnails import plan_thumbnail

    scenes = [(index * 10.0, index * 10.0 + 8.0) for index in range(30)]

    def work() -> None:
        for _ in range(5000):
            plan = plan_thumbnail(300.0, scenes)
            assert plan.chosen_s == 94.0
            assert 0.0 <= plan.score <= 1.0
            assert plan.reason.startswith("nearest 30% poster point")
            assert plan.candidate_times == sorted(plan.candidate_times)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_mcp_client_connector_config_validation_5000_calls_budget() -> None:
    from vicp.server.mcp_client import DEFAULT_TIMEOUT_S, config_from_descriptor

    http_descriptor = {"name": "github", "target": "https://api.github.com/mcp", "args": ["-y", "server", ""]}
    stdio_descriptor = {"name": "local", "target": "npx", "command": "node", "args": ["-y", "server"]}

    def work() -> None:
        for _ in range(5000):
            config = config_from_descriptor(http_descriptor)
            assert config.transport == "http"
            assert config.url == "https://api.github.com/mcp" and config.command is None
            assert config.args == ["-y", "server"]
            assert config.timeout_s == DEFAULT_TIMEOUT_S
            local = config_from_descriptor(stdio_descriptor)
            assert local.transport == "stdio" and local.command == "node" and local.url is None
        with pytest.raises(ValueError, match="non-empty name"):
            config_from_descriptor({"name": "   "})

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_editor_state_to_dict_from_dict_5000_calls_budget() -> None:
    from vicp.core.editor_state import from_dict, new_state, push_undo, seek, select, set_rate, to_dict

    state = new_state(1200)
    state = seek(state, 345)
    state = select(state, layer_ids=["layer-a", "layer-b"], clip_ids=["clip-1"], scene_id="scene-7")
    state = set_rate(state, 1.5)
    state = push_undo(state, "trim intro")

    def work() -> None:
        for _ in range(5000):
            payload = to_dict(state)
            assert payload["transport"]["position_f"] == 345
            assert payload["selection"]["scene_id"] == "scene-7"
            assert payload["undo_stack"] == ["trim intro"]
            assert from_dict(payload) == state

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_plugin_runtime_loaded_5000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry

    for index in range(3):
        folder = tmp_path / f"plugin-{index:02d}"
        folder.mkdir()
        manifest: dict[str, object] = {
            "name": f"plugin-{index:02d}",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "workbenches": [f"workbench-{index:02d}"],
        }
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "main.py").write_text(PLUGIN_ENTRY, encoding="utf-8")
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 3

    def work() -> None:
        for _ in range(5000):
            loaded = registry.loaded()
            assert [plugin.manifest.name for plugin in loaded] == ["plugin-00", "plugin-01", "plugin-02"]
            assert all(plugin.errors == [] for plugin in loaded)

    assert best_of(3, work) < 1.0
