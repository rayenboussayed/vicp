"""Memory/leak tests for modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_deep.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

The suggested ``provider_contracts``, ``atlas_gateway``, ``face_tracking`` and
``stock_sources`` APIs are left out because those modules are already covered by
another ``test_memory*.py`` (``test_memory_deep``, ``test_memory_current``,
``test_memory_extra_modules`` and ``test_memory_remaining``). This file covers
``page_render`` (frame rendering + validation), ``screen_recorder`` (plan,
validation, ffmpeg argv and availability), ``config`` (``load_yaml_config``),
``analysis_tools`` (``semantic_search``), ``clip_retrieval`` (``rank_clips`` /
``top_k``), ``overrides`` (``apply_overrides`` / ``unsupported_overrides``) and
``log`` (``redact_url`` / ``safe_path_text``).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def test_page_render_frames_do_not_grow_memory() -> None:
    from vicp.core.film_html import timeline_to_film_html
    from vicp.core.page_render import protocol_preamble, render_page_frame, validate_page
    from vicp.core.schemas import Layer, TextSource, Timeline

    timeline = Timeline(
        fps=30,
        width=32,
        height=20,
        duration_f=30,
        layers=[Layer(id="only", start_f=0, end_f=30, source=TextSource(text="one"))],
    )
    html = timeline_to_film_html(timeline).replace(
        "</head>", "<script>window.film = { width: 32, height: 20, duration: 1.0, ready: true };</script></head>"
    )
    assert validate_page(html) == []  # warm-up: protocol parsing
    assert "FILM_CLOCK" in protocol_preamble()

    # Nothing at module level may keep a rendered frame alive once the caller drops it.
    probe = render_page_frame(html, 0)
    frame_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(200):
        rendered = render_page_frame(html, index % 30)
        assert rendered.image.shape == (20, 32, 3)
        assert rendered.index == index % 30
        summary = rendered.timeline_summary
        assert summary["layers"] == 1 and summary["width"] == 32
    _, peak = tracemalloc.get_traced_memory()
    del rendered, summary
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert frame_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_screen_recorder_plan_does_not_grow_memory() -> None:
    from vicp.core.screen_recorder import METHODS, ffmpeg_command, plan, record_available, to_dict, validate

    capture = plan("ffmpeg_x11grab", (0, 0, 640, 480), 30, True, False)
    assert validate(capture) == []  # warm-up
    assert ffmpeg_command(capture, "out.mp4")[:3] == ["ffmpeg", "-y", "-f"]
    assert isinstance(record_available(capture), tuple)

    # Nothing at module level may keep a plan alive once the caller drops it.
    probe = plan("playwright", fps=24)
    plan_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        method = METHODS[index % len(METHODS)]
        region = (index % 100, 0, 640, 480) if index % 2 else None
        capture = plan(method, region, 30 + index % 5, index % 2 == 0, index % 3 == 0)
        assert validate(capture) == []
        argv = ffmpeg_command(capture, "out.mp4")
        assert argv == [] or argv[-1] == "out.mp4"
        ok, _reason = record_available(capture)
        assert isinstance(ok, bool)
        payload = to_dict(capture)
        assert payload["method"] == method and payload["fps"] == 30 + index % 5
    _, peak = tracemalloc.get_traced_memory()
    del capture, argv, ok, _reason, payload
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert plan_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_config_yaml_load_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.config import Settings, YamlConfig, apply_yaml_config, load_yaml_config

    path = tmp_path / "config.yaml"
    path.write_text("budget:\n  mode: warn\n  total_usd: 5\nllm:\n  provider: openai\n", encoding="utf-8")
    base = Settings(data_dir=tmp_path / "env")
    assert load_yaml_config(path)["budget"]["total_usd"] == 5  # warm-up

    # Nothing at module level may keep an applied Settings alive once the caller drops it.
    probe = apply_yaml_config(base, YamlConfig.model_validate(load_yaml_config(path)))
    settings_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(1000):
        loaded = load_yaml_config(path)
        assert loaded["llm"]["provider"] == "openai"
        assert "server" not in loaded
    _, peak = tracemalloc.get_traced_memory()
    del loaded
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert settings_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_analysis_tools_semantic_search_does_not_grow_memory() -> None:
    from vicp.core.analysis_tools import semantic_search

    index = {f"clip-{i}": [[float((i + j) % 7 + 1), 1.0, 0.5] for j in range(3)] for i in range(50)}
    assert semantic_search(index, [1.0, 2.0, 0.5], k=10)  # warm-up
    assert semantic_search(index, [1.0, 2.0, 0.5], k=0) == []

    tracemalloc.start()
    for index_i in range(2000):
        hits = semantic_search(index, [float(index_i % 5 + 1), 1.0, 0.5], k=1 + index_i % 10)
        assert 0 < len(hits) <= 10
        assert hits == sorted(hits, key=lambda hit: (-hit[1], hit[0]))
    _, peak = tracemalloc.get_traced_memory()
    del hits
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_clip_retrieval_rank_does_not_grow_memory() -> None:
    from vicp.core.clip_retrieval import ClipCandidate, rank_clips, top_k

    candidates = [ClipCandidate(f"c{i}", tags=[f"t{i % 5}", "shared"], score=i % 3, relevance=i % 2) for i in range(20)]
    assert rank_clips(candidates, "shared t1").total == 20  # warm-up
    assert top_k(candidates, 5) == candidates[:5]

    # Nothing at module level may keep a result alive once the caller drops it.
    probe = rank_clips(candidates, "shared")
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        result = rank_clips(candidates, f"shared t{index % 5}")
        picked = top_k(result, 1 + index % 10)
        assert result.total == 20 and len(picked) <= 10
        assert result.metadata["returned"] == 20
    _, peak = tracemalloc.get_traced_memory()
    del result, picked
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_overrides_apply_does_not_grow_memory() -> None:
    from vicp.core.overrides import apply_overrides, unsupported_overrides
    from vicp.core.schemas import Layer, TextSource, Timeline

    timeline = Timeline(
        fps=30,
        width=64,
        height=36,
        duration_f=60,
        layers=[
            Layer(id="a", start_f=0, end_f=60, source=TextSource(text="hi")),
            Layer(id="b", start_f=10, end_f=40, source=TextSource(text="yo")),
        ],
    )
    edits = {"a": {"text": "bye", "transform": {"x": 0.1, "opacity": 0.5}, "split_at": 0.5, "speed": 1}}
    assert len(apply_overrides(timeline, edits).layers) == 3  # warm-up: split adds a layer
    assert unsupported_overrides(edits) == ["speed"]

    # Nothing at module level may keep an edited Timeline alive once the caller drops it.
    probe = apply_overrides(timeline, {"a": {"text": "probe"}})
    timeline_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        edited = apply_overrides(
            timeline,
            {"a": {"text": f"t{index}", "transform": {"x": (index % 10) / 10}, "split_at": 0.5 + (index % 5) / 10}},
        )
        assert len(edited.layers) >= 2
        assert timeline.layers[0].source.text == "hi"  # the input is never mutated
        unsupported = unsupported_overrides({"a": {"speed": index, "text": "x"}})
        assert unsupported == ["speed"]
    _, peak = tracemalloc.get_traced_memory()
    del edited, unsupported
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert timeline_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_log_redaction_does_not_grow_memory() -> None:
    from vicp.core.log import redact_url, safe_path_text

    assert redact_url("https://x.test/a?token=abc&q=1") == "https://x.test/a?token=%3Credacted%3E&q=1"  # warm-up
    assert safe_path_text(Path("/etc/hosts"), home=Path("/home/opencode")) == "/etc/hosts"

    tracemalloc.start()
    for index in range(10000):
        url = redact_url(f"https://x.test/a?token=abc{index}&q={index}&signature={'s' * 60}")
        assert "abc" not in url and "redacted" in url
        path = safe_path_text(Path("/etc/hosts"), home=Path("/home/opencode"))
        assert path == "/etc/hosts"
    _, peak = tracemalloc.get_traced_memory()
    del url, path
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB
