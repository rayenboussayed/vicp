"""Memory smoke tests for cloned core modules."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

from vicp.core.film.parser import parse_film
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.profiles import get_profile, list_profiles
from vicp.core.qc import slideshow_risk_score


def test_film_parse_memory() -> None:
    tracemalloc.start()
    html = "<html><body><section></section></body></html>"
    for _ in range(2000):
        parse_film(html)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_manifest_load_memory(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text("name: x\nstages: []\n")
    tracemalloc.start()
    for _ in range(2000):
        load_manifest(p)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_profiles_memory() -> None:
    tracemalloc.start()
    for _ in range(5000):
        list_profiles()
        get_profile("tiktok")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_qc_risk_memory() -> None:
    tracemalloc.start()
    for _ in range(5000):
        slideshow_risk_score(repetition=0.5, shot_intent=0.8)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_pacing_and_stock_memory() -> None:
    from vicp.core.pacing import analyze_pacing
    from vicp.core.stock_search import plan_search

    tracemalloc.start()
    for _ in range(2000):
        analyze_pacing([1.0, 2.0, 3.0])
        plan_search("ocean")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_timeline_edit_memory() -> None:
    from vicp.core.schemas import Layer, TextSource, Timeline
    from vicp.core.timeline_edit import split, summary

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[Layer(id="a", start_f=0, end_f=30, source=TextSource(text="A"))],
    )
    tracemalloc.start()
    for _ in range(1000):
        summary(split(tl, "a", 15))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_subtitle_sync_memory() -> None:
    from vicp.core.subtitle_sync import Cue, check_sync

    cues = [Cue(i * 1.0, i * 1.0 + 0.8, "hello world") for i in range(50)]
    tracemalloc.start()
    for _ in range(500):
        check_sync(cues)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024


def test_library_modules_memory() -> None:
    from vicp.core.logo_anim import get_reveal, keyframes
    from vicp.core.sound_design import get_pack
    from vicp.core.templates import get_template
    from vicp.core.transition_lib import get_transition
    from vicp.core.typography import get_animation

    reveal = get_reveal("pop")
    assert reveal is not None
    tracemalloc.start()
    for _ in range(2_000):
        keyframes(reveal, 30)
        get_animation("typewriter")
        get_transition("crossfade")
        get_pack("minimal")
        get_template("intro_10s")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024
