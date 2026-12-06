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
