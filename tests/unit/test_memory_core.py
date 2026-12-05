"""Memory smoke tests for core modules (no unbounded growth)."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

from vicp.core.film.parser import parse_film
from vicp.core.pipelines.manifest import load_manifest


def test_film_parse_no_leak() -> None:
    tracemalloc.start()
    html = "<html><body><section></section></body></html>"
    for _ in range(1000):
        parse_film(html)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024  # 50 MiB ceiling


def test_manifest_load_no_leak(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text("name: x\nstages: []\n")
    tracemalloc.start()
    for _ in range(1000):
        load_manifest(p)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 50 * 1024 * 1024
