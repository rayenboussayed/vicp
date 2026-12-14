"""Memory tier: bounded caches keep the heap flat under repeated work."""

from __future__ import annotations

import tracemalloc

import pytest

from vicp.core import cache
from vicp.core.media.compositor import Compositor
from vicp.core.schemas import Timeline


@pytest.mark.memory
def test_compositing_many_frames_stays_bounded() -> None:
    """A long render of one cached layer keeps a small heap (the frame cache is bounded)."""
    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 400,
            "layers": [
                {
                    "id": "a",
                    "start_f": 0,
                    "end_f": 400,
                    "source": {"kind": "shape", "shape": "polar_grid", "points": 6},
                }
            ],
        }
    )
    compositor = Compositor(timeline, lambda _ref: None)
    tracemalloc.start()
    try:
        for frame in range(400):
            assert compositor.frame(frame).any()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 64 * 1024 * 1024


@pytest.mark.memory
def test_memory_cache_is_lru_bounded() -> None:
    """The process-local cache tier never holds more than its cap."""
    calls = 0

    @cache.cached(namespace="memory-tier-test")
    def build(key: int) -> object:
        nonlocal calls
        calls += 1
        return object()  # not JSON-serializable: stays in the memory tier

    cache._MEMORY.clear()
    try:
        for key in range(cache._MEMORY_MAX + 50):
            build(key)
        info = cache.stats()
        assert info["memory_size"] == info["memory_max"]  # capped, the oldest entries evicted
        assert calls == cache._MEMORY_MAX + 50
    finally:
        cache._MEMORY.clear()
