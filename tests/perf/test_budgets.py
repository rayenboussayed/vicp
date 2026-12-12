"""Performance and memory budgets, set with headroom on a 2-core CPU-only machine (run on an idle box).

Memory is measured with tracemalloc, which numpy and Pillow allocations report to, so a leak in frame buffers or
a whole-file read in the upload path shows up directly.
"""

from __future__ import annotations

import asyncio
import gc
import time
import tracemalloc
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import FF, FP
from tests.integration.test_explainer import short
from vicp.core.db import Store
from vicp.core.media import audio
from vicp.core.media.compositor import Compositor
from vicp.core.schemas import Timeline
from vicp.core.service import Service

HD = Timeline.model_validate(
    {
        **short(),
        "width": 1080,
        "height": 1920,
        "captions": None,
        "audio": [],
        "layers": [layer for layer in short()["layers"] if layer["id"] != "card"],
    }
)


def best_of(n: int, fn: Callable[[], Any]) -> float:
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


@pytest.mark.perf
def test_compositor_1080x1920_frame_budget() -> None:
    comp = Compositor(HD, lambda r: Path(r))
    comp.frame(60)  # warm caches (text rendering, particles)
    assert best_of(5, lambda: comp.frame(61)) < 0.5  # seconds per full-HD vertical frame, all layers live


@pytest.mark.perf
def test_compositor_particles_2000_budget() -> None:
    tl = Timeline.model_validate(
        {
            **short(),
            "width": 1080,
            "height": 1920,
            "captions": None,
            "audio": [],
            "layers": [
                {"id": "p", "start_f": 0, "end_f": 30, "source": {"kind": "particles", "mode": "snow", "count": 2000}}
            ],
        }
    )
    comp = Compositor(tl, lambda r: Path(r))
    comp.frame(5)
    assert best_of(5, lambda: comp.frame(6)) < 0.5


@pytest.mark.perf
def test_audio_mix_budget(media: dict[str, Path]) -> None:
    tl = Timeline.model_validate(
        {
            "fps": 30,
            "width": 64,
            "height": 36,
            "duration_f": 60,
            "audio": [
                {"asset": "voice", "role": "voice", "start_f": 0},
                {"asset": "bed", "role": "music", "loop": True, "volume_db": -6},
            ],
            "layers": [
                {"id": "v", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "clip", "speed": 2}},
                {"id": "s", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "silent"}},
            ],
        }
    )
    paths = {"voice": media["tone"], "bed": media["tone"], "clip": media["clip"], "silent": media["silent"]}
    resolve = lambda r: paths[r]
    # warm
    audio.mix(tl, resolve, FF, FP)
    assert best_of(3, lambda: audio.mix(tl, resolve, FF, FP)) < 1.0


@pytest.mark.perf
def test_store_and_hashing_throughput(tmp_path: Path, sync_svc: Service) -> None:
    store = Store(tmp_path / "p.sqlite3")
    sid = store.create_session("p").id
    took = best_of(1, lambda: [store.log_action(sid, "t", {"i": i}, "ok", None, None, 1.0) for i in range(2000)])
    assert took < 6.0
    data = b"\x01" * (64 << 20)
    took = best_of(3, lambda: sync_svc.assets.ingest_bytes(data, "mp4"))
    assert (64 / took) > 150  # MiB/s through SHA-256 into the content store
    store.close()


@pytest.mark.memory
def test_streamed_upload_uses_constant_memory(sync_svc: Service) -> None:
    sid = sync_svc.create_session("m").id
    chunk = b"\x02" * (1 << 20)

    async def body() -> AsyncIterator[bytes]:
        for _ in range(64):
            yield chunk

    tracemalloc.start()
    asyncio.run(sync_svc.upload(sid, "big.mp4", body()))
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert sync_svc.store.get_asset(sid, "big.mp4").size == 64 << 20
    assert peak < 8 << 20  # a 64 MiB upload never holds more than a few chunks


@pytest.mark.memory
def test_compositor_does_not_leak_across_frames() -> None:
    comp = Compositor(HD.model_copy(update={"width": 360, "height": 640}), lambda r: Path(r))
    for f in range(30):
        comp.frame(f)
    gc.collect()
    tracemalloc.start()
    base, _ = tracemalloc.get_traced_memory()
    for f in range(30, 120):
        comp.frame(f)
    gc.collect()
    grown, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert grown - base < 16 << 20  # caches are bounded: typewriter states and text, not frames


_NEW_SOURCES = Timeline.model_validate(
    {
        "fps": 30,
        "width": 1080,
        "height": 1920,
        "duration_f": 30,
        "layers": [
            {"id": "chart", "start_f": 0, "end_f": 30, "source": {"kind": "chart", "values": [1, 4, 2, 8]}},
            {"id": "table", "start_f": 0, "end_f": 30, "source": {"kind": "table", "rows": [["a", "b"], ["c", "d"]]}},
            {"id": "code", "start_f": 0, "end_f": 30, "source": {"kind": "code", "code": "x = 1\ny = 2"}},
            {"id": "plot", "start_f": 0, "end_f": 30, "source": {"kind": "plot", "expression": "sin(x)", "ticks": 5}},
            {"id": "num", "start_f": 0, "end_f": 30, "source": {"kind": "number", "end": 100}},
        ],
    }
)


@pytest.mark.perf
def test_new_source_first_frame_budget() -> None:
    # Fresh compositor each run: static sources render once, so the budget is
    # about the first (uncached) frame at full HD.
    assert best_of(3, lambda: Compositor(_NEW_SOURCES, lambda r: Path(r)).frame(0)) < 2.0


@pytest.mark.memory
def test_time_varying_cache_is_bounded_in_memory() -> None:
    tl = Timeline.model_validate(
        {
            "fps": 30,
            "width": 360,
            "height": 640,
            "duration_f": 120,
            "layers": [{"id": "fx", "start_f": 0, "end_f": 120, "source": {"kind": "pixel_fx", "effect": "fire"}}],
        }
    )
    comp = Compositor(tl, lambda r: Path(r))
    tracemalloc.start()
    for f in range(120):
        comp.frame(f)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(comp._time_cache) <= 16
    assert peak < 40 << 20  # bounded cache, not one 0.9 MiB frame per rendered frame
