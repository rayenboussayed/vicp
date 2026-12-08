"""The previewer: frame range, LRU caching, stepping cursor and cache statistics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from vicp.core.previewer import Previewer, PreviewOptions

W, H = 8, 6


class FakeCompositor:
    """Minimal compositor stand-in: solid frames tagged with the frame number, counting calls."""

    def __init__(self, duration_f: int = 10) -> None:
        self.tl = SimpleNamespace(duration_f=duration_f)
        self.calls: list[int] = []

    def frame(self, f: int) -> NDArray[np.uint8]:
        self.calls.append(f)
        return np.full((H, W, 3), f % 256, np.uint8)


def previewer(**options: object) -> tuple[Previewer, FakeCompositor]:
    comp = FakeCompositor()
    return Previewer(comp, PreviewOptions(**options)), comp  # type: ignore[arg-type]


@pytest.mark.parametrize(("field", "value"), [("step", 0), ("cache_frames", 0), ("end_f", -1)])
def test_options_reject_bad_values(field: str, value: int) -> None:
    with pytest.raises(ValueError):
        PreviewOptions(**{field: value})


def test_default_range_is_the_whole_timeline() -> None:
    p, comp = previewer()
    assert (p.start, p.end) == (0, 9)
    p.frame(9)
    assert comp.calls == [9]
    for bad in (-1, 10):
        with pytest.raises(ValueError):
            p.frame(bad)


def test_explicit_range_and_invalid_resolved_range() -> None:
    p, _ = previewer(start_f=2, end_f=5)
    assert (p.start, p.end) == (2, 5)
    with pytest.raises(ValueError):
        Previewer(FakeCompositor(duration_f=3), PreviewOptions(start_f=5))  # type: ignore[arg-type]


def test_frame_is_cached_after_the_first_render() -> None:
    p, comp = previewer()
    first = p.frame(3)
    second = p.frame(3)
    assert comp.calls == [3]
    assert second is first
    assert p.stats() == {"hits": 1, "misses": 1, "rendered": 1}


def test_lru_evicts_the_least_recently_used_frame() -> None:
    p, comp = previewer(cache_frames=2)
    for f in (0, 1, 0, 2):
        p.frame(f)
    assert comp.calls == [0, 1, 2]  # the second 0 was a hit
    p.frame(1)  # evicted when 2 arrived, so it renders again
    assert comp.calls == [0, 1, 2, 1]
    assert p.stats() == {"hits": 1, "misses": 4, "rendered": 4}


def test_frames_yields_the_range_in_order_honouring_step() -> None:
    p, _ = previewer(start_f=1, end_f=8, step=3)
    values = [int(np.asarray(img)[0, 0, 0]) for img in p.frames()]
    assert values == [1, 4, 7]


def test_next_and_prev_move_a_clamped_cursor() -> None:
    p, comp = previewer(start_f=2, end_f=6, step=2)
    assert int(np.asarray(p.next())[0, 0, 0]) == 4
    assert int(np.asarray(p.next())[0, 0, 0]) == 6
    assert int(np.asarray(p.next())[0, 0, 0]) == 6  # clamped at the end
    assert int(np.asarray(p.prev())[0, 0, 0]) == 4
    assert int(np.asarray(p.prev())[0, 0, 0]) == 2
    assert int(np.asarray(p.prev())[0, 0, 0]) == 2  # clamped at the start
    assert comp.calls == [4, 6, 2]  # 4 on the way back and both boundary repeats are cache hits


def test_seek_clamps_and_moves_the_cursor() -> None:
    p, _ = previewer(start_f=2, end_f=8, step=2)
    assert int(np.asarray(p.seek(-5))[0, 0, 0]) == 2
    assert int(np.asarray(p.seek(99))[0, 0, 0]) == 8
    assert int(np.asarray(p.seek(5))[0, 0, 0]) == 5
    assert int(np.asarray(p.next())[0, 0, 0]) == 7


def test_clear_drops_the_cache_but_keeps_stats() -> None:
    p, comp = previewer()
    p.frame(0)
    p.frame(1)
    before = p.stats()
    p.clear()
    assert p.stats() == before
    p.frame(0)
    assert comp.calls == [0, 1, 0]
    assert p.stats() == {"hits": 0, "misses": 3, "rendered": 3}


def test_output_size_exact_and_aspect_preserving() -> None:
    p, _ = previewer(width=4)
    assert p.frame(0).size == (4, 3)
    p, _ = previewer(height=3)
    assert p.frame(0).size == (4, 3)
    p, _ = previewer(width=5, height=5)
    assert p.frame(0).size == (5, 5)
    p, _ = previewer()
    assert p.frame(0).size == (W, H)
    assert isinstance(p.frame(0), Image.Image)
