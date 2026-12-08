"""Reusable preview of a :class:`Compositor`: a frame range, an LRU frame cache and a cursor.

A :class:`Previewer` is the interactive counterpart of a full render: it draws single
frames on demand, keeps the most recent ones as PIL images so scrubbing back and forth
does not re-composite them, and remembers where the cursor is for :meth:`Previewer.next`
and :meth:`Previewer.prev`. The compositor itself is unchanged - its own source caches
(fonts, images, video decoders) are shared across every frame the previewer asks for.

Pure Python: no framework, no I/O beyond what the compositor does.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass

from PIL import Image

from .media.compositor import Compositor


@dataclass
class PreviewOptions:
    """What a :class:`Previewer` shows and how much it remembers.

    Attributes:
        start_f: First frame of the preview range (inclusive).
        end_f: Last frame (inclusive); ``None`` means the timeline's last frame.
        step: Stride used by :meth:`Previewer.frames` and the next/prev cursor.
        cache_frames: How many rendered frames the LRU keeps.
        width: Optional output width; ``None`` keeps the frame's own width
            (or derives it from ``height``).
        height: Optional output height; ``None`` keeps the frame's own height
            (or derives it from ``width``).
    """

    start_f: int = 0
    end_f: int | None = None
    step: int = 1
    cache_frames: int = 32
    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError("step must be >= 1")
        if self.cache_frames < 1:
            raise ValueError("cache_frames must be >= 1")
        if self.end_f is not None and self.end_f < self.start_f:
            raise ValueError("end_f must be >= start_f")


class Previewer:
    """Frame range plus an LRU of rendered frames over one compositor.

    The same image object is returned for a cached frame: treat returned images as
    read-only. Statistics (:meth:`stats`) accumulate for the previewer's lifetime;
    :meth:`clear` drops the cache but keeps them.
    """

    def __init__(self, compositor: Compositor, options: PreviewOptions | None = None) -> None:
        """Preview one compositor over a frame range.

        Args:
            compositor: The compositor whose frames are previewed.
            options: Range, stride, cache size and output size; defaults to the whole timeline.

        Raises:
            ValueError: When the options are invalid, or when the resolved end
                frame is before the start frame.
        """
        self.compositor = compositor
        self.options = options or PreviewOptions()
        self.start = self.options.start_f
        self.end = compositor.tl.duration_f - 1 if self.options.end_f is None else self.options.end_f
        if self.end < self.start:
            raise ValueError("end_f must be >= start_f")
        self.step = self.options.step
        self._cache: OrderedDict[int, Image.Image] = OrderedDict()
        self._cursor = self.start
        self._hits = self._misses = self._rendered = 0

    def frame(self, f: int) -> Image.Image:
        """Frame ``f`` as a PIL image, from the cache when possible.

        Args:
            f: Frame index; must lie in ``[start, end]``.

        Returns:
            The RGBA/RGB image for that frame.

        Raises:
            ValueError: When ``f`` is outside the preview range.
        """
        if not self.start <= f <= self.end:
            raise ValueError(f"frame {f} outside preview range [{self.start}, {self.end}]")
        cached = self._cache.get(f)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(f)
            return cached
        self._misses += 1
        img = self._render(f)
        self._rendered += 1
        self._cache[f] = img
        if len(self._cache) > self.options.cache_frames:
            self._cache.popitem(last=False)
        return img

    def frames(self) -> Iterator[Image.Image]:
        """Yield every frame of the range in order, honouring ``step``."""
        for f in range(self.start, self.end + 1, self.step):
            yield self.frame(f)

    def seek(self, f: int) -> Image.Image:
        """Move the cursor to ``f`` (clamped to the range) and return that frame."""
        self._cursor = min(max(f, self.start), self.end)
        return self.frame(self._cursor)

    def next(self) -> Image.Image:
        """Advance the cursor by ``step`` (clamped to ``end``) and return the frame."""
        return self.seek(self._cursor + self.step)

    def prev(self) -> Image.Image:
        """Retreat the cursor by ``step`` (clamped to ``start``) and return the frame."""
        return self.seek(self._cursor - self.step)

    def stats(self) -> dict[str, int]:
        """Cache counters: ``hits``, ``misses`` and ``rendered`` (compositor calls)."""
        return {"hits": self._hits, "misses": self._misses, "rendered": self._rendered}

    def clear(self) -> None:
        """Drop the frame cache; counters and cursor stay."""
        self._cache.clear()

    def _render(self, f: int) -> Image.Image:
        img = Image.fromarray(self.compositor.frame(f))
        return self._resize(img)

    def _resize(self, img: Image.Image) -> Image.Image:
        w, h = self.options.width, self.options.height
        if w is None and h is None:
            return img
        if w is None:
            assert h is not None
            w = max(1, round(img.width * h / img.height))
        elif h is None:
            h = max(1, round(img.height * w / img.width))
        return img.resize((w, h), Image.Resampling.LANCZOS)
