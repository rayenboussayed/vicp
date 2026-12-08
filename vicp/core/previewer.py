"""Reusable preview of a :class:`Compositor`: a frame range, caches and a cursor.

A :class:`Previewer` is the interactive counterpart of a full render: it draws single
frames on demand, keeps the most recent ones as PIL images so scrubbing back and forth
does not re-composite them, and remembers where the cursor is for :meth:`Previewer.next`
and :meth:`Previewer.prev`. With ``prefetch`` it also prepares the frames after the one
just drawn in a small ring buffer, so stepping forward serves them without a render.
The compositor itself is unchanged - its own source caches (fonts, images, video
decoders) are shared across every frame the previewer asks for.

Pure Python: no framework, no I/O beyond what the compositor does.
"""

from __future__ import annotations

from collections import OrderedDict, deque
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
        prefetch: How many frames after the one just drawn to prepare into the
            ring buffer; 0 (the default) disables prefetching.
        buffer_frames: Preview-buffer size for the compositor when the previewer
            builds it. A previewer given a ready compositor leaves it alone, so
            there the caller sets ``Compositor(buffer_frames=...)`` itself.
    """

    start_f: int = 0
    end_f: int | None = None
    step: int = 1
    cache_frames: int = 32
    width: int | None = None
    height: int | None = None
    prefetch: int = 0
    buffer_frames: int = 0

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError("step must be >= 1")
        if self.cache_frames < 1:
            raise ValueError("cache_frames must be >= 1")
        if self.prefetch < 0:
            raise ValueError("prefetch must be >= 0")
        if self.buffer_frames < 0:
            raise ValueError("buffer_frames must be >= 0")
        if self.end_f is not None and self.end_f < self.start_f:
            raise ValueError("end_f must be >= start_f")


class Previewer:
    """Frame range plus an LRU of rendered frames and a ring of prepared frames over one compositor.

    The same image object is returned for a cached or prepared frame: treat returned
    images as read-only. Statistics (:meth:`stats`) accumulate for the previewer's
    lifetime; :meth:`clear` drops the caches but keeps them.
    """

    def __init__(self, compositor: Compositor, options: PreviewOptions | None = None) -> None:
        """Preview one compositor over a frame range.

        Args:
            compositor: The compositor whose frames are previewed.
            options: Range, stride, cache size, prefetch depth and output size;
                defaults to the whole timeline.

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
        # Prepared frames ahead of the last one drawn: a ring, so a moving window
        # drops its oldest entry instead of growing.
        self._prepared: deque[tuple[int, Image.Image]] = deque(maxlen=self.options.prefetch)
        self._cursor = self.start
        self._hits = self._misses = self._rendered = self._prepared_count = self._evictions = 0

    def frame(self, f: int) -> Image.Image:
        """Frame ``f`` as a PIL image, from the LRU or the prepared ring when possible.

        Afterwards the frames ahead of ``f`` are prefetched again, so the prepared
        window follows whatever was drawn last.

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
            img = cached
        else:
            prepared = self._take_prepared(f)
            if prepared is not None:
                self._hits += 1
                img = prepared
            else:
                self._misses += 1
                img = self._render(f)
                self._rendered += 1
            self._store(f, img)
        self._prefetch(f)
        return img

    def prepare(self, f: int) -> None:
        """Render frame ``f`` into the prefetch ring without moving the cursor.

        A frame already cached or prepared is left as it is, and with ``prefetch``
        0 the ring is disabled so nothing is kept.

        Args:
            f: Frame index; must lie in ``[start, end]``.

        Raises:
            ValueError: When ``f`` is outside the preview range.
        """
        if not self.start <= f <= self.end:
            raise ValueError(f"frame {f} outside preview range [{self.start}, {self.end}]")
        if self._prepared.maxlen == 0 or f in self._cache or any(f == prepared_f for prepared_f, _ in self._prepared):
            return
        if len(self._prepared) == self._prepared.maxlen:
            self._evictions += 1
        self._prepared.append((f, self._render(f)))
        self._prepared_count += 1
        self._rendered += 1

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
        """Cache counters.

        ``hits`` and ``misses`` count :meth:`frame` lookups (a prepared frame
        counts as a hit), ``rendered`` counts compositor calls, ``prepared``
        counts frames stored in the ring and ``evictions`` the ring entries
        dropped because it was full.
        """
        return {
            "hits": self._hits,
            "misses": self._misses,
            "rendered": self._rendered,
            "prepared": self._prepared_count,
            "evictions": self._evictions,
        }

    def clear(self) -> None:
        """Drop the frame cache and the prepared ring; counters and cursor stay."""
        self._cache.clear()
        self._prepared.clear()

    def _store(self, f: int, img: Image.Image) -> None:
        """Put ``f`` in the LRU and evict the least recently used frame beyond its size."""
        self._cache[f] = img
        if len(self._cache) > self.options.cache_frames:
            self._cache.popitem(last=False)

    def _take_prepared(self, f: int) -> Image.Image | None:
        """Remove prepared frame ``f`` from the ring and return it, or ``None`` when absent."""
        for prepared in self._prepared:
            if prepared[0] == f:
                self._prepared.remove(prepared)
                return prepared[1]
        return None

    def _prefetch(self, anchor: int) -> None:
        """Prepare the ``prefetch`` frames after ``anchor`` along the cursor stride."""
        for k in range(1, self.options.prefetch + 1):
            f = anchor + k * self.step
            if f > self.end:
                break
            self.prepare(f)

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
