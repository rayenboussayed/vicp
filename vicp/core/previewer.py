"""Reusable preview of a :class:`Compositor`: a frame range, caches and a cursor.

A :class:`Previewer` is the interactive counterpart of a full render: it draws single
frames on demand, keeps the most recent ones as PIL images so scrubbing back and forth
does not re-composite them, and remembers where the cursor is for :meth:`Previewer.next`
and :meth:`Previewer.prev`. With ``prefetch`` it also prepares the frames after the one
just drawn in a small ring buffer, so stepping forward serves them without a render.
With ``prepared_scenes`` it prepares whole scene trees instead - after a seek only the
scene under the pointer - so scrubbing keeps the ring on what is being watched.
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
from .scene_graph import Scene, ScenePlan, get_scene_info
from .schemas import TimelineScene
from .timeline_edit import derived_scenes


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
        prepared_scenes: Scene trees to prepare ahead. 0 (the default) leaves
            scene preparation off; a positive value makes :meth:`Previewer.seek`
            prepare the scene under the pointer and extends
            :meth:`Previewer.prepare_scene` to that many scenes. The ring still
            holds at most ``prefetch`` frames, so scene preparation keeps
            nothing unless ``prefetch`` is also set.
        reuse_pixels: Hand a prepared frame back as the stored image object
            itself (the default) instead of a copy. The compositor has no
            decoder pixel-buffer API - :meth:`Compositor.frame` returns a fresh
            RGB array, or its own buffered array object on a preview-buffer hit -
            so reuse here means the prepared image's pixels are neither
            rendered again nor copied. Set it False when the caller mutates the
            images it gets back.
    """

    start_f: int = 0
    end_f: int | None = None
    step: int = 1
    cache_frames: int = 32
    width: int | None = None
    height: int | None = None
    prefetch: int = 0
    buffer_frames: int = 0
    prepared_scenes: int = 0
    reuse_pixels: bool = True

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError("step must be >= 1")
        if self.cache_frames < 1:
            raise ValueError("cache_frames must be >= 1")
        if self.prefetch < 0:
            raise ValueError("prefetch must be >= 0")
        if self.buffer_frames < 0:
            raise ValueError("buffer_frames must be >= 0")
        if self.prepared_scenes < 0:
            raise ValueError("prepared_scenes must be >= 0")
        if self.end_f is not None and self.end_f < self.start_f:
            raise ValueError("end_f must be >= start_f")


class Previewer:
    """Frame range plus an LRU of rendered frames and a ring of prepared frames over one compositor.

    The same image object is returned for a cached frame and, with ``reuse_pixels``,
    for a prepared one: treat returned images as read-only. Statistics
    (:meth:`stats`) accumulate for the previewer's lifetime; :meth:`clear` drops the
    caches but keeps them.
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
        self._prepared_scenes = self._reused = 0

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
                if self.options.reuse_pixels:
                    self._reused += 1
                    img = prepared
                else:
                    img = prepared.copy()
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
        0 the ring is disabled so nothing is kept. When the ring is full its oldest
        entry makes room and counts as an eviction.

        Args:
            f: Frame index; must lie in ``[start, end]``.

        Raises:
            ValueError: When ``f`` is outside the preview range.
        """
        if not self.start <= f <= self.end:
            raise ValueError(f"frame {f} outside preview range [{self.start}, {self.end}]")
        self._prepare_frame(f)

    def prepare_scene(self, scene_index: int) -> None:
        """Prepare the frames of one scene tree into the ring, up to its capacity.

        Scenes are the timeline's :func:`~vicp.core.timeline_edit.derived_scenes`.
        The named scene is prepared first and, when ``prepared_scenes`` is
        greater than 1, the scenes after it too, until that many scene trees
        have been handled or the ring is full. Frames of scenes outside the
        window are dropped from the ring only when room is needed, so prepared
        frames are never evicted just to prepare a farther scene.

        Args:
            scene_index: Index into the timeline's derived scenes.

        Raises:
            IndexError: When ``scene_index`` is not a scene of the timeline.
        """
        scenes = self._scenes()
        if not 0 <= scene_index < len(scenes):
            raise IndexError(f"scene {scene_index} outside the timeline's {len(scenes)} scenes")
        depth = max(1, self.options.prepared_scenes)
        window = [
            self._scene_frames(scenes, index) for index in range(scene_index, min(scene_index + depth, len(scenes)))
        ]
        target = {f for frames in window for f in frames}
        for frames in window:
            if self._fill(frames, target):
                self._prepared_scenes += 1

    def prepare_under_pointer(self, f: int) -> None:
        """Prepare only the frames of the scene containing ``f`` into the ring.

        This is the scrubbing policy: while the pointer moves, only the scene it
        sits on is prepared, never the neighbours. The scene is found with
        :func:`~vicp.core.scene_graph.get_scene_info` over a
        :class:`~vicp.core.scene_graph.ScenePlan` built from the timeline's
        derived scenes. Frames from ``f`` forward are prepared first, then the
        rest of the scene, up to the ring's capacity; nothing is prepared when
        ``f`` is outside every scene.

        Args:
            f: Frame index; must lie in ``[start, end]``.

        Raises:
            ValueError: When ``f`` is outside the preview range.
        """
        if not self.start <= f <= self.end:
            raise ValueError(f"frame {f} outside preview range [{self.start}, {self.end}]")
        scenes = self._scenes()
        info = get_scene_info(self._scene_plan(scenes), f / self.compositor.tl.fps) if scenes else {}
        index = info.get("index")
        if not isinstance(index, int):
            return
        frames = self._scene_frames(scenes, index)
        # f is both in the range and in the scene, so the clamped scene always has frames.
        pivot = min(max(f, frames[0]), frames[-1])
        ordered = [g for g in frames if g >= pivot] + [g for g in frames if g < pivot]
        if self._fill(ordered, set(frames)):
            self._prepared_scenes += 1

    def frames(self) -> Iterator[Image.Image]:
        """Yield every frame of the range in order, honouring ``step``."""
        for f in range(self.start, self.end + 1, self.step):
            yield self.frame(f)

    def seek(self, f: int) -> Image.Image:
        """Move the cursor to ``f`` (clamped to the range), return that frame and prepare its scene.

        With ``prepared_scenes`` greater than 0 the scene under the new cursor is
        prepared afterwards (see :meth:`prepare_under_pointer`); with the default
        0 the seek only draws the frame and prefetches.
        """
        self._cursor = min(max(f, self.start), self.end)
        img = self.frame(self._cursor)
        if self.options.prepared_scenes > 0:
            self.prepare_under_pointer(self._cursor)
        return img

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
        counts frames stored in the ring, ``evictions`` the ring entries
        dropped (because it was full, or to make room for the scene being
        prepared), ``prepared_scenes`` the scene trees that stored at least one
        frame and ``reused`` the prepared frames served as the stored image
        object, counted only while ``reuse_pixels`` is on.
        """
        return {
            "hits": self._hits,
            "misses": self._misses,
            "rendered": self._rendered,
            "prepared": self._prepared_count,
            "evictions": self._evictions,
            "prepared_scenes": self._prepared_scenes,
            "reused": self._reused,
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

    def _prepare_frame(self, f: int) -> bool:
        """Store ``f`` in the ring when it is enabled and lacks it; returns whether it stored one.

        The range has already been checked. A full ring gives up its oldest
        entry (an eviction) so the ring always behaves as a moving window.
        """
        if self._prepared.maxlen == 0 or f in self._cache or any(g == f for g, _ in self._prepared):
            return False
        if len(self._prepared) == self._prepared.maxlen:
            self._evictions += 1
        self._prepared.append((f, self._render(f)))
        self._prepared_count += 1
        self._rendered += 1
        return True

    def _prefetch(self, anchor: int) -> None:
        """Prepare the ``prefetch`` frames after ``anchor`` along the cursor stride."""
        for k in range(1, self.options.prefetch + 1):
            f = anchor + k * self.step
            if f > self.end:
                break
            self.prepare(f)

    def _scenes(self) -> list[TimelineScene]:
        """The timeline's derived scenes, or none for a stand-in timeline without a scene model."""
        tl = self.compositor.tl
        if not all(hasattr(tl, attr) for attr in ("scenes", "layers", "fps", "duration_f")):
            return []
        return derived_scenes(tl)

    def _scene_plan(self, scenes: list[TimelineScene]) -> ScenePlan:
        """The derived scenes as a :class:`ScenePlan`, so :func:`get_scene_info` can locate one.

        ``TimelineScene`` ranges are half-open in frames while a ``Scene`` is
        inclusive in seconds, so a scene ends on its last frame and starts on
        its first: the frame after it falls outside (or into the next scene).
        Scenes are placed at their absolute position, gaps included.
        """
        fps = self.compositor.tl.fps
        placed = [
            Scene(scene.name or f"scene_{index + 1}", scene.start_f / fps, (scene.end_f - 1) / fps)
            for index, scene in enumerate(scenes)
        ]
        return ScenePlan(scenes=placed, total_s=placed[-1].end_s if placed else 0.0)

    def _scene_frames(self, scenes: list[TimelineScene], scene_index: int) -> list[int]:
        """The scene's frames that lie inside the preview range, ascending."""
        scene = scenes[scene_index]
        return list(range(max(self.start, scene.start_f), min(self.end + 1, scene.end_f)))

    def _fill(self, frames: list[int], target: set[int]) -> int:
        """Prepare ``frames`` into the ring, never past its capacity; returns how many were stored.

        Frames already cached or prepared are skipped. Entries outside
        ``target`` are dropped only when room is needed, so frames prepared for
        another purpose survive while there is space.
        """
        stored = 0
        for f in frames:
            if f in self._cache or any(g == f for g, _ in self._prepared):
                continue
            if len(self._prepared) == self._prepared.maxlen:
                stale = next((entry for entry in self._prepared if entry[0] not in target), None)
                if stale is None:
                    break
                self._prepared.remove(stale)
                self._evictions += 1
            # The checks above leave room and guarantee f is absent, so it is stored.
            stored += self._prepare_frame(f)
        return stored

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
