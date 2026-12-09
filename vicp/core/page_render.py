"""Deterministic film.html page renderer at frame ``t`` (OpenFilm #2/#3, page execution half).

A film page declares its stage with ``window.film`` and lays its clips out as HTML
(see :mod:`vicp.core.frame_protocol` and :mod:`vicp.core.film_html`). This module
executes such a page without a browser: the document is imported into a
:class:`~vicp.core.schemas.Timeline` and each requested frame is composited by
:class:`~vicp.core.media.compositor.Compositor` as a pure function of its index, so
the same frame always yields the same pixels.

The browser-side half - running the page's own JavaScript under a pinned clock -
is described by :func:`protocol_preamble`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .film_html import film_to_timeline
from .frame_protocol import FilmPage, frame_requests, host_clock_prelude, parse_page_protocol
from .media.compositor import Compositor
from .schemas import Timeline

# Mirrors the grammar of frame_protocol's film-object regex: presence only, no body.
_FILM_DECLARATION_RE: Final[re.Pattern[str]] = re.compile(r"(?:window\s*\.\s*)?(?<![\w$])film\s*=\s*\{")


@dataclass
class PageFrame:
    """One rendered film page frame.

    Attributes:
        index: Frame index actually rendered, after clamping into the page's range.
        t: Frame time in seconds, ``index / fps``.
        image: The composited RGB frame - a ``(height, width, 3)`` uint8 array.
        timeline_summary: Size, rate, duration and layer count of the page's timeline.
    """

    index: int
    t: float
    image: Any
    timeline_summary: dict[str, Any]


def _has_declaration(html: str) -> bool:
    """True when the document declares a ``film = {...}`` stage object."""
    return _FILM_DECLARATION_RE.search(html) is not None


def _page_timeline(html: str, page: FilmPage, *, fps: int, width: int | None, height: int | None) -> Timeline:
    """Import the page as a Timeline sized by its protocol stage (or its viewport when undeclared).

    ``width``/``height`` override the stage size for this render. Layer placement is
    fractional, so resizing the timeline rescales the page proportionally.
    """
    timeline = film_to_timeline(html, fps=fps)
    declared = _has_declaration(html)
    stage_w = width if width is not None else (page.width if declared else timeline.width)
    stage_h = height if height is not None else (page.height if declared else timeline.height)
    if (stage_w, stage_h) == (timeline.width, timeline.height):
        return timeline
    return timeline.model_copy(update={"width": stage_w, "height": stage_h})


def _clamped_index(frame: int, page: FilmPage, timeline: Timeline) -> int:
    """``frame`` clamped into the page's frame range.

    The range is the page's declared duration, or the imported timeline's when the
    page declares none. A Timeline always spans at least one frame, so the range is
    never empty and frame 0 is always valid.
    """
    duration_s = page.duration_s if page.duration_s > 0 else timeline.duration_s
    count = len(frame_requests(duration_s, timeline.fps))
    return max(0, min(frame, count - 1))


def _timeline_summary(tl: Timeline) -> dict[str, Any]:
    """Size, rate, duration and layer count of the timeline behind a page frame."""
    return {
        "width": tl.width,
        "height": tl.height,
        "fps": tl.fps,
        "duration_f": tl.duration_f,
        "duration_s": tl.duration_s,
        "layers": len(tl.layers),
    }


def _resolve_asset(ref: str) -> Path:
    """Resolve a page asset reference as a filesystem path, relative to the working directory."""
    return Path(ref)


def render_page_frame(
    html: str, frame: int, *, fps: int = 30, width: int | None = None, height: int | None = None
) -> PageFrame:
    """Render film page ``html`` at ``frame`` without a browser.

    The page protocol gives the stage and duration; the document is imported as a
    Timeline, drawn by :class:`~vicp.core.media.compositor.Compositor`, and ``frame``
    is clamped into the page's frame range (the imported timeline's range when the
    page declares no duration). Asset references in the page resolve as filesystem
    paths.

    Args:
        html: The film page document.
        frame: Requested frame index.
        fps: Frame rate for the page range and the imported timeline (clamped to 1..120).
        width: Render width in pixels, overriding the page's own.
        height: Render height in pixels, overriding the page's own.

    Returns:
        The clamped :class:`PageFrame` with the composited RGB image and the timeline summary.
    """
    page = parse_page_protocol(html)
    timeline = _page_timeline(html, page, fps=fps, width=width, height=height)
    index = _clamped_index(frame, page, timeline)
    compositor = Compositor(timeline, _resolve_asset)
    try:
        image = compositor.frame(index)
    finally:
        compositor.close()
    return PageFrame(index=index, t=index / timeline.fps, image=image, timeline_summary=_timeline_summary(timeline))


def page_frame_hashes(html: str, frames: list[int], *, fps: int = 30) -> list[str]:
    """SHA-256 of the raw pixels of each requested frame - the determinism check.

    Every frame goes through its own :func:`render_page_frame` call, so no cached
    state can make a repeat look deterministic: two calls with the same page and
    frames return equal hashes, while different frames return different ones
    whenever the picture changes between them.

    Args:
        html: The film page document.
        frames: Frame indices to render, in order.
        fps: Frame rate for the page range and the imported timeline.

    Returns:
        One hex digest per requested frame, in the same order.
    """
    return [hashlib.sha256(render_page_frame(html, frame, fps=fps).image.tobytes()).hexdigest() for frame in frames]


def validate_page(html: str) -> list[str]:
    """Check a film page's protocol declaration, returning readable errors (empty when valid).

    Reports a missing ``window.film`` declaration, a non-positive duration and
    non-positive stage dimensions.
    """
    if not _has_declaration(html):
        return ["missing window.film page protocol"]
    page = parse_page_protocol(html)
    errors: list[str] = []
    if page.duration_s <= 0:
        errors.append(f"duration must be positive, got {page.duration_s!r}")
    if page.width <= 0:
        errors.append(f"width must be positive, got {page.width}")
    if page.height <= 0:
        errors.append(f"height must be positive, got {page.height}")
    return errors


def protocol_preamble() -> str:
    """The JS a host runs before sampling a page frame, plus how a browser executes it.

    A browser loads the page, reads ``window.film``, and for each requested frame
    calls ``FILM_CLOCK.set(index / fps, fps)``, runs the page's queued animation
    callbacks with ``FILM_CLOCK.flush()`` and captures the stage. Prepended to the
    page, :func:`~vicp.core.frame_protocol.host_clock_prelude` makes that sequence
    deterministic: the clock, ``Math.random`` and ``requestAnimationFrame`` all read
    the one frame time instead of the wall clock.
    """
    comment = (
        "// Browser execution: load the page, read window.film, then for each frame\n"
        "// call FILM_CLOCK.set(index / fps, fps), FILM_CLOCK.flush() to run queued\n"
        "// animation callbacks at that time, and capture the stage.\n"
    )
    return comment + host_clock_prelude()
