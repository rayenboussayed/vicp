"""Deterministic ``frame(t)`` page protocol (OpenFilm parity, host side).

A film page is any HTML document that declares its stage as a flat JS object::

    window.film = { width: 1920, height: 1080, duration: 12.5, ready: true };

The host parses that declaration, turns a duration into the frame requests it
wants (every frame for an export, a few even samples for a preview), validates
each request against the page, and injects :func:`host_clock_prelude` so the
page's clock, randomness and animation callbacks all read one deterministic
frame time instead of the wall clock. Pure Python: no browser, no framework.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Final

_DEFAULT_WIDTH: Final[int] = 1920
_DEFAULT_HEIGHT: Final[int] = 1080
_FRAME_HOWS: Final[frozenset[str]] = frozenset({"sample", "preview", "export"})

# A flat object body only: values nested in braces are outside the protocol.
_FILM_OBJECT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:window\s*\.\s*)?(?<![\w$])film\s*=\s*\{(?P<body>[^{}]*)\}", re.DOTALL
)
# (?<![\w$]) keeps ``min_width`` or ``total_duration`` from answering for ``width``/``duration``.
_WIDTH_RE: Final[re.Pattern[str]] = re.compile(r"""(?<![\w$])["']?width["']?\s*:\s*["']?(\d+)""")
_HEIGHT_RE: Final[re.Pattern[str]] = re.compile(r"""(?<![\w$])["']?height["']?\s*:\s*["']?(\d+)""")
_DURATION_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![\w$])["']?duration["']?\s*:\s*["']?([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"""
)
_READY_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![\w$])["']?ready["']?\s*:\s*["']?(true|false|1|0)\b""", re.IGNORECASE
)


@dataclass
class FilmPage:
    """The stage a film page declares through ``window.film``."""

    width: int = _DEFAULT_WIDTH
    height: int = _DEFAULT_HEIGHT
    duration_s: float = 0.0
    ready: bool = False


@dataclass
class FrameRequest:
    """One frame to ask a film page for: a time, a purpose and a frame index."""

    t: float
    how: str
    index: int


def parse_page_protocol(html: str) -> FilmPage:
    """Read the ``window.film`` declaration out of a film page's HTML.

    Keys may be quoted or bare and the object may span lines. Missing or
    unparseable fields keep the defaults (1920x1080, zero duration, not ready),
    so a half-built page still yields a usable plan. No declaration at all
    returns the same defaults.
    """
    page = FilmPage()
    match = _FILM_OBJECT_RE.search(html)
    if match is None:
        return page
    body = match.group("body")
    if (width := _WIDTH_RE.search(body)) is not None:
        page.width = int(width.group(1))
    if (height := _HEIGHT_RE.search(body)) is not None:
        page.height = int(height.group(1))
    if (duration := _DURATION_RE.search(body)) is not None:
        page.duration_s = float(duration.group(1))
    if (ready := _READY_RE.search(body)) is not None:
        page.ready = ready.group(1).lower() in {"true", "1"}
    return page


def frame_requests(duration_s: float, fps: float, how: str = "export") -> list[FrameRequest]:
    """One request per frame of ``duration_s`` at ``fps``, with ``t = index / fps``.

    The count is ``ceil(duration_s * fps)`` with a float guard, so a duration
    that lands a hair above a whole frame does not gain an extra one, and every
    ``t`` is clamped to ``duration_s``. Non-positive or non-finite inputs yield
    no requests.
    """
    if not (math.isfinite(duration_s) and math.isfinite(fps)) or duration_s <= 0.0 or fps <= 0.0:
        return []
    count = max(1, math.ceil(duration_s * fps - 1e-9))
    return [FrameRequest(t=min(index / fps, duration_s), how=how, index=index) for index in range(count)]


def sample_requests(duration_s: float, samples: int, how: str = "sample") -> list[FrameRequest]:
    """``samples`` requests evenly spaced over ``[0, duration_s]``, endpoints included.

    One sample is the first frame (``t = 0``); with two or more the first is
    ``0`` and the last is ``duration_s``. Non-positive ``samples``, a negative
    or non-finite duration yields no requests.
    """
    if samples <= 0 or duration_s < 0.0 or not math.isfinite(duration_s):
        return []
    if samples == 1:
        return [FrameRequest(t=0.0, how=how, index=0)]
    step = duration_s / (samples - 1)
    return [FrameRequest(t=min(index * step, duration_s), how=how, index=index) for index in range(samples)]


def host_clock_prelude() -> str:
    """A JS prelude that pins the page clock, randomness and rAF to ``FILM_CLOCK``.

    Defines ``globalThis.FILM_CLOCK`` with ``t`` (seconds), ``frame``, ``fps``
    and a seeded LCG behind ``Math.random``. Call ``FILM_CLOCK.set(t)`` before
    sampling a frame: it updates the clock and rewinds the random stream, so the
    same frame rendered twice is identical. ``performance.now`` and ``Date.now``
    read the clock, and ``requestAnimationFrame`` callbacks are queued until
    ``FILM_CLOCK.flush()`` runs them with the frame time - never a real refresh
    loop and never the wall clock.
    """
    return """(() => {
  "use strict";
  const clock = (globalThis.FILM_CLOCK = Object.assign(
    { t: 0, frame: 0, fps: 30, seed: 123456789 },
    globalThis.FILM_CLOCK || {},
  ));
  let state = clock.seed >>> 0;
  const lcg = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  let nextId = 1;
  const queued = new Map();
  clock.set = (t, fps) => {
    clock.t = t;
    if (typeof fps === "number") clock.fps = fps;
    clock.frame = Math.round(clock.t * clock.fps);
    state = clock.seed >>> 0;
  };
  clock.flush = () => {
    const due = [...queued.values()];
    queued.clear();
    for (const cb of due) cb(clock.t * 1000);
  };
  const epoch = Date.UTC(2024, 0, 1);
  performance.now = () => clock.t * 1000;
  Date.now = () => epoch + Math.round(clock.t * 1000);
  Math.random = lcg;
  globalThis.requestAnimationFrame = (cb) => {
    const id = nextId++;
    queued.set(id, cb);
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => queued.delete(id);
})();"""


def validate_request(req: FrameRequest, page: FilmPage) -> list[str]:
    """Return one message per problem with ``req`` against ``page`` (empty when valid).

    A request is valid when ``t`` is finite and inside ``[0, page.duration_s]``,
    ``how`` is one of ``sample``/``preview``/``export`` and ``index`` is not
    negative.
    """
    errors: list[str] = []
    if not math.isfinite(req.t) or req.t < 0.0 or req.t > page.duration_s:
        errors.append(f"t={req.t!r} is outside [0, {page.duration_s!r}]")
    if req.how not in _FRAME_HOWS:
        errors.append(f"unknown how {req.how!r}; expected one of {', '.join(sorted(_FRAME_HOWS))}")
    if req.index < 0:
        errors.append(f"index must be >= 0, got {req.index}")
    return errors
