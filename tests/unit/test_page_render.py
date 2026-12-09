"""The film.html page renderer: frame rendering, clamping, determinism and validation."""

from __future__ import annotations

from vicp.core.film_html import timeline_to_film_html
from vicp.core.page_render import (
    PageFrame,
    page_frame_hashes,
    protocol_preamble,
    render_page_frame,
    validate_page,
)
from vicp.core.schemas import Layer, TextSource, Timeline

W, H, FPS = 160, 90, 30


def _timeline() -> Timeline:
    """A tiny two-layer Timeline whose second layer starts halfway, so frames differ."""
    return Timeline(
        fps=FPS,
        width=W,
        height=H,
        duration_f=30,
        background="#000000",
        layers=[
            Layer(id="first", start_f=0, end_f=30, source=TextSource(text="one")),
            Layer(id="late", start_f=15, end_f=30, source=TextSource(text="two")),
        ],
    )


def _page(duration: float | None = None, width: int = W, height: int = H) -> str:
    """The exported page plus its ``window.film`` stage declaration."""
    tl = _timeline()
    duration = tl.duration_s if duration is None else duration
    declaration = (
        f"<script>window.film = {{ width: {width}, height: {height}, duration: {duration}, ready: true }};</script>"
    )
    return timeline_to_film_html(tl).replace("</head>", declaration + "</head>")


def test_exported_page_renders_at_the_film_size() -> None:
    frame = render_page_frame(timeline_to_film_html(_timeline()), 0)
    assert isinstance(frame, PageFrame)
    assert frame.image.shape == (H, W, 3)
    assert (frame.index, frame.t) == (0, 0.0)
    summary = frame.timeline_summary
    assert (summary["width"], summary["height"], summary["fps"]) == (W, H, FPS)
    assert summary["layers"] == 2


def test_page_stage_size_comes_from_the_protocol() -> None:
    assert render_page_frame(_page(width=32, height=20), 0).image.shape == (20, 32, 3)


def test_frame_is_clamped_into_the_page_range() -> None:
    html = _page(duration=1.0)  # 30 frames: 0..29
    assert render_page_frame(html, 999).index == 29
    assert render_page_frame(html, -5).index == 0
    assert render_page_frame(html, 12).t == 12 / FPS


def test_hashes_are_deterministic_and_differ_between_frames() -> None:
    html = _page()
    first = page_frame_hashes(html, [0, 15])
    second = page_frame_hashes(html, [0, 15])
    assert first == second
    assert first[0] != first[1]
    assert page_frame_hashes(html, []) == []


def test_width_and_height_override_the_canvas() -> None:
    html = _page()
    wide = render_page_frame(html, 0, width=32)
    assert wide.image.shape == (H, 32, 3)
    assert wide.timeline_summary["width"] == 32
    assert render_page_frame(html, 0, height=20).image.shape == (20, W, 3)


def test_validate_page_reports_malformed_pages() -> None:
    assert validate_page(_page()) == []
    missing = validate_page("<html><body>no stage here</body></html>")
    assert len(missing) == 1 and "missing" in missing[0]
    broken = validate_page("<script>window.film = { width: 0, height: 0, duration: 0 };</script>")
    assert len(broken) == 3
    assert sum("duration" in error for error in broken) == 1
    assert sum("width" in error for error in broken) == 1
    assert sum("height" in error for error in broken) == 1


def test_empty_page_renders_frame_zero() -> None:
    frame = render_page_frame("", 5)
    assert (frame.index, frame.t) == (0, 0.0)
    assert frame.image.shape == (1080, 1920, 3)
    assert frame.timeline_summary["layers"] == 0


def test_protocol_preamble_documents_the_browser_and_pins_the_clock() -> None:
    js = protocol_preamble()
    assert js.startswith("//")
    for fragment in ("FILM_CLOCK", "clock.set", "requestAnimationFrame", "Math.random"):
        assert fragment in js
