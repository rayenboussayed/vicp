"""Tests for the deterministic frame(t) page protocol (``vicp.core.frame_protocol``)."""

from __future__ import annotations

import math

import pytest

from vicp.core.frame_protocol import (
    FilmPage,
    FrameRequest,
    frame_requests,
    host_clock_prelude,
    parse_page_protocol,
    sample_requests,
    validate_request,
)


def test_parse_page_protocol_full() -> None:
    html = "<script>window.film = { width: 1080, height: 1920, duration: 12.5, ready: true };</script>"
    assert parse_page_protocol(html) == FilmPage(width=1080, height=1920, duration_s=12.5, ready=True)


def test_parse_page_protocol_defaults_when_absent() -> None:
    page = parse_page_protocol("<html><body>no stage here</body></html>")
    assert page == FilmPage(width=1920, height=1080, duration_s=0.0, ready=False)


def test_parse_page_protocol_partial_keeps_defaults() -> None:
    page = parse_page_protocol("<script>window.film = { duration: 3.25 };</script>")
    assert page.width == 1920
    assert page.height == 1080
    assert page.duration_s == 3.25
    assert page.ready is False


def test_parse_page_protocol_tolerates_layout_and_quotes() -> None:
    html = """
    <script>
      window.film = {
        "title": "demo",
        min_width: 10,
        "width": "1280",
        height: 720,
        duration: '4.5',
        ready: false,
      };
    </script>
    """
    page = parse_page_protocol(html)
    assert page == FilmPage(width=1280, height=720, duration_s=4.5, ready=False)


def test_parse_page_protocol_accepts_bare_film_and_numeric_ready() -> None:
    page = parse_page_protocol("<script>film = { width: 640, ready: 1 }</script>")
    assert page.width == 640
    assert page.ready is True


def test_parse_page_protocol_ignores_lookalike_assignments() -> None:
    html = "<script>myfilm = { width: 64 }; window.film = { width: 320, duration: 1 };</script>"
    page = parse_page_protocol(html)
    assert page.width == 320
    assert page.duration_s == 1.0


def test_frame_requests_one_per_frame() -> None:
    reqs = frame_requests(1.0, 30.0)
    assert len(reqs) == 30
    assert reqs[0] == FrameRequest(t=0.0, how="export", index=0)
    assert [req.index for req in reqs] == list(range(30))
    assert reqs[-1].t == pytest.approx(29 / 30)
    assert all(req.how == "export" for req in reqs)


def test_frame_requests_carries_how() -> None:
    assert all(req.how == "preview" for req in frame_requests(0.5, 10.0, how="preview"))


def test_frame_requests_fractional_duration_stays_inside() -> None:
    reqs = frame_requests(0.1, 30.0)
    assert len(reqs) == 3  # 0.1 * 30 is 3.0000000000000004 - the float guard absorbs it
    assert all(0.0 <= req.t <= 0.1 for req in reqs)


def test_frame_requests_empty_for_non_positive_or_non_finite() -> None:
    assert frame_requests(0.0, 30.0) == []
    assert frame_requests(-1.0, 30.0) == []
    assert frame_requests(1.0, 0.0) == []
    assert frame_requests(1.0, -30.0) == []
    assert frame_requests(math.nan, 30.0) == []
    assert frame_requests(1.0, math.inf) == []


def test_sample_requests_evenly_spaced_inclusive() -> None:
    reqs = sample_requests(10.0, 5)
    assert [req.t for req in reqs] == pytest.approx([0.0, 2.5, 5.0, 7.5, 10.0])
    assert [req.index for req in reqs] == [0, 1, 2, 3, 4]
    assert all(req.how == "sample" for req in reqs)


def test_sample_requests_single_and_empty() -> None:
    assert sample_requests(10.0, 1) == [FrameRequest(t=0.0, how="sample", index=0)]
    assert sample_requests(10.0, 0) == []
    assert sample_requests(10.0, -2) == []
    assert sample_requests(-1.0, 3) == []
    assert sample_requests(math.nan, 3) == []


def test_sample_requests_carries_how_and_clamps() -> None:
    reqs = sample_requests(0.0, 3, how="preview")
    assert [req.t for req in reqs] == [0.0, 0.0, 0.0]
    assert all(req.how == "preview" for req in reqs)


def test_host_clock_prelude_pins_time_randomness_and_raf() -> None:
    js = host_clock_prelude()
    for fragment in (
        "FILM_CLOCK",
        "clock.set",
        "clock.flush",
        "performance.now",
        "Date.now",
        "Math.random",
        "requestAnimationFrame",
        "cancelAnimationFrame",
        "1664525",
        "1013904223",
        "4294967296",
    ):
        assert fragment in js


def test_validate_request_accepts_valid() -> None:
    page = FilmPage(width=1920, height=1080, duration_s=5.0, ready=True)
    assert validate_request(FrameRequest(t=0.0, how="export", index=0), page) == []
    assert validate_request(FrameRequest(t=5.0, how="sample", index=12), page) == []
    zero = FilmPage(duration_s=0.0)
    assert validate_request(FrameRequest(t=0.0, how="preview", index=0), zero) == []


def test_validate_request_reports_every_problem() -> None:
    page = FilmPage(width=1920, height=1080, duration_s=2.0, ready=True)
    errors = validate_request(FrameRequest(t=2.5, how="bogus", index=-1), page)
    assert len(errors) == 3
    assert any("outside" in error for error in errors)
    assert any("how" in error for error in errors)
    assert any("index" in error for error in errors)


def test_validate_request_rejects_negative_and_non_finite_t() -> None:
    page = FilmPage(duration_s=2.0)
    for t in (-0.1, math.nan, math.inf, -math.inf):
        errors = validate_request(FrameRequest(t=t, how="export", index=0), page)
        assert len(errors) == 1
        assert "outside" in errors[0]
