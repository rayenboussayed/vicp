"""Integration tests for /api/editors endpoints."""

from __future__ import annotations

from vicp.core.service import Service


def test_editors_endpoints() -> None:
    Service.__new__(Service)
    # minimal service not started; endpoints are pure core wrappers except lifespan.
    # Use a lightweight app by monkeypatching: create_app requires svc.start/stop.
    # Instead test the router handlers directly.
    from vicp.server.web.editors import (
        FilmBody,
        RiskBody,
        get_profile_endpoint,
        list_profiles,
        parse_film_endpoint,
        slideshow_risk_endpoint,
    )

    r = parse_film_endpoint(FilmBody(html="<html><body><section></section></body></html>"))
    assert r["width"] == 1920
    assert list_profiles()
    p = get_profile_endpoint("tiktok")
    assert p["width"] == 1080
    risk = slideshow_risk_endpoint(RiskBody(repetition=1.0))
    assert 0 <= risk["score"] <= 1
