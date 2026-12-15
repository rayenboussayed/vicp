"""Web research over a configured SearXNG: shaping, limits and failure honesty."""

from __future__ import annotations

from typing import Any

import pytest

from vicp.core import web_research as wr


def test_fetch_seam_delegates_to_stock_fetcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wr, "_get_json", lambda url: {"results": [], "url": url})
    assert wr._fetch_json("https://s.example/search")["url"] == "https://s.example/search"


def test_web_research_needs_a_base_url() -> None:
    assert wr.web_research("earth", base_url=None) == {
        "ok": False,
        "error": "web research needs a SearXNG base URL",
        "hits": [],
    }
    assert wr.web_research("earth", base_url="")["ok"] is False


def test_web_research_shapes_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(url: str) -> Any:
        seen.append(url)
        return {
            "results": [
                {"title": "Earth", "url": "https://example.com/e", "content": "Blue marble", "engine": "bing"},
                {},
            ]
        }

    monkeypatch.setattr(wr, "_fetch_json", fake)
    out = wr.web_research("earth", base_url="https://search.example/", limit=5)
    assert out["ok"] is True and out["query"] == "earth"
    assert seen == ["https://search.example/search?q=earth&format=json&pageno=1"]
    assert out["hits"][0] == {
        "title": "Earth",
        "url": "https://example.com/e",
        "snippet": "Blue marble",
        "engine": "bing",
    }
    assert out["hits"][1] == {"title": "", "url": "", "snippet": "", "engine": ""}  # missing fields default


def test_web_research_engines_param(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(url: str) -> Any:
        seen.append(url)
        return {"results": []}

    monkeypatch.setattr(wr, "_fetch_json", fake)
    out = wr.web_research("earth", base_url="https://s.example", engines=["bing", "duckduckgo"])
    assert out["ok"] is True
    assert seen == ["https://s.example/search?q=earth&format=json&pageno=1&engines=bing%2Cduckduckgo"]


def test_web_research_limit_and_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wr, "_fetch_json", lambda _url: {"results": [{"title": "a"}, {"title": "b"}]})
    assert len(wr.web_research("q", base_url="https://s.example", limit=1)["hits"]) == 1
    monkeypatch.setattr(wr, "_fetch_json", lambda _url: {})
    assert wr.web_research("q", base_url="https://s.example")["hits"] == []


def test_web_research_failures_are_structured(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_value(_url: str) -> Any:
        raise ValueError("bad json")

    monkeypatch.setattr(wr, "_fetch_json", raise_value)
    out = wr.web_research("q", base_url="https://s.example")
    assert out["ok"] is False and "web search failed" in out["error"] and out["hits"] == []

    def raise_oserror(_url: str) -> Any:
        raise OSError("network down")

    monkeypatch.setattr(wr, "_fetch_json", raise_oserror)
    assert wr.web_research("q", base_url="https://s.example")["ok"] is False
