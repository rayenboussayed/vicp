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


def test_text_fetch_seam_delegates_to_stock_fetcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wr, "_get_text", lambda url: f"page {url}")
    assert wr._fetch_text("https://x.example") == "page https://x.example"


def test_site_research_hackernews(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(url: str) -> Any:
        seen.append(url)
        return {
            "hits": [
                {
                    "title": "Show HN: Vicp",
                    "url": "https://example.com/v",
                    "story_text": "video engine",
                    "objectID": "1",
                },
                {"story_title": "Ask HN: No URL", "objectID": "2"},
                {"title": "No id either"},
                "junk entry",
                {"title": "Dropped by limit"},
            ]
        }

    monkeypatch.setattr(wr, "_fetch_json", fake)
    out = wr.site_research("video", sources=["hackernews"], limit=4)
    assert seen == ["https://hn.algolia.com/api/v1/search?query=video&hitsPerPage=4"]
    assert out == {
        "ok": True,
        "query": "video",
        "hits": [
            {
                "title": "Show HN: Vicp",
                "url": "https://example.com/v",
                "snippet": "video engine",
                "engine": "hackernews",
            },
            {
                "title": "Ask HN: No URL",
                "url": "https://news.ycombinator.com/item?id=2",
                "snippet": "",
                "engine": "hackernews",
            },
            {"title": "No id either", "url": "", "snippet": "", "engine": "hackernews"},
        ],
    }


def test_site_research_reddit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        wr,
        "_fetch_json",
        lambda _url: {
            "data": {
                "children": [
                    {"data": {"title": "T", "url": "https://r/t", "selftext": "body"}},
                    {"data": {"title": "Second"}},
                    {"nope": 1},
                    "not a dict",
                ]
            }
        },
    )
    out = wr.site_research("q", sources=["reddit"], limit=3)
    assert out["hits"] == [
        {"title": "T", "url": "https://r/t", "snippet": "body", "engine": "reddit"},
        {"title": "Second", "url": "", "snippet": "", "engine": "reddit"},
    ]
    assert out["ok"] is True


def _youtube_html() -> str:
    import json

    data = {
        "contents": {
            "empty": {},
            "blank": [],
            "text": "node",
            "items": [
                {
                    "videoRenderer": {
                        "videoId": "abc123",
                        "title": {"runs": [{"text": "First video"}]},
                        "descriptionSnippet": {"runs": [{"text": "about "}, {"text": "things"}]},
                    }
                },
                {"videoRenderer": {"videoId": "def456", "title": {"runs": 5}}},  # hostile: runs is not a list
            ],
        }
    }
    return f"<html><script>var ytInitialData = {json.dumps(data)};</script></html>"


def test_site_research_youtube(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(url: str) -> str:
        seen.append(url)
        return _youtube_html()

    monkeypatch.setattr(wr, "_fetch_text", fake)
    out = wr.site_research("cats & dogs", sources=["youtube"], limit=2)
    assert seen == ["https://www.youtube.com/results?search_query=cats+%26+dogs"]
    assert out["hits"] == [
        {
            "title": "First video",
            "url": "https://www.youtube.com/watch?v=abc123",
            "snippet": "about things",
            "engine": "youtube",
        },
        {"title": "", "url": "https://www.youtube.com/watch?v=def456", "snippet": "", "engine": "youtube"},
    ]


def test_site_research_passes_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_json(url: str) -> Any:
        if "reddit" in url:
            raise OSError("network down")
        return {"hits": [{"title": "HN"}]}

    monkeypatch.setattr(wr, "_fetch_json", fake_json)
    monkeypatch.setattr(wr, "_fetch_text", lambda _url: "no embedded data here")
    out = wr.site_research("q")  # default: every source
    assert out["ok"] is False
    assert [hit["engine"] for hit in out["hits"]] == ["hackernews"]
    assert len(out["errors"]) == 2  # reddit transport + youtube parse
    assert any("reddit search failed" in error for error in out["errors"])
    assert any("youtube search failed" in error for error in out["errors"])


def test_site_research_unknown_source() -> None:
    out = wr.site_research("q", sources=["vimeo"])
    assert out["ok"] is False and out["hits"] == []
    assert "unknown web source" in out["errors"][0]


def test_hostile_payload_shapes_are_structured(monkeypatch: pytest.MonkeyPatch) -> None:
    for payload in (None, [], {"results": {}}, {"results": "x"}, {"results": [1, "s"]}):
        monkeypatch.setattr(wr, "_fetch_json", lambda _url, payload=payload: payload)
        out = wr.web_research("q", base_url="https://s.example")
        assert out["ok"] is True and out["hits"] == []
    for payload in (None, [], {"hits": {}}, {"hits": 5}, {"hits": ["x"]}):
        monkeypatch.setattr(wr, "_fetch_json", lambda _url, payload=payload: payload)
        out = wr.site_research("q", sources=["hackernews"])
        assert out["ok"] is True and out["hits"] == []
    for payload in (None, {"data": {"children": {}}}, {"data": []}):
        monkeypatch.setattr(wr, "_fetch_json", lambda _url, payload=payload: payload)
        assert wr.site_research("q", sources=["reddit"])["hits"] == []


def test_deeply_nested_youtube_payload_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    deep = "[" * 5000 + "]" * 5000  # deeper than the interpreter's recursion limit
    monkeypatch.setattr(wr, "_fetch_text", lambda _url: f"ytInitialData = {deep};")
    out = wr.site_research("q", sources=["youtube"])
    assert isinstance(out, dict) and out["hits"] == []


def test_empty_sources_means_no_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(_url: str) -> Any:
        raise AssertionError("no pass should run")

    monkeypatch.setattr(wr, "_fetch_json", explode)
    monkeypatch.setattr(wr, "_fetch_text", explode)
    assert wr.site_research("q", sources=[]) == {"ok": True, "query": "q", "hits": []}


def test_negative_limit_yields_no_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two entries on purpose: a raw [:-1] slice would wrongly keep one.
    monkeypatch.setattr(
        wr,
        "_fetch_json",
        lambda _url: {"results": [{"title": "a"}, {"title": "b"}], "hits": [{"title": "c"}, {"title": "d"}]},
    )
    assert wr.web_research("q", base_url="https://s.example", limit=-1)["hits"] == []
    monkeypatch.setattr(wr, "_fetch_text", lambda _url: _youtube_html())
    assert wr.site_research("q", sources=["hackernews", "youtube"], limit=-1)["hits"] == []
