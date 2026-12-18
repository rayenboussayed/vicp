"""Live web research: a SearXNG instance plus dedicated YouTube/Reddit/HN passes.

The pipeline research stage already searches keyless stock archives; this adds
the web itself - articles, docs and references a script can cite - through a
self-hosted SearXNG JSON endpoint the operator configures, and through
per-source passes that query each site directly. Fetches go through stock
fetching's SSRF-validated opener, so hosts must be reachable at a public
address (a Docker-internal search service is refused by design, exactly like
every other outbound URL in vicp).

Two entry points:

- :func:`web_research` - one SearXNG query, structured hits out.
- :func:`site_research` - dedicated passes for YouTube, Reddit and Hacker
  News, each parsing that site's own public response; a failing pass never
  hides the others. URLs are fixed templates, so only the (encoded) query
  travels.
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Any

from .stock_fetch import _get_json, _get_text

# Fixed upstream endpoints per source: only the (urlencoded) query travels and
# every fetch goes through the SSRF-validated opener.
_SOURCE_URLS: dict[str, str] = {
    "hackernews": "https://hn.algolia.com/api/v1/search?query={query}&hitsPerPage={limit}",
    "reddit": "https://www.reddit.com/search.json?q={query}&limit={limit}",
    "youtube": "https://www.youtube.com/results?search_query={query}",
}


def _fetch_json(url: str) -> Any:
    """Fetch seam (SSRF-validated); tests monkeypatch this module attribute."""
    return _get_json(url)


def _fetch_text(url: str) -> str:
    """HTML fetch seam (SSRF-validated); tests monkeypatch this module attribute."""
    return _get_text(url)


def web_research(
    query: str, *, base_url: str | None, limit: int = 5, engines: list[str] | None = None
) -> dict[str, Any]:
    """Search the web for ``query`` via ``{base_url}/search?format=json``.

    ``engines`` optionally restricts the SearXNG engines queried (e.g.
    ``["bing", "duckduckgo"]`` for general web, or a news/video engine the
    instance exposes by name); omitted, the instance's defaults apply.

    Returns ``{"ok": True, "query": ..., "hits": [{title, url, snippet, engine}]}``
    or ``{"ok": False, "error": ..., "hits": []}`` - never raises for transport
    or shape problems, so callers can note the failure and continue honestly.
    """
    limit = max(0, limit)
    base = (base_url or "").rstrip("/")
    if not base:
        return {"ok": False, "error": "web research needs a SearXNG base URL", "hits": []}
    params: dict[str, str] = {"q": query, "format": "json", "pageno": "1"}
    if engines:
        params["engines"] = ",".join(engines)
    url = base + "/search?" + urllib.parse.urlencode(params, errors="replace")
    try:
        data = _fetch_json(url)
    except (OSError, ValueError, RecursionError) as exc:  # RecursionError: deeply nested hostile JSON
        return {"ok": False, "error": f"web search failed: {exc}", "hits": []}
    results = data.get("results") if isinstance(data, dict) else None
    hits = [
        {
            "title": str(item.get("title") or ""),
            "url": str(item.get("url") or ""),
            "snippet": str(item.get("content") or ""),
            "engine": str(item.get("engine") or ""),
        }
        for item in (results if isinstance(results, list) else [])[:limit]
        if isinstance(item, dict)
    ]
    return {"ok": True, "query": query, "hits": hits}


def _hit(title: str, url: str, snippet: str, source: str) -> dict[str, str]:
    return {"title": title, "url": url, "snippet": snippet, "engine": source}


def _hackernews_hits(data: Any, limit: int) -> list[dict[str, str]]:
    """Hits from HN's Algolia API: story title/url, or the item page as fallback."""
    raw = data.get("hits") if isinstance(data, dict) else None
    items = raw if isinstance(raw, list) else []
    hits: list[dict[str, str]] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        object_id = item.get("objectID")
        fallback = f"https://news.ycombinator.com/item?id={object_id}" if object_id else ""
        hits.append(
            _hit(
                str(item.get("title") or item.get("story_title") or ""),
                str(item.get("url") or item.get("story_url") or fallback),
                str(item.get("story_text") or item.get("comment_text") or ""),
                "hackernews",
            )
        )
    return hits


def _reddit_hits(data: Any, limit: int) -> list[dict[str, str]]:
    """Hits from Reddit's search JSON: listing children carry title/url/selftext."""
    payload = data.get("data") if isinstance(data, dict) else None
    raw = payload.get("children") if isinstance(payload, dict) else None
    children = raw if isinstance(raw, list) else []
    hits: list[dict[str, str]] = []
    for child in children[:limit]:
        item = child.get("data") if isinstance(child, dict) else None
        if not isinstance(item, dict):
            continue
        hits.append(
            _hit(
                str(item.get("title") or ""),
                str(item.get("url") or ""),
                str(item.get("selftext") or ""),
                "reddit",
            )
        )
    return hits


def _runs_text(node: Any) -> str:
    """Join a YouTube ``{runs: [{text}]}`` snippet into plain text."""
    runs = node.get("runs") if isinstance(node, dict) else None
    if not isinstance(runs, list):  # a hostile page may put anything here
        return ""
    return "".join(str(run.get("text") or "") for run in runs if isinstance(run, dict))


def _youtube_hits(html: str, limit: int) -> list[dict[str, str]]:
    """Hits from the search page's embedded ytInitialData: every videoRenderer.

    The JSON blob is located once and decoded with ``raw_decode`` (linear in the
    page, unlike a lazy regex over the whole document), and the tree is walked
    with an explicit stack so hostile nesting cannot exhaust the interpreter.
    """
    marker = html.find("ytInitialData")
    start = html.find("{", marker) if marker >= 0 else -1
    if start < 0:
        raise ValueError("youtube page has no ytInitialData")
    data, _end = json.JSONDecoder().raw_decode(html[start:])
    hits: list[dict[str, str]] = []
    stack: list[Any] = [data]
    while stack and len(hits) < limit:
        node = stack.pop()
        if isinstance(node, dict):
            video = node.get("videoRenderer")
            if isinstance(video, dict):
                video_id = str(video.get("videoId") or "")
                url = f"https://www.youtube.com/watch?v={video_id}" if video_id else ""
                hits.append(
                    _hit(_runs_text(video.get("title")), url, _runs_text(video.get("descriptionSnippet")), "youtube")
                )
                continue
            stack.extend(reversed(list(node.values())))  # keep document order with a LIFO stack
        elif isinstance(node, list):
            stack.extend(reversed(node))
    return hits


def site_research(query: str, *, sources: list[str] | None = None, limit: int = 5) -> dict[str, Any]:
    """Search individual sites with dedicated passes (default: all of them).

    ``sources`` names passes from ``youtube``, ``reddit`` and ``hackernews``.
    Each pass parses that site's own public response; a failing pass is
    reported but never hides the others. Returns ``{"ok": bool, "query": ...,
    "hits": [...]}`` with an ``errors`` list when any pass failed.
    """
    limit = max(0, limit)
    names = list(_SOURCE_URLS) if sources is None else list(sources)
    hits: list[dict[str, str]] = []
    errors: list[str] = []
    for name in names:
        template = _SOURCE_URLS.get(name) if isinstance(name, str) else None
        if template is None:
            errors.append(f"unknown web source {name!r} (choose from {', '.join(_SOURCE_URLS)})")
            continue
        url = template.format(query=urllib.parse.quote_plus(query, errors="replace"), limit=limit)
        try:
            if name == "youtube":
                pass_hits = _youtube_hits(_fetch_text(url), limit)
            else:
                data = _fetch_json(url)
                pass_hits = _hackernews_hits(data, limit) if name == "hackernews" else _reddit_hits(data, limit)
        except (OSError, ValueError, RecursionError) as exc:
            errors.append(f"{name} search failed: {exc}")
            continue
        hits.extend(pass_hits)
    outcome: dict[str, Any] = {"ok": not errors, "query": query, "hits": hits}
    if errors:
        outcome["errors"] = errors
    return outcome
