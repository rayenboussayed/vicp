"""Live web research over a SearXNG instance (OpenMontage research stage).

The pipeline research stage already searches keyless stock archives; this adds
the web itself - articles, docs and references a script can cite - through a
self-hosted SearXNG JSON endpoint the operator configures. Fetches go through
stock fetching's SSRF-validated opener, so the instance must be reachable at a
public address (a Docker-internal search service is refused by design, exactly
like every other outbound URL in vicp).

Deliberately narrow: one configured endpoint, one query, structured hits out.
Multi-source fan-out (separate YouTube/Reddit/Hacker News passes) stays future
work; SearXNG already aggregates engines behind the single JSON response.
"""

from __future__ import annotations

import urllib.parse
from typing import Any

from .stock_fetch import _get_json


def _fetch_json(url: str) -> Any:
    """Fetch seam (SSRF-validated); tests monkeypatch this module attribute."""
    return _get_json(url)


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
    base = (base_url or "").rstrip("/")
    if not base:
        return {"ok": False, "error": "web research needs a SearXNG base URL", "hits": []}
    params: dict[str, str] = {"q": query, "format": "json", "pageno": "1"}
    if engines:
        params["engines"] = ",".join(engines)
    url = base + "/search?" + urllib.parse.urlencode(params)
    try:
        data = _fetch_json(url)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"web search failed: {exc}", "hits": []}
    hits = [
        {
            "title": str(item.get("title") or ""),
            "url": str(item.get("url") or ""),
            "snippet": str(item.get("content") or ""),
            "engine": str(item.get("engine") or ""),
        }
        for item in (data.get("results") or [])[:limit]
    ]
    return {"ok": True, "query": query, "hits": hits}
