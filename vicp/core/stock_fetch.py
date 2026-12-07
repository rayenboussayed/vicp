"""Keyless stock fetching (OpenMontage #47/#49): NASA and Wikimedia Commons.

Uses only the standard library (urllib) so it works offline-first: the search
functions call public APIs and return canonical URLs; ``download`` streams a
file with a hard size cap. Network failures return structured errors.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_UA = "vicp/0.4 (+https://github.com/rayenboussayed/vicp)"
_TIMEOUT = 30
_ALLOWED_SCHEMES = ("https", "http")


def _validate_url(url: str) -> str:
    """Only allow http(s) URLs; reject file:, ftp: and custom schemes."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    if not parsed.netloc:
        raise ValueError("URL has no host")
    return url


@dataclass
class StockHit:
    source: str
    title: str
    url: str
    thumb: str | None = None
    license: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _get_json(url: str) -> Any:
    req = urllib.request.Request(_validate_url(url), headers={"User-Agent": _UA})  # noqa: S310 - scheme validated
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 - scheme validated above
        return json.loads(resp.read().decode("utf-8"))


def nasa_search(query: str, limit: int = 10) -> list[StockHit]:
    """Search NASA's public image/video library (no key)."""
    url = "https://images-api.nasa.gov/search?" + urllib.parse.urlencode({"q": query, "media_type": "image,video"})
    try:
        data = _get_json(url)
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for item in (data.get("collection", {}) or {}).get("items", [])[:limit]:
        links = (item.get("links") or [{}])[0]
        hits.append(
            StockHit(
                source="nasa",
                title=(item.get("data") or [{}])[0].get("title", ""),
                url=links.get("href", ""),
                thumb=links.get("href"),
                license="Public Domain",
            )
        )
    return hits


def wikimedia_search(query: str, limit: int = 10) -> list[StockHit]:
    """Search Wikimedia Commons for files (no key)."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    try:
        data = _get_json(url)
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for page in (data.get("query", {}) or {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {}) or {}
        hits.append(
            StockHit(
                source="wikimedia",
                title=page.get("title", ""),
                url=info.get("url", ""),
                thumb=info.get("thumburl"),
                license=(meta.get("LicenseShortName", {}) or {}).get("value", ""),
            )
        )
    return hits


def download(url: str, dest: str | Path, max_bytes: int = 200 * 1024 * 1024) -> dict[str, Any]:
    """Stream a URL to disk with a hard size cap."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        validated = _validate_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    req = urllib.request.Request(validated, headers={"User-Agent": _UA})  # noqa: S310 - scheme validated
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp, target.open("wb") as out:  # noqa: S310
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    target.unlink(missing_ok=True)
                    return {"ok": False, "error": "size cap exceeded"}
                out.write(chunk)
    except (OSError, ValueError) as exc:
        target.unlink(missing_ok=True)
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "path": str(target), "bytes": written}
