"""Keyless stock fetching (OpenMontage #47/#49): NASA, Wikimedia Commons, Openverse and Internet Archive.

HTTP goes through httpx with a short timeout, a User-Agent and a hard size cap on
downloads. Real network access is opt-in via ``VICP_STOCK_LIVE=1`` so tests and
offline runs never reach the network; failures return empty searches or
structured errors instead of raising.
"""

from __future__ import annotations

import os
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

_UA = "vicp/0.4 (+https://github.com/rayenboussayed/vicp)"
_TIMEOUT = 30.0
_ALLOWED_SCHEMES = ("https", "http")
LIVE_ENV = "VICP_STOCK_LIVE"
_LIVE_VALUES = frozenset({"1", "true", "yes", "on"})
_HEADERS = {"User-Agent": _UA}

_NASA_SEARCH = "https://images-api.nasa.gov/search"
_WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
_OPENVERSE_API = "https://api.openverse.org/v1"
_ARCHIVE_SEARCH = "https://archive.org/advancedsearch.php"
_ARCHIVE_METADATA = "https://archive.org/metadata"
_ARCHIVE_DOWNLOAD = "https://archive.org/download"
_ARCHIVE_MEDIA_TYPES = {"video": "movies", "image": "image", "audio": "audio"}
_ARCHIVE_MEDIA_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv", ".mp3", ".ogg", ".flac", ".wav", ".jpg", ".jpeg", ".png")


def live_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Real network access is opt-in via ``VICP_STOCK_LIVE=1`` (off in tests and offline runs)."""
    source = os.environ if env is None else env
    return source.get(LIVE_ENV, "").strip().lower() in _LIVE_VALUES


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


def _client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """An httpx client with the project User-Agent; ``transport`` lets tests stay offline."""
    return httpx.Client(transport=transport, headers=_HEADERS, timeout=_TIMEOUT, follow_redirects=True)


def _get_json(url: str, transport: httpx.BaseTransport | None = None) -> Any:
    """GET JSON from an allowed URL; ``None`` when live access is off or the request fails."""
    if not live_enabled():
        return None
    try:
        with _client(transport) as http:
            response = http.get(_validate_url(url))
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return None


def nasa_search(query: str, limit: int = 10, *, transport: httpx.BaseTransport | None = None) -> list[StockHit]:
    """Search NASA's public image/video library (no key)."""
    url = _NASA_SEARCH + "?" + urllib.parse.urlencode({"q": query, "media_type": "image,video"})
    data = _get_json(url, transport)
    if not isinstance(data, dict):
        return []
    hits: list[StockHit] = []
    for item in ((data.get("collection") or {}).get("items") or [])[:limit]:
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


def wikimedia_search(query: str, limit: int = 10, *, transport: httpx.BaseTransport | None = None) -> list[StockHit]:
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
    data = _get_json(_WIKIMEDIA_API + "?" + urllib.parse.urlencode(params), transport)
    if not isinstance(data, dict):
        return []
    hits: list[StockHit] = []
    for page in ((data.get("query") or {}).get("pages") or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        hits.append(
            StockHit(
                source="wikimedia",
                title=page.get("title", ""),
                url=info.get("url", ""),
                thumb=info.get("thumburl"),
                license=(meta.get("LicenseShortName") or {}).get("value", ""),
            )
        )
    return hits


def _openverse_license(item: Any) -> str:
    """A human licence label from Openverse's code plus version (``by-sa`` + ``4.0``)."""
    code = str(item.get("license") or "").upper()
    version = str(item.get("license_version") or "")
    label = code if code.startswith("CC") or code == "PDM" else f"CC {code}".strip()
    return " ".join(part for part in (label, version) if part)


def openverse_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Openverse (no key); ``media_type`` is ``image`` or ``audio`` (its API has no video)."""
    kind = "audio" if media_type == "audio" else "images"
    params = {"q": query, "page_size": max(1, min(limit, 20))}
    data = _get_json(f"{_OPENVERSE_API}/{kind}/?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, dict):
        return []
    hits: list[StockHit] = []
    for item in (data.get("results") or [])[:limit]:
        hits.append(
            StockHit(
                source="openverse",
                title=str(item.get("title") or ""),
                url=str(item.get("url") or ""),
                thumb=str(item.get("thumbnail") or "") or None,
                license=_openverse_license(item),
                extra={
                    "creator": item.get("creator"),
                    "provider": item.get("provider"),
                    "landing_url": item.get("foreign_landing_url"),
                },
            )
        )
    return hits


def archive_org_search(
    query: str,
    limit: int = 10,
    media_type: str = "video",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search the Internet Archive's advanced search API (no key)."""
    mediatype = _ARCHIVE_MEDIA_TYPES.get(media_type, "movies")
    params = [
        ("q", f"{query} AND mediatype:{mediatype}"),
        ("fl[]", "identifier"),
        ("fl[]", "title"),
        ("fl[]", "licenseurl"),
        ("fl[]", "creator"),
        ("rows", str(max(1, limit))),
        ("page", "1"),
        ("output", "json"),
    ]
    data = _get_json(_ARCHIVE_SEARCH + "?" + urllib.parse.urlencode(params), transport)
    if not isinstance(data, dict):
        return []
    hits: list[StockHit] = []
    for doc in ((data.get("response") or {}).get("docs") or [])[:limit]:
        identifier = str(doc.get("identifier") or "")
        if not identifier:
            continue
        hits.append(
            StockHit(
                source="archive_org",
                title=str(doc.get("title") or identifier),
                url=f"https://archive.org/details/{identifier}",
                thumb=f"https://archive.org/services/img/{identifier}",
                license=str(doc.get("licenseurl") or "Various (PD/CC)"),
                extra={"identifier": identifier, "creator": doc.get("creator")},
            )
        )
    return hits


def _archive_rank(file: Mapping[str, Any]) -> int:
    """Preference order of an Internet Archive file: video first, then audio, then images."""
    name = str(file.get("name") or "").lower()
    for rank, suffix in enumerate(_ARCHIVE_MEDIA_SUFFIXES):
        if name.endswith(suffix):
            return rank
    return len(_ARCHIVE_MEDIA_SUFFIXES)


def _archive_pick(files: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The best public media file of an item, or ``None`` when it has none."""
    media = [f for f in files if not f.get("private") and _archive_rank(f) < len(_ARCHIVE_MEDIA_SUFFIXES)]
    return min(media, key=_archive_rank) if media else None


def archive_org_files(identifier: str, *, transport: httpx.BaseTransport | None = None) -> list[dict[str, Any]]:
    """List an Internet Archive item's files from its metadata API (no key)."""
    data = _get_json(f"{_ARCHIVE_METADATA}/{urllib.parse.quote(identifier, safe='')}", transport)
    if not isinstance(data, dict):
        return []
    return [f for f in data.get("files") or [] if isinstance(f, dict)]


def archive_org_fetch(
    identifier: str,
    dest: str | Path,
    max_bytes: int = 200 * 1024 * 1024,
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Download an Internet Archive item's best media file to ``dest``."""
    picked = _archive_pick(archive_org_files(identifier, transport=transport))
    if picked is None:
        return {"ok": False, "error": "no downloadable media file"}
    raw_size = picked.get("size")
    if isinstance(raw_size, int | str) and str(raw_size).isdigit() and int(raw_size) > max_bytes:
        return {"ok": False, "error": "size cap exceeded"}
    name = urllib.parse.quote(str(picked.get("name") or ""))
    url = f"{_ARCHIVE_DOWNLOAD}/{urllib.parse.quote(identifier, safe='')}/{name}"
    return download(url, dest, max_bytes, transport=transport)


def download(
    url: str,
    dest: str | Path,
    max_bytes: int = 200 * 1024 * 1024,
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Stream a URL to disk with a hard size cap (requires live access)."""
    try:
        validated = _validate_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not live_enabled():
        return {"ok": False, "error": f"live stock access is off (set {LIVE_ENV}=1)"}
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with _client(transport) as http, http.stream("GET", validated) as resp, target.open("wb") as out:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(1 << 20):
                written += len(chunk)
                if written > max_bytes:
                    target.unlink(missing_ok=True)
                    return {"ok": False, "error": "size cap exceeded"}
                out.write(chunk)
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as exc:
        target.unlink(missing_ok=True)
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "path": str(target), "bytes": written}


def search_all(query: str, limit: int = 10) -> list[StockHit]:
    """Search every archive with a real client, in source order (live access only)."""
    hits = nasa_search(query, limit)
    hits += wikimedia_search(query, limit)
    hits += openverse_search(query, limit)
    hits += archive_org_search(query, limit)
    return hits
