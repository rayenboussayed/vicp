"""Stock fetching (OpenMontage #47/#49) for NASA, Wikimedia Commons, Openverse,
Internet Archive, LOC, the Met, ESA, NOAA, Dareful, Coverr, Pond5, NARA, Pexels,
Pixabay and Unsplash.

HTTP goes through httpx with a short timeout, a User-Agent and a hard size cap on
downloads. Real network access is opt-in via ``VICP_STOCK_LIVE=1`` so tests and
offline runs never reach the network; failures return empty searches or
structured errors instead of raising. Six clients read a provider key from the
environment and make no request without it: ``NARA_API_KEY`` (National Archives
Catalog, ``x-api-key``), ``COVERR_API_KEY`` (Coverr Free Videos API,
``x-api-key``), ``POND5_API_KEY`` (Pond5 partner API, ``Authorization: Bearer``),
``PEXELS_API_KEY`` (Pexels, ``Authorization`` header), ``PIXABAY_API_KEY``
(Pixabay, the documented ``key`` query parameter) and ``UNSPLASH_ACCESS_KEY``
(Unsplash, ``Authorization: Client-ID`` header). Their searches stay empty until
the key is set.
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
_LOC_SEARCH = "https://www.loc.gov"
_LOC_ITEM = "https://www.loc.gov/item"
# The documented format endpoints: /photos/ for still images, /film-and-videos/ for moving ones.
_LOC_FORMATS = {"image": "photos", "video": "film-and-videos"}
_LOC_MEDIA_SUFFIXES = (".mp4", ".webm", ".mov", ".mp3", ".wav", ".jpg", ".jpeg", ".png", ".tif", ".tiff")
_MET_API = "https://collectionapi.metmuseum.org/public/collection/v1"
# v1/search was retired on 2026-10-01 in favour of the paginated v1.1 endpoint; object records stay on v1.
_MET_SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
_MET_OBJECT = f"{_MET_API}/objects"
# The JSON endpoint the esa.int site itself calls; one hit group per medium.
_ESA_SEARCH = "https://www.esa.int/api/search"
_ESA_KINDS = {"image": "images", "video": "videos", "audio": "audios"}
# Dareful runs on WordPress, whose public REST media collection is keyless and allows search.
_DAREFUL_API = "https://dareful.com/wp-json/wp/v2/media"
# NOAA Ocean Exploration also runs on WordPress; NOAA's photo library (noaa.gov) is WAF-blocked.
_NOAA_API = "https://oceanexplorer.noaa.gov/wp-json/wp/v2/media"
# Coverr's Free Videos API: /videos for clips, /audios for royalty-free music.
_COVERR_API = "https://api.coverr.co"
_COVERR_ENDPOINTS = {"video": "videos", "audio": "audios"}
COVERR_ENV = "COVERR_API_KEY"
# Pond5's API is issued to partners; this is the search endpoint its adapters use.
_POND5_SEARCH = "https://www.pond5.com/api/v2/search"
_POND5_MEDIA = {"video": "footage", "image": "photos", "audio": "music"}
_POND5_PAGES = {"video": "stock-footage", "image": "stock-images", "audio": "royalty-free-music"}
POND5_ENV = "POND5_API_KEY"
_NARA_SEARCH = "https://catalog.archives.gov/api/v2/records/search"
_NARA_MATERIALS = {
    "image": "Photographs and other Graphic Materials",
    "video": "Moving Images",
    "audio": "Sound Recordings",
}
NARA_ENV = "NARA_API_KEY"
# Pexels: one keyed REST API for photos (/v1/search) and videos (/v1/videos/search).
_PEXELS_API = "https://api.pexels.com/v1"
_PEXELS_ENDPOINTS = {"image": f"{_PEXELS_API}/search", "video": f"{_PEXELS_API}/videos/search"}
PEXELS_ENV = "PEXELS_API_KEY"
# Pixabay's documented API takes the key as the `key` query parameter (no header auth).
_PIXABAY_API = "https://pixabay.com/api"
_PIXABAY_ENDPOINTS = {"image": f"{_PIXABAY_API}/", "video": f"{_PIXABAY_API}/videos/"}
PIXABAY_ENV = "PIXABAY_API_KEY"
# Unsplash search is photos only; the access key travels in `Authorization: Client-ID`.
_UNSPLASH_SEARCH = "https://api.unsplash.com/search/photos"
UNSPLASH_ENV = "UNSPLASH_ACCESS_KEY"


def live_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Real network access is opt-in via ``VICP_STOCK_LIVE=1`` (off in tests and offline runs)."""
    source = os.environ if env is None else env
    return source.get(LIVE_ENV, "").strip().lower() in _LIVE_VALUES


def _api_key(env_name: str) -> str:
    """A provider key from the environment; empty means the client stays offline."""
    return os.environ.get(env_name, "").strip()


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


def _client(transport: httpx.BaseTransport | None = None, headers: Mapping[str, str] | None = None) -> httpx.Client:
    """An httpx client with the project User-Agent; ``transport`` lets tests stay offline."""
    return httpx.Client(
        transport=transport, headers={**_HEADERS, **(headers or {})}, timeout=_TIMEOUT, follow_redirects=True
    )


def _get_json(url: str, transport: httpx.BaseTransport | None = None, headers: Mapping[str, str] | None = None) -> Any:
    """GET JSON from an allowed URL; ``None`` when live access is off or the request fails."""
    if not live_enabled():
        return None
    try:
        with _client(transport, headers) as http:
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


def _absolute(url: Any) -> str:
    """LOC image URLs can be protocol-relative (``//cdn.loc.gov/...``); make them https."""
    text = str(url or "")
    return "https:" + text if text.startswith("//") else text


def _loc_images(item: Mapping[str, Any]) -> list[str]:
    """The item's image URLs, in the order LOC lists them (largest first), as absolute URLs."""
    raw = item.get("image_url") or []
    if isinstance(raw, str):
        raw = [raw]
    return [url for url in (_absolute(value) for value in raw) if url]


def loc_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search the Library of Congress JSON API (no key).

    ``media_type`` picks the documented format endpoint: ``image`` -> ``/photos/`` and
    ``video`` -> ``/film-and-videos/``; other types fall back to ``/search/``. Each hit's
    ``url`` is LOC's first image derivative (or the item page when there is none) and
    ``extra["item_url"]`` is always the item page.
    """
    fmt = _LOC_FORMATS.get(media_type, "search")
    params = {"q": query, "fo": "json", "c": str(max(1, min(limit, 100)))}
    data = _get_json(f"{_LOC_SEARCH}/{fmt}/?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, dict):
        return []
    hits: list[StockHit] = []
    for item in (data.get("results") or [])[:limit]:
        if not isinstance(item, dict):
            continue
        images = _loc_images(item)
        page = str(item.get("url") or item.get("id") or "")
        hits.append(
            StockHit(
                source="loc",
                title=str(item.get("title") or ""),
                url=images[0] if images else page,
                thumb=images[0] if images else None,
                license="Public Domain",
                extra={
                    "item_url": page,
                    "original_format": item.get("original_format"),
                    "date": item.get("date"),
                },
            )
        )
    return hits


def _loc_item_id(item_id: str) -> str:
    """Accept ``2014717546`` or an item URL and return the bare id."""
    path = urllib.parse.urlparse(item_id).path.rstrip("/")
    return path.rsplit("/", 1)[-1] if path else item_id.strip("/")


def loc_item_files(item_id: str, *, transport: httpx.BaseTransport | None = None) -> list[dict[str, Any]]:
    """List an LOC item's downloadable files from its JSON record (no key)."""
    data = _get_json(f"{_LOC_ITEM}/{urllib.parse.quote(_loc_item_id(item_id), safe='')}/?fo=json", transport)
    if not isinstance(data, dict):
        return []
    files: list[dict[str, Any]] = []
    for resource in data.get("resources") or []:
        if not isinstance(resource, dict):
            continue
        for group in resource.get("files") or []:
            for file in group if isinstance(group, list) else [group]:
                if isinstance(file, dict) and file.get("url"):
                    files.append(file)
    return files


def _loc_rank(file: Mapping[str, Any]) -> int:
    """Preference order of an LOC file: video first, then audio, then images."""
    url = str(file.get("url") or "").lower()
    for rank, suffix in enumerate(_LOC_MEDIA_SUFFIXES):
        if url.endswith(suffix):
            return rank
    return len(_LOC_MEDIA_SUFFIXES)


def loc_fetch(
    item_id: str,
    dest: str | Path,
    max_bytes: int = 200 * 1024 * 1024,
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Download an LOC item's best media file (video, audio or image) to ``dest``."""
    files = [
        file for file in loc_item_files(item_id, transport=transport) if _loc_rank(file) < len(_LOC_MEDIA_SUFFIXES)
    ]
    if not files:
        return {"ok": False, "error": "no downloadable media file"}
    picked = min(files, key=_loc_rank)
    raw_size = picked.get("size")
    if isinstance(raw_size, int | str) and str(raw_size).isdigit() and int(raw_size) > max_bytes:
        return {"ok": False, "error": "size cap exceeded"}
    return download(str(picked["url"]), dest, max_bytes, transport=transport)


def _met_object(object_id: int | str, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """One Met object record by id; ``{}`` when live access is off or the request fails."""
    data = _get_json(f"{_MET_OBJECT}/{urllib.parse.quote(str(object_id), safe='')}", transport)
    return data if isinstance(data, dict) else {}


def met_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search the Met Museum's open-access collection (no key).

    The search endpoint returns object ids only, so each hit costs one object lookup.
    Only ``media_type="image"`` has records in this API; other types return nothing.
    """
    if media_type != "image":
        return []
    params = {"q": query, "hasImages": "true", "limit": str(max(1, min(limit, 100))), "offset": "0"}
    data = _get_json(f"{_MET_SEARCH}?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, dict):
        return []
    hits: list[StockHit] = []
    for object_id in (data.get("objectIDs") or [])[:limit]:
        obj = _met_object(object_id, transport)
        if not obj:
            continue
        image = str(obj.get("primaryImage") or "")
        thumb = str(obj.get("primaryImageSmall") or "")
        hits.append(
            StockHit(
                source="met",
                title=str(obj.get("title") or ""),
                url=image or str(obj.get("objectURL") or ""),
                thumb=thumb or None,
                license="Public Domain" if obj.get("isPublicDomain") else "Met Open Access (check rights)",
                extra={
                    "object_id": obj.get("objectID"),
                    "artist": obj.get("artistDisplayName"),
                    "date": obj.get("objectDate"),
                    "object_url": obj.get("objectURL"),
                },
            )
        )
    return hits


def met_fetch(
    object_id: int | str,
    dest: str | Path,
    max_bytes: int = 200 * 1024 * 1024,
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Download an object's primary image (the Met API exposes direct file URLs)."""
    obj = _met_object(object_id, transport)
    url = str(obj.get("primaryImage") or obj.get("primaryImageSmall") or "")
    if not url:
        return {"ok": False, "error": "no downloadable image"}
    return download(url, dest, max_bytes, transport=transport)


def esa_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search ESA's multimedia search API (no key).

    ``media_type`` picks the hit group: ``image`` -> ``images``, ``video`` -> ``videos``,
    ``audio`` -> ``audios``. Each hit's ``url`` is the download CTA and
    ``extra["page_url"]`` the media page.
    """
    kind = _ESA_KINDS.get(media_type, "images")
    params = {"q": query, "pageSize": str(max(1, min(limit, 50)))}
    data = _get_json(f"{_ESA_SEARCH}?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, dict):
        return []
    all_hits = data.get("hits")
    group = (all_hits if isinstance(all_hits, dict) else {}).get(kind) or {}
    results = group.get("results") if isinstance(group, dict) else None
    hits: list[StockHit] = []
    for item in (results or [])[:limit]:
        if not isinstance(item, dict):
            continue
        ctas = [c for c in item.get("cta") or [] if isinstance(c, dict) and c.get("url")]
        download_url = next((str(c["url"]) for c in ctas if str(c["url"]).startswith("http")), "")
        page = next((str(c["url"]) for c in ctas if str(c["url"]).startswith("/")), "")
        page_url = f"https://www.esa.int{page}" if page else ""
        thumbnail = item.get("thumbnail")
        single = thumbnail.get("single") if isinstance(thumbnail, dict) else None
        thumb = single.get("url") if isinstance(single, dict) else None
        hits.append(
            StockHit(
                source="esa",
                title=str(item.get("title") or ""),
                url=download_url or page_url,
                thumb=str(thumb) if thumb else None,
                license="ESA terms",
                extra={"media_id": item.get("mediaId"), "page_url": page_url, "date": item.get("date")},
            )
        )
    return hits


def dareful_search(
    query: str,
    limit: int = 10,
    media_type: str = "video",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Dareful's CC0 stock library through its public WordPress REST API (no key)."""
    params: dict[str, str] = {
        "search": query,
        "per_page": str(max(1, min(limit, 100))),
        "_fields": "id,title,source_url,media_type,mime_type,filesize,media_details",
    }
    if media_type in {"video", "image", "audio"}:
        params["media_type"] = media_type
    data = _get_json(f"{_DAREFUL_API}?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, list):
        return []
    hits: list[StockHit] = []
    for item in data[:limit]:
        if not isinstance(item, dict) or not item.get("source_url"):
            continue
        details = item.get("media_details")
        sizes = details.get("sizes") if isinstance(details, dict) else None
        thumb = ""
        for name in ("medium", "thumbnail"):
            size = (sizes or {}).get(name) if isinstance(sizes, dict) else None
            if isinstance(size, dict) and size.get("source_url"):
                thumb = str(size["source_url"])
                break
        title = item.get("title")
        hits.append(
            StockHit(
                source="dareful",
                title=str((title.get("rendered") if isinstance(title, dict) else title) or ""),
                url=str(item["source_url"]),
                thumb=thumb or None,
                license="CC0",
                extra={"id": item.get("id"), "media_type": item.get("media_type"), "mime_type": item.get("mime_type")},
            )
        )
    return hits


def dareful_fetch(
    media_id: int | str,
    dest: str | Path,
    max_bytes: int = 200 * 1024 * 1024,
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Download a Dareful attachment by media id (the WordPress API exposes its file URL)."""
    item_id = urllib.parse.quote(str(media_id), safe="")
    data = _get_json(f"{_DAREFUL_API}/{item_id}?_fields=id,source_url,filesize,media_details", transport)
    if not isinstance(data, dict):
        return {"ok": False, "error": "media not found"}
    url = str(data.get("source_url") or "")
    if not url:
        return {"ok": False, "error": "no downloadable media file"}
    details = data.get("media_details")
    size = data.get("filesize") or (details.get("filesize") if isinstance(details, dict) else None)
    if isinstance(size, int | str) and str(size).isdigit() and int(size) > max_bytes:
        return {"ok": False, "error": "size cap exceeded"}
    return download(url, dest, max_bytes, transport=transport)


def noaa_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search NOAA Ocean Exploration's public media library (no key).

    NOAA's Digital Photo Library (noaa.gov/digital-collections) sits behind AWS WAF
    and refuses scripted requests, but NOAA Ocean Exploration runs on WordPress,
    whose REST media collection is keyless and searchable. ``media_type`` is passed
    through when it is ``image``, ``video`` or ``audio``.
    """
    params: dict[str, str] = {
        "search": query,
        "per_page": str(max(1, min(limit, 100))),
        "_fields": "id,title,source_url,media_type,mime_type,filesize,media_details",
    }
    if media_type in {"image", "video", "audio"}:
        params["media_type"] = media_type
    data = _get_json(f"{_NOAA_API}?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, list):
        return []
    hits: list[StockHit] = []
    for item in data[:limit]:
        if not isinstance(item, dict) or not item.get("source_url"):
            continue
        details = item.get("media_details")
        sizes = details.get("sizes") if isinstance(details, dict) else None
        thumb = ""
        for name in ("medium", "thumbnail"):
            size = (sizes or {}).get(name) if isinstance(sizes, dict) else None
            if isinstance(size, dict) and size.get("source_url"):
                thumb = str(size["source_url"])
                break
        title = item.get("title")
        hits.append(
            StockHit(
                source="noaa",
                title=str((title.get("rendered") if isinstance(title, dict) else title) or ""),
                url=str(item["source_url"]),
                thumb=thumb or None,
                license="Public Domain (NOAA; check credit)",
                extra={"id": item.get("id"), "media_type": item.get("media_type"), "mime_type": item.get("mime_type")},
            )
        )
    return hits


def coverr_search(
    query: str,
    limit: int = 10,
    media_type: str = "video",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Coverr's free media API (key: ``COVERR_API_KEY``; empty without it).

    The key travels in the ``x-api-key`` header, never the URL. ``media_type`` picks the
    documented endpoint: ``video`` -> ``/videos`` (with ``urls=true`` so each hit has a
    playable file) and ``audio`` -> ``/audios`` (royalty-free music); other media types
    return nothing. No request is made when the key is unset.
    """
    key = _api_key(COVERR_ENV)
    endpoint = _COVERR_ENDPOINTS.get(media_type)
    if not key or endpoint is None:
        return []
    params = {"query": query, "page_size": str(max(1, min(limit, 100)))}
    if media_type == "video":
        params["urls"] = "true"
    data = _get_json(f"{_COVERR_API}/{endpoint}?{urllib.parse.urlencode(params)}", transport, {"x-api-key": key})
    if not isinstance(data, dict):
        return []
    entries = data.get("hits")
    if not isinstance(entries, list):
        return []
    hits: list[StockHit] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        urls = item.get("urls")
        urls = urls if isinstance(urls, dict) else {}
        thumb = str(item.get("thumbnail") or item.get("poster") or "")
        hits.append(
            StockHit(
                source="coverr",
                title=str(item.get("title") or item.get("name") or ""),
                url=str(urls.get("mp4_download") or urls.get("mp4") or urls.get("masterDownload") or ""),
                thumb=thumb or None,
                license="Coverr License",
                extra={
                    "id": item.get("id"),
                    "duration": item.get("duration"),
                    "aspect_ratio": item.get("aspect_ratio"),
                    "poster": item.get("poster"),
                    "description": item.get("description"),
                },
            )
        )
    return hits


def pond5_search(
    query: str,
    limit: int = 10,
    media_type: str = "video",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Pond5's partner API (key: ``POND5_API_KEY``; empty without it).

    Pond5 only issues API credentials to partners, and the key travels in the
    ``Authorization: Bearer`` header, never the URL. No request is made when the key is
    unset. ``media_type`` maps to Pond5's media scope (``footage``, ``photos``, ``music``);
    each hit keeps the item id, a marketplace page URL and the metadata the API returned
    under ``extra``.
    """
    key = _api_key(POND5_ENV)
    if not key:
        return []
    params = {
        "kw": query,
        "mt": _POND5_MEDIA.get(media_type, "footage"),
        "ps": str(max(1, min(limit, 50))),
    }
    headers = {"Authorization": f"Bearer {key}"}
    data = _get_json(f"{_POND5_SEARCH}?{urllib.parse.urlencode(params)}", transport, headers)
    if not isinstance(data, dict):
        return []
    entries = data.get("results") or data.get("items")
    if not isinstance(entries, list):
        return []
    section = _POND5_PAGES.get(media_type, "stock-footage")
    hits: list[StockHit] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "")
        if not item_id:
            continue
        thumb = str(item.get("ic") or item.get("thumbnail_url") or item.get("thumbnail") or "")
        hits.append(
            StockHit(
                source="pond5",
                title=str(item.get("t") or item.get("title") or item.get("n") or ""),
                url=str(item.get("v") or item.get("preview_url") or item.get("previewUrl") or ""),
                thumb=thumb or None,
                license="Pond5 License",
                extra={
                    "id": item_id,
                    "page_url": f"https://www.pond5.com/{section}/{item_id}",
                    "duration": item.get("dur") or item.get("duration"),
                    "keywords": item.get("kw") or item.get("keywords"),
                    "artist": item.get("an") or item.get("artist_name"),
                },
            )
        )
    return hits


def nara_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search the National Archives Catalog API (key: ``NARA_API_KEY``; empty without it).

    The key travels in the ``x-api-key`` header, never the URL. ``media_type`` narrows the
    catalog to photographs/graphic materials, moving images or sound recordings.
    """
    key = _api_key(NARA_ENV)
    if not key:
        return []
    params = {"q": query, "availableOnline": "true", "limit": str(max(1, min(limit, 100)))}
    materials = _NARA_MATERIALS.get(media_type)
    if materials:
        params["typeOfMaterials"] = materials
    data = _get_json(f"{_NARA_SEARCH}?{urllib.parse.urlencode(params)}", transport, {"x-api-key": key})
    if not isinstance(data, dict):
        return []
    body = data.get("body")
    hits_block = (body.get("hits") if isinstance(body, dict) else None) or {}
    entries = hits_block.get("hits") if isinstance(hits_block, dict) else None
    hits: list[StockHit] = []
    for entry in (entries or [])[:limit]:
        source = entry.get("_source") if isinstance(entry, dict) else None
        record = (source.get("record") if isinstance(source, dict) else None) or {}
        if not isinstance(record, dict) or not (record.get("title") or record.get("naId")):
            continue
        na_id = record.get("naId")
        page_url = f"https://catalog.archives.gov/id/{na_id}" if na_id else ""
        objects = [o for o in record.get("digitalObjects") or [] if isinstance(o, dict) and o.get("objectUrl")]
        first = objects[0] if objects else {}
        hits.append(
            StockHit(
                source="nara",
                title=str(record.get("title") or ""),
                url=str(first.get("objectUrl") or page_url),
                license="Public Domain (check use restrictions)",
                extra={
                    "na_id": na_id,
                    "page_url": page_url,
                    "object_type": first.get("objectType"),
                    "object_size": first.get("objectFileSize"),
                    "level_of_description": record.get("levelOfDescription"),
                },
            )
        )
    return hits


def _pexels_video_file(item: Mapping[str, Any]) -> str:
    """The best mp4 rendition of a Pexels video: hd first, then any mp4, then any file."""
    files = [f for f in item.get("video_files") or [] if isinstance(f, dict) and f.get("link")]
    mp4 = [f for f in files if str(f.get("file_type") or "").startswith("video/mp4")] or files
    preferred = [f for f in mp4 if f.get("quality") == "hd"] or mp4
    return str(preferred[0]["link"]) if preferred else ""


def pexels_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Pexels photos or videos (key: ``PEXELS_API_KEY``; empty without it).

    The key travels in the ``Authorization`` header, never the URL. ``media_type`` picks
    the documented endpoint: ``image`` -> ``/v1/search`` and ``video`` ->
    ``/v1/videos/search``; other media types return nothing. No request is made when the
    key is unset.
    """
    key = _api_key(PEXELS_ENV)
    endpoint = _PEXELS_ENDPOINTS.get(media_type)
    if not key or endpoint is None:
        return []
    params = {"query": query, "per_page": str(max(1, min(limit, 80)))}
    data = _get_json(f"{endpoint}?{urllib.parse.urlencode(params)}", transport, {"Authorization": key})
    if not isinstance(data, dict):
        return []
    entries = data.get("photos" if media_type == "image" else "videos")
    if not isinstance(entries, list):
        return []
    hits: list[StockHit] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        if media_type == "image":
            src = item.get("src")
            src = src if isinstance(src, dict) else {}
            hits.append(
                StockHit(
                    source="pexels",
                    title=str(item.get("alt") or ""),
                    url=str(src.get("original") or src.get("large2x") or src.get("large") or ""),
                    thumb=str(src.get("medium") or src.get("small") or src.get("tiny") or "") or None,
                    license="Pexels License",
                    extra={
                        "id": item.get("id"),
                        "photographer": item.get("photographer"),
                        "page_url": item.get("url"),
                        "width": item.get("width"),
                        "height": item.get("height"),
                    },
                )
            )
        else:
            user = item.get("user")
            user = user if isinstance(user, dict) else {}
            hits.append(
                StockHit(
                    source="pexels",
                    title="",
                    url=_pexels_video_file(item),
                    thumb=str(item.get("image") or "") or None,
                    license="Pexels License",
                    extra={
                        "id": item.get("id"),
                        "page_url": item.get("url"),
                        "duration": item.get("duration"),
                        "videographer": user.get("name"),
                    },
                )
            )
    return hits


def _pixabay_video(item: Mapping[str, Any]) -> dict[str, Any]:
    """The best available rendition of a Pixabay video: large first, tiny last."""
    videos = item.get("videos")
    videos = videos if isinstance(videos, dict) else {}
    for name in ("large", "medium", "small", "tiny"):
        rendition = videos.get(name)
        if isinstance(rendition, dict) and rendition.get("url"):
            return {
                "url": str(rendition["url"]),
                "thumbnail": str(rendition.get("thumbnail") or "") or None,
            }
    return {"url": "", "thumbnail": None}


def pixabay_search(
    query: str,
    limit: int = 10,
    media_type: str = "image",
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Pixabay images or videos (key: ``PIXABAY_API_KEY``; empty without it).

    Pixabay has no header auth: its documented API takes the key as the ``key`` query
    parameter, so the request URL carries it. ``media_type`` picks the endpoint:
    ``image`` -> ``/api/`` and ``video`` -> ``/api/videos/``; other media types return
    nothing. The documented ``per_page`` range is 3-200, so a smaller ``limit`` still
    asks for 3. No request is made when the key is unset.
    """
    key = _api_key(PIXABAY_ENV)
    endpoint = _PIXABAY_ENDPOINTS.get(media_type)
    if not key or endpoint is None:
        return []
    params = {"key": key, "q": query, "per_page": str(max(3, min(limit, 200)))}
    data = _get_json(f"{endpoint}?{urllib.parse.urlencode(params)}", transport)
    if not isinstance(data, dict):
        return []
    entries = data.get("hits")
    if not isinstance(entries, list):
        return []
    hits: list[StockHit] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        common = {"id": item.get("id"), "page_url": item.get("pageURL"), "user": item.get("user")}
        if media_type == "image":
            hits.append(
                StockHit(
                    source="pixabay",
                    title=str(item.get("tags") or ""),
                    url=str(item.get("largeImageURL") or item.get("webformatURL") or ""),
                    thumb=str(item.get("previewURL") or "") or None,
                    license="Pixabay License",
                    extra=common,
                )
            )
        else:
            best = _pixabay_video(item)
            hits.append(
                StockHit(
                    source="pixabay",
                    title=str(item.get("tags") or ""),
                    url=str(best["url"]),
                    thumb=best["thumbnail"],
                    license="Pixabay License",
                    extra={**common, "duration": item.get("duration")},
                )
            )
    return hits


def unsplash_search(
    query: str,
    limit: int = 10,
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[StockHit]:
    """Search Unsplash photos (key: ``UNSPLASH_ACCESS_KEY``; empty without it).

    The access key travels in the ``Authorization: Client-ID`` header, never the URL.
    No request is made when the key is unset.
    """
    key = _api_key(UNSPLASH_ENV)
    if not key:
        return []
    params = {"query": query, "per_page": str(max(1, min(limit, 30)))}
    headers = {"Authorization": f"Client-ID {key}"}
    data = _get_json(f"{_UNSPLASH_SEARCH}?{urllib.parse.urlencode(params)}", transport, headers)
    if not isinstance(data, dict):
        return []
    entries = data.get("results")
    if not isinstance(entries, list):
        return []
    hits: list[StockHit] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        urls = item.get("urls")
        urls = urls if isinstance(urls, dict) else {}
        links = item.get("links")
        links = links if isinstance(links, dict) else {}
        user = item.get("user")
        user = user if isinstance(user, dict) else {}
        hits.append(
            StockHit(
                source="unsplash",
                title=str(item.get("description") or item.get("alt_description") or ""),
                url=str(urls.get("regular") or urls.get("raw") or ""),
                thumb=str(urls.get("thumb") or urls.get("small") or "") or None,
                license="Unsplash License",
                extra={"id": item.get("id"), "user": user.get("name"), "page_url": links.get("html")},
            )
        )
    return hits


def search_all(query: str, limit: int = 10) -> list[StockHit]:
    """Search every archive and keyed provider with a real client, in source order (live access only)."""
    hits = nasa_search(query, limit)
    hits += wikimedia_search(query, limit)
    hits += openverse_search(query, limit)
    hits += archive_org_search(query, limit)
    hits += loc_search(query, limit)
    hits += met_search(query, limit)
    hits += esa_search(query, limit)
    hits += noaa_search(query, limit)
    hits += dareful_search(query, limit)
    hits += coverr_search(query, limit)
    hits += pond5_search(query, limit)
    hits += nara_search(query, limit)
    hits += pexels_search(query, limit)
    hits += pixabay_search(query, limit)
    hits += unsplash_search(query, limit)
    return hits
