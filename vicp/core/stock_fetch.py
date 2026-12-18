"""Stock fetching (OpenMontage #47/#49): keyless NASA/Wikimedia/Archive.org/OpenVerse,
plus Pexels/Pixabay/Unsplash when their API keys are configured in the environment.

Uses only the standard library (urllib) so it works offline-first: the search
functions call public APIs and return canonical URLs; ``download`` streams a
file with a hard size cap. Network failures return structured errors.

Outbound URLs are SSRF-checked before any fetch: only http(s), no embedded
credentials, no non-public IP literals (including non-canonical numeric
hosts), and every DNS-resolved address must be public. Redirects are
re-validated at every hop. Downloads land in a temp file next to the
destination and are atomically renamed over it only on complete success,
so a failed fetch never truncates a pre-existing destination.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_UA = "vicp/0.4 (+https://github.com/rayenboussayed/vicp)"
_TIMEOUT = 30
_ALLOWED_SCHEMES = ("https", "http")
_MAX_REDIRECTS = 5
_MAX_JSON_BYTES = 8 * 1024 * 1024
# Hosts made only of these characters are treated as (possibly non-canonical)
# numeric addresses, never as DNS names: resolvers using inet_aton semantics
# would interpret e.g. "2130706433" or "0x7f000001" as 127.0.0.1.
_NUMERIC_HOST_RE = re.compile(r"[0-9a-fx.]+")


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    # is_global alone still reports multicast addresses as global, so exclude
    # them explicitly; private/loopback/link-local/reserved/unspecified are
    # already not global.
    return ip.is_global and not ip.is_multicast


def _check_host_literal(host: str) -> bool:
    """Reject non-public IP literals and non-canonical numeric hosts (no DNS).

    Returns True when ``host`` is a public IP literal, False for a DNS name
    (resolution is ``_assert_public_host``'s job).
    """
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in host):
        raise ValueError(f"host contains control characters: {host!r}")
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if not _is_public_ip(ip):
            raise ValueError(f"non-public IP address not allowed: {host}")
        return True
    if ":" in host or _NUMERIC_HOST_RE.fullmatch(host.lower()) is not None:
        raise ValueError(f"suspicious host not allowed: {host}")
    return False


def _validate_url(url: str) -> str:
    """Scheme, credential and IP-literal checks only (no DNS resolution).

    The fetch entry points additionally run ``_assert_public_host`` on the
    host (see ``_validate_public_url``); keeping this DNS-free lets literal-IP
    rejection be exercised without any network.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs with embedded credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise ValueError("URL has no host")
    _check_host_literal(host)
    return url


def _resolve_public_ips(host: str) -> list[str]:
    """Resolve ``host`` and return its public addresses (deduped, order kept).

    Every resolved address must be public; DNS failure rejects (an
    unresolvable name is treated the same as a non-public one). The pinned
    HTTP handlers below dial the first returned address, so the address
    checked here is the address connected to (no DNS-rebinding TOCTOU).
    """
    if not host:
        raise ValueError("URL has no host")
    if _check_host_literal(host):
        return [host]
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot resolve host: {host}") from exc
    if not infos:
        raise ValueError(f"cannot resolve host: {host}")
    ips: list[str] = []
    for info in infos:
        addr = str(info[4][0])
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError as exc:
            raise ValueError(f"unparsable resolved address for host {host}: {addr}") from exc
        if not _is_public_ip(ip):
            raise ValueError(f"host resolves to a non-public address: {host} -> {addr}")
        if addr not in ips:
            ips.append(addr)
    return ips


def _assert_public_host(host: str) -> None:
    """Require ``host`` to resolve only to public addresses (see _resolve_public_ips)."""
    _resolve_public_ips(host)


def _validate_public_url(url: str) -> str:
    """Full validation for an outbound fetch: literal checks, then DNS."""
    validated = _validate_url(url)
    host = urllib.parse.urlparse(validated).hostname
    _assert_public_host(host or "")
    return validated


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target (including DNS) before following it."""

    max_redirections = _MAX_REDIRECTS

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        # urllib joins relative Location values against the original URL
        # before calling this, so newurl is absolute here.
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection that dials a pre-validated IP instead of re-resolving ``host``.

    ``host`` stays the original hostname (Host header, and for HTTPS the TLS
    server_hostname/certificate check), so pinning does not change virtual
    hosting or certificate verification - it only removes the second DNS
    lookup whose answer could differ (rebinding).
    """

    pinned_ip: str = ""
    # Present at runtime (set by HTTPConnection.__init__); missing from stubs.
    source_address: tuple[str, int] | None

    def connect(self) -> None:
        self.sock = socket.create_connection((self.pinned_ip, self.port), self.timeout, self.source_address)
        with contextlib.suppress(OSError):  # TCP_NODELAY is advisory
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS counterpart of _PinnedHTTPConnection (no proxy tunnelling: none is installed)."""

    pinned_ip: str = ""
    source_address: tuple[str, int] | None
    _context: ssl.SSLContext  # present at runtime; missing from stubs

    def connect(self) -> None:
        raw = socket.create_connection((self.pinned_ip, self.port), self.timeout, self.source_address)
        with contextlib.suppress(OSError):  # TCP_NODELAY is advisory
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


def _pinned_subclass(base: type, req: urllib.request.Request) -> Any:  # Any: see do_open notes
    """Subclass ``base`` bound to the first validated public IP for ``req``'s host."""
    host = urllib.parse.urlparse(req.full_url).hostname or ""
    pinned_ip = _resolve_public_ips(host)[0]
    return type(f"Pinned{base.__name__}", (base,), {"pinned_ip": pinned_ip})


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    """HTTP handler that resolves+validates the request host and dials the pinned IP."""

    # Typeshed's do_open protocol does not admit the pinned subclasses
    # (HTTPS needs context kwargs the HTTP protocol omits), hence Any below.
    def do_open(self, http_class: Any, req: urllib.request.Request, **http_conn_args: Any) -> http.client.HTTPResponse:
        return super().do_open(_pinned_subclass(_PinnedHTTPConnection, req), req, **http_conn_args)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPS handler that resolves+validates the request host and dials the pinned IP."""

    def do_open(self, http_class: Any, req: urllib.request.Request, **http_conn_args: Any) -> http.client.HTTPResponse:
        return super().do_open(_pinned_subclass(_PinnedHTTPSConnection, req), req, **http_conn_args)


def _build_opener() -> urllib.request.OpenerDirector:
    """Opener with explicit handlers only.

    No environment proxies (ProxyHandler({}) disables them - a proxy would
    resolve names in its own DNS view, defeating the public-IP checks) and
    no file:/ftp:/data: handlers (unreachable after validation, and unwanted
    if a parser mismatch ever let one through).
    """
    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.ProxyHandler({}))
    opener.add_handler(_PinnedHTTPHandler())
    opener.add_handler(_PinnedHTTPSHandler())
    opener.add_handler(_ValidatedRedirectHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    opener.add_handler(urllib.request.UnknownHandler())
    return opener


@dataclass
class StockHit:
    source: str
    title: str
    url: str
    thumb: str | None = None
    license: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _get_text(url: str, max_bytes: int = _MAX_JSON_BYTES, headers: dict[str, str] | None = None) -> str:
    """Fetch a public URL as UTF-8 text (same SSRF validation and size cap as JSON fetches).

    Reads in chunks with a total deadline: the socket timeout bounds one operation,
    so a trickling server could otherwise keep the read alive indefinitely.
    """
    max_bytes = max(0, max_bytes)  # a negative cap would make read() unbounded
    validated = _validate_public_url(url)
    request_headers = {"User-Agent": _UA, **(headers or {})}
    req = urllib.request.Request(validated, headers=request_headers)  # noqa: S310 - scheme/host validated
    opener = _build_opener()
    deadline = time.monotonic() + _TIMEOUT
    chunks: list[bytes] = []
    total = 0
    try:
        with opener.open(req, timeout=_TIMEOUT) as resp:
            while total <= max_bytes:
                if time.monotonic() > deadline:
                    raise OSError("response read exceeded the time budget")
                chunk: bytes = resp.read1(min(65536, max_bytes + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    except http.client.HTTPException as exc:  # truncated or garbled response: a transport failure
        raise OSError(f"HTTP error: {exc}") from exc
    raw = b"".join(chunks)
    if len(raw) > max_bytes:
        raise ValueError("response exceeds size cap")
    return raw.decode("utf-8", "replace")


def _get_json(url: str, max_bytes: int = _MAX_JSON_BYTES, headers: dict[str, str] | None = None) -> Any:
    return json.loads(_get_text(url, max_bytes, headers))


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


# Archive.org items bundle originals with derivatives; prefer playable media in
# this order when picking the file a hit downloads.
_ARCHIVE_MEDIA_GROUPS: tuple[tuple[str, ...], ...] = (
    (".mp4", ".mov", ".webm", ".mkv"),
    (".jpg", ".jpeg", ".png", ".webp"),
    (".mp3", ".wav", ".ogg", ".flac"),
)


def _archive_title(value: Any) -> str:
    """Archive titles arrive as a string, a list of strings, or not at all."""
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value) if value is not None else ""


def _pick_archive_file(files: list[dict[str, Any]]) -> str | None:
    names = [str(entry.get("name") or "") for entry in files]
    for group in _ARCHIVE_MEDIA_GROUPS:
        for name in names:
            if name.lower().endswith(group):
                return name
    return None


def _archive_file_url(identifier: str) -> str | None:
    """Resolve an item's first playable file to its download URL (second keyless call)."""
    url = "https://archive.org/metadata/" + urllib.parse.quote(identifier, safe="")
    try:
        meta = _get_json(url)
    except (OSError, ValueError):
        return None
    name = _pick_archive_file(meta.get("files") or [])
    if name is None:
        return None
    return (
        "https://archive.org/download/"
        + urllib.parse.quote(identifier, safe="")
        + "/"
        + urllib.parse.quote(name, safe="/")
    )


def archive_org_search(query: str, limit: int = 10) -> list[StockHit]:
    """Search Archive.org (no key); hits point at the item's first playable file."""
    params = {"q": query, "fl[]": ["identifier", "title"], "rows": str(limit), "output": "json"}
    url = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(params, doseq=True)
    try:
        data = _get_json(url)
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for doc in ((data.get("response") or {}).get("docs") or [])[:limit]:
        identifier = str(doc.get("identifier") or "")
        if not identifier:
            continue
        file_url = _archive_file_url(identifier)
        if file_url is None:
            continue
        hits.append(
            StockHit(
                source="archive_org",
                title=_archive_title(doc.get("title")),
                url=file_url,
                license="Various (PD/CC)",
            )
        )
    return hits


def openverse_search(query: str, limit: int = 10) -> list[StockHit]:
    """Search OpenVerse images (no key required for anonymous rate limits)."""
    params = {"q": query, "page_size": str(limit)}
    url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(params)
    try:
        data = _get_json(url)
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for result in (data.get("results") or [])[:limit]:
        hits.append(
            StockHit(
                source="openverse",
                title=str(result.get("title") or ""),
                url=str(result.get("url") or ""),
                thumb=str(result.get("thumbnail") or "") or None,
                license=str(result.get("license") or ""),
            )
        )
    return hits


def _pexels_file_link(files: list[dict[str, Any]]) -> str:
    """First MP4 file link, else the first usable link (Pexels lists several renditions)."""
    first = ""
    for entry in files:
        link = str(entry.get("link") or "")
        if not first and link:
            first = link
        if entry.get("file_type") == "video/mp4" and link:
            return link
    return first


def pexels_search(query: str, limit: int = 10, *, api_key: str | None = None) -> list[StockHit]:
    """Search Pexels videos. Needs ``PEXELS_API_KEY`` (env or ``api_key``); no key, no call."""
    key = api_key or os.environ.get("PEXELS_API_KEY")
    if not key:
        return []
    url = "https://api.pexels.com/videos/search?" + urllib.parse.urlencode({"query": query, "per_page": str(limit)})
    try:
        data = _get_json(url, headers={"Authorization": key})
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for video in (data.get("videos") or [])[:limit]:
        hits.append(
            StockHit(
                source="pexels",
                title=str((video.get("user") or {}).get("name") or ""),
                url=_pexels_file_link(video.get("video_files") or []),
                thumb=str(video.get("image") or "") or None,
                license="Pexels License",
            )
        )
    return hits


def _pixabay_file_url(videos: dict[str, Any]) -> str:
    """Largest available Pixabay rendition URL (large > medium > small > tiny)."""
    for quality in ("large", "medium", "small", "tiny"):
        url = (videos.get(quality) or {}).get("url")
        if url:
            return str(url)
    return ""


def pixabay_search(query: str, limit: int = 10, *, api_key: str | None = None) -> list[StockHit]:
    """Search Pixabay videos. Needs ``PIXABAY_API_KEY`` (env or ``api_key``); no key, no call."""
    key = api_key or os.environ.get("PIXABAY_API_KEY")
    if not key:
        return []
    url = "https://pixabay.com/api/videos/?" + urllib.parse.urlencode({"key": key, "q": query, "per_page": str(limit)})
    try:
        data = _get_json(url)
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for hit in (data.get("hits") or [])[:limit]:
        hits.append(
            StockHit(
                source="pixabay",
                title=str(hit.get("tags") or ""),
                url=_pixabay_file_url(hit.get("videos") or {}),
                license="Pixabay License",
            )
        )
    return hits


def unsplash_search(query: str, limit: int = 10, *, api_key: str | None = None) -> list[StockHit]:
    """Search Unsplash photos. Needs ``UNSPLASH_ACCESS_KEY`` (env or ``api_key``); no key, no call."""
    key = api_key or os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key:
        return []
    url = "https://api.unsplash.com/search/photos?" + urllib.parse.urlencode({"query": query, "per_page": str(limit)})
    try:
        data = _get_json(url, headers={"Authorization": f"Client-ID {key}"})
    except (OSError, ValueError):
        return []
    hits: list[StockHit] = []
    for result in (data.get("results") or [])[:limit]:
        urls = result.get("urls") or {}
        hits.append(
            StockHit(
                source="unsplash",
                title=str(result.get("alt_description") or result.get("description") or ""),
                url=str(urls.get("raw") or urls.get("regular") or ""),
                thumb=str(urls.get("small") or "") or None,
                license="Unsplash License",
            )
        )
    return hits


def iter_download_chunks(url: str, max_bytes: int = 200 * 1024 * 1024, deadline_s: float = 300.0) -> Iterator[bytes]:
    """Yield a URL's body in 1 MiB chunks under a hard size cap and total deadline.

    The URL is validated before anything is fetched, and the connection is
    pinned to a validated public IP (see _PinnedHTTPConnection); exceeding
    ``max_bytes`` (ValueError) or ``deadline_s`` (TimeoutError) mid-stream
    lets a caller streaming into a temp file discard it whole.
    """
    validated = _validate_public_url(url)
    req = urllib.request.Request(validated, headers={"User-Agent": _UA})  # noqa: S310 - scheme/host validated
    written = 0
    started = time.monotonic()
    with _build_opener().open(req, timeout=_TIMEOUT) as resp:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            if time.monotonic() - started > deadline_s:
                raise TimeoutError("download exceeded its time budget")
            written += len(chunk)
            if written > max_bytes:
                raise ValueError("size cap exceeded")
            yield chunk


def download(url: str, dest: str | Path, max_bytes: int = 200 * 1024 * 1024) -> dict[str, Any]:
    """Stream a URL to disk with a hard size cap.

    The URL is validated before the destination is touched. Bytes go to a
    temp file in the destination directory and are atomically renamed over
    ``dest`` only after a complete, in-cap download, so failures leave any
    pre-existing destination content intact.
    """
    target = Path(dest)
    try:
        _validate_public_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f"{target.name}.", suffix=".part")
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as out:
            for chunk in iter_download_chunks(url, max_bytes):
                written += len(chunk)
                out.write(chunk)
        tmp_path.replace(target)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        return {"ok": False, "error": str(exc)}
    assert tmp_path is not None  # the try block assigned it before any return path
    tmp_path.unlink(missing_ok=True)  # already renamed over dest; missing_ok is a no-op safeguard
    return {"ok": True, "path": str(target), "bytes": written}
