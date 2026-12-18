"""SSRF hardening tests for vicp.core.stock_fetch (network-free).

DNS and opener behaviour are monkeypatched: the repo already uses
``monkeypatch`` throughout its unit tests, and patching
``socket.getaddrinfo`` is the only way to exercise DNS-name rejection
without touching the network.
"""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import vicp.core.stock_fetch as stock_fetch
from vicp.core.stock_fetch import (
    _assert_public_host,
    _get_json,
    _get_text,
    _validate_url,
    _ValidatedRedirectHandler,
    download,
)

PUBLIC_IP = "93.184.216.34"


def _addrinfo(*addrs: str) -> list[tuple[Any, ...]]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, 0)) for addr in addrs]


def _install_getaddrinfo(monkeypatch: pytest.MonkeyPatch, addrs: list[tuple[Any, ...]]) -> None:
    def fake_getaddrinfo(host: object, port: object, *args: object, **kwargs: object) -> list[tuple[Any, ...]]:
        return addrs

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._offset = 0

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = len(self._data) - self._offset
        chunk = self._data[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


class _FakeOpener:
    def __init__(self, data: bytes = b"", exc: OSError | None = None) -> None:
        self._data = data
        self._exc = exc

    def open(self, req: object, timeout: float | None = None) -> _FakeResponse:
        if self._exc is not None:
            raise self._exc
        return _FakeResponse(self._data)


def _install_opener(monkeypatch: pytest.MonkeyPatch, opener: _FakeOpener) -> None:
    monkeypatch.setattr(stock_fetch, "_build_opener", lambda: opener)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[fe80::1]/",
        "http://0.0.0.0/",
        "http://224.0.0.1/multicast",
        "http://[::ffff:127.0.0.1]/mapped-loopback",
        "https://[::]/unspecified",
    ],
)
def test_literal_non_public_ips_rejected(url: str) -> None:
    with pytest.raises(ValueError, match=r"non-public|non-public IP|not allowed"):
        _validate_url(url)


def test_public_ip_literals_pass_without_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args: object, **kwargs: object) -> Any:
        raise AssertionError("IP literals must not need DNS resolution")

    monkeypatch.setattr(socket, "getaddrinfo", explode)
    assert _validate_url(f"http://{PUBLIC_IP}/x") == f"http://{PUBLIC_IP}/x"
    assert _assert_public_host(PUBLIC_IP) is None
    assert _validate_url("http://[2606:4700:4700::1111]/x") == "http://[2606:4700:4700::1111]/x"
    with pytest.raises(ValueError, match="non-public IP"):
        _assert_public_host("127.0.0.1")


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pass@example.com/x",
        "https://user@example.com/x",
        "http://example.com@127.0.0.1/x",
    ],
)
def test_urls_with_embedded_credentials_rejected(url: str) -> None:
    with pytest.raises(ValueError, match="credentials"):
        _validate_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "gopher://example.com/x",
        "//example.com/x",
        "https:///no-host",
        "https://:8080/no-host",
        "",
    ],
)
def test_non_http_schemes_and_missing_host_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        _validate_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433/",  # 127.0.0.1 as a single decimal integer
        "http://3232235777/",  # 192.168.1.1 as a single decimal integer
        "http://0x7f000001/",  # 127.0.0.1 in hex
        "http://0177.0.0.1/",  # octal first octet
        "http://127.1/",  # inet_aton short form
        "http://999.999.999.999/",  # numeric-looking garbage
    ],
)
def test_noncanonical_numeric_hosts_rejected(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args: object, **kwargs: object) -> Any:
        raise AssertionError("numeric hosts must be rejected before resolution")

    monkeypatch.setattr(socket, "getaddrinfo", explode)
    with pytest.raises(ValueError, match="suspicious host"):
        _validate_url(url)


def test_malformed_ipv6_host_rejected() -> None:
    with pytest.raises(ValueError):
        _validate_url("http://[:::]/")


def test_assert_public_host_rejects_empty_and_numeric() -> None:
    with pytest.raises(ValueError, match="no host"):
        _assert_public_host("")
    with pytest.raises(ValueError, match="suspicious host"):
        _assert_public_host("2130706433")


def test_dns_name_resolving_to_private_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo("10.0.0.5"))
    with pytest.raises(ValueError, match="non-public address"):
        _assert_public_host("evil.example.com")


def test_dns_name_with_any_private_result_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP, "192.168.1.1"))
    with pytest.raises(ValueError, match="non-public address"):
        _assert_public_host("sneaky.example.com")


def test_dns_name_resolving_to_public_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP))
    assert _assert_public_host("images-api.nasa.gov") is None


def test_dns_failure_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(host: object, port: object, *args: object, **kwargs: object) -> Any:
        raise socket.gaierror("name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", failing)
    with pytest.raises(ValueError, match="cannot resolve host"):
        _assert_public_host("no-such-host.example.com")


def test_dns_empty_result_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, [])
    with pytest.raises(ValueError, match="cannot resolve host"):
        _assert_public_host("empty.example.com")


def test_dns_unparsable_result_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo("not-an-ip"))
    with pytest.raises(ValueError, match="unparsable"):
        _assert_public_host("weird.example.com")


def test_redirect_handler_rejects_private_target() -> None:
    handler = _ValidatedRedirectHandler()
    req = urllib.request.Request("https://example.com/start")
    with pytest.raises(ValueError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1/secret")


def test_redirect_handler_rejects_credentials_and_bad_scheme() -> None:
    handler = _ValidatedRedirectHandler()
    req = urllib.request.Request("https://example.com/start")
    with pytest.raises(ValueError, match="credentials"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://user:pass@example.com/next")
    with pytest.raises(ValueError, match="scheme"):
        handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")


def test_redirect_handler_rejects_dns_name_resolving_to_private(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo("169.254.169.254"))
    handler = _ValidatedRedirectHandler()
    req = urllib.request.Request("https://example.com/start")
    with pytest.raises(ValueError, match="non-public address"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/next")


def test_redirect_handler_allows_public_target_and_caps_redirects() -> None:
    handler = _ValidatedRedirectHandler()
    assert handler.max_redirections == 5
    req = urllib.request.Request("https://example.com/start")
    redirected = handler.redirect_request(req, None, 302, "Found", {}, f"http://{PUBLIC_IP}/next")
    assert redirected is not None
    assert redirected.full_url == f"http://{PUBLIC_IP}/next"


def test_download_validation_failure_leaves_dest_intact(tmp_path: Path) -> None:
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"sentinel")
    result = download("http://127.0.0.1/evil", dest)
    assert result["ok"] is False
    assert dest.read_bytes() == b"sentinel"
    assert [p.name for p in tmp_path.iterdir()] == ["stock.bin"]


def test_download_dns_private_failure_leaves_dest_intact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo("10.0.0.5"))
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"sentinel")
    result = download("https://evil.example.com/x", dest)
    assert result["ok"] is False
    assert dest.read_bytes() == b"sentinel"
    assert [p.name for p in tmp_path.iterdir()] == ["stock.bin"]


def test_download_success_replaces_dest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_opener(monkeypatch, _FakeOpener(b"abcd"))
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"old-content")
    result = download(f"http://{PUBLIC_IP}/img", dest)
    assert result == {"ok": True, "path": str(dest), "bytes": 4}
    assert dest.read_bytes() == b"abcd"
    assert [p.name for p in tmp_path.iterdir()] == ["stock.bin"]


def test_download_network_failure_leaves_dest_intact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_opener(monkeypatch, _FakeOpener(exc=OSError("boom")))
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"sentinel")
    result = download(f"http://{PUBLIC_IP}/img", dest)
    assert result["ok"] is False
    assert "boom" in str(result["error"])
    assert dest.read_bytes() == b"sentinel"
    assert [p.name for p in tmp_path.iterdir()] == ["stock.bin"]


def test_download_size_cap_leaves_dest_intact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_opener(monkeypatch, _FakeOpener(b"12345"))
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"sentinel")
    result = download(f"http://{PUBLIC_IP}/img", dest, max_bytes=3)
    assert result == {"ok": False, "error": "size cap exceeded"}
    assert dest.read_bytes() == b"sentinel"
    assert [p.name for p in tmp_path.iterdir()] == ["stock.bin"]


def test_get_json_success_and_size_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_opener(monkeypatch, _FakeOpener(b'{"ok": true}'))
    assert _get_json(f"http://{PUBLIC_IP}/data") == {"ok": True}
    _install_opener(monkeypatch, _FakeOpener(b"x" * 64))
    with pytest.raises(ValueError, match="size cap"):
        _get_json(f"http://{PUBLIC_IP}/data", max_bytes=8)


def test_get_json_rejects_private_before_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode() -> Any:
        raise AssertionError("opener must not be built for a private URL")

    monkeypatch.setattr(stock_fetch, "_build_opener", explode)
    with pytest.raises(ValueError, match="non-public IP"):
        _get_json("http://192.168.1.1/data")


def test_build_opener_installs_validated_redirect_handler() -> None:
    opener = stock_fetch._build_opener()
    assert any(isinstance(handler, _ValidatedRedirectHandler) for handler in opener.handlers)


def test_download_tempfile_failure_leaves_dest_intact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args: object, **kwargs: object) -> Any:
        raise OSError("no space")

    monkeypatch.setattr(stock_fetch.tempfile, "mkstemp", explode)
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"sentinel")
    result = download(f"http://{PUBLIC_IP}/img", dest)
    assert result["ok"] is False
    assert "no space" in str(result["error"])
    assert dest.read_bytes() == b"sentinel"


class _FakeSock:
    def __init__(self) -> None:
        self.opts: list[tuple[Any, ...]] = []

    def setsockopt(self, *args: object) -> None:
        self.opts.append(args)


def test_pinned_http_dials_validated_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP))
    req = urllib.request.Request("http://example.com/img")
    cls = stock_fetch._pinned_subclass(stock_fetch._PinnedHTTPConnection, req)
    assert cls.pinned_ip == PUBLIC_IP
    dialed: list[tuple[Any, ...]] = []
    fake_sock = _FakeSock()

    def fake_create_connection(address: object, timeout: object = None, source_address: object = None) -> _FakeSock:
        dialed.append((address, timeout))
        return fake_sock

    monkeypatch.setattr(socket, "create_connection", fake_create_connection)
    conn = cls("example.com", timeout=7)
    conn.connect()
    assert dialed == [((PUBLIC_IP, 80), 7)]  # validated IP, not the hostname
    assert conn.sock is fake_sock
    assert conn.host == "example.com"  # Host header still uses the real host


def test_pinned_https_wraps_with_real_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP))
    req = urllib.request.Request("https://example.com/img")
    cls = stock_fetch._pinned_subclass(stock_fetch._PinnedHTTPSConnection, req)

    class _FakeContext:
        check_hostname = False

        def __init__(self) -> None:
            self.server_hostname: str | None = None

        def wrap_socket(self, sock: object, server_hostname: str | None = None) -> object:
            self.server_hostname = server_hostname
            return sock

    fake_sock = _FakeSock()
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: fake_sock)
    ctx = _FakeContext()
    conn = cls("example.com", context=ctx)  # type: ignore[arg-type]
    conn.connect()
    assert ctx.server_hostname == "example.com"  # cert/SNI against the real host
    assert conn.sock is fake_sock


def test_pinned_handlers_resolve_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP))
    captured: dict[str, Any] = {}

    def fake_do_open(self: object, http_class: type, req: object, **kwargs: Any) -> str:
        captured["cls"] = http_class
        return "sentinel"

    req = urllib.request.Request("http://example.com/img")
    # do_open lives on AbstractHTTPHandler (HTTP/HTTPS handlers are siblings).
    monkeypatch.setattr(urllib.request.AbstractHTTPHandler, "do_open", fake_do_open)
    handler = stock_fetch._PinnedHTTPHandler()
    assert handler.do_open(object, req) == "sentinel"  # type: ignore[arg-type]
    assert captured["cls"].pinned_ip == PUBLIC_IP
    assert issubclass(captured["cls"], stock_fetch._PinnedHTTPConnection)

    https_handler = stock_fetch._PinnedHTTPSHandler()
    assert https_handler.do_open(object, req) == "sentinel"  # type: ignore[arg-type]
    assert issubclass(captured["cls"], stock_fetch._PinnedHTTPSConnection)


def test_resolve_public_ips_dedupes_and_requires_all_public(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP, PUBLIC_IP))
    assert stock_fetch._resolve_public_ips("example.com") == [PUBLIC_IP]
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP, "10.0.0.1"))
    with pytest.raises(ValueError, match="non-public"):
        stock_fetch._resolve_public_ips("example.com")


def test_build_opener_has_no_env_proxy_or_file_handlers() -> None:
    opener = stock_fetch._build_opener()
    # ProxyHandler({}) registers no proxy_open methods and no env proxies.
    assert all(not getattr(h, "proxies", {}) for h in opener.handlers)
    assert not any(
        isinstance(h, (urllib.request.FileHandler, urllib.request.FTPHandler, urllib.request.DataHandler))
        for h in opener.handlers
    )


def test_download_deadline_exceeded(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_getaddrinfo(monkeypatch, _addrinfo(PUBLIC_IP))
    _install_opener(monkeypatch, _FakeOpener(b"abcd"))
    with pytest.raises(TimeoutError, match="time budget"):
        list(stock_fetch.iter_download_chunks(f"http://{PUBLIC_IP}/img", deadline_s=0.0))


def test_control_characters_in_host_rejected() -> None:
    with pytest.raises(ValueError, match="control characters"):
        _validate_url("http://evil.com\x00.attacker.com/x")


def test_get_text_success_and_size_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_opener(monkeypatch, _FakeOpener(b"<html>page</html>"))
    assert _get_text(f"http://{PUBLIC_IP}/page") == "<html>page</html>"
    _install_opener(monkeypatch, _FakeOpener(b"x" * 64))
    with pytest.raises(ValueError, match="size cap"):
        _get_text(f"http://{PUBLIC_IP}/page", max_bytes=8)


def test_get_text_converts_http_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client

    class _BadOpener:
        def open(self, _req: Any, timeout: float | None = None) -> Any:
            raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(stock_fetch, "_build_opener", lambda: _BadOpener())
    with pytest.raises(OSError, match="HTTP error"):
        _get_text(f"http://{PUBLIC_IP}/page")


def test_get_text_clamps_negative_size_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[int] = []

    class _RecordingOpener:
        def open(self, _req: Any, timeout: float | None = None) -> Any:
            class _Response:
                def __enter__(self) -> _Response:
                    return self

                def __exit__(self, *_a: object) -> None:
                    return None

                def read1(self, size: int) -> bytes:
                    requested.append(size)
                    return b"x" * 8

            return _Response()

    monkeypatch.setattr(stock_fetch, "_build_opener", lambda: _RecordingOpener())
    with pytest.raises(ValueError, match="size cap"):
        _get_text(f"http://{PUBLIC_IP}/page", max_bytes=-2)
    assert requested == [1]  # clamped: never read(-1), which would read the whole body


def test_get_text_enforces_a_total_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    class _TrickleOpener:
        def open(self, _req: Any, timeout: float | None = None) -> Any:
            class _Response:
                def __enter__(self) -> _Response:
                    return self

                def __exit__(self, *_a: object) -> None:
                    return None

                def read1(self, _size: int) -> bytes:
                    return b"x"  # one byte per read, forever

            return _Response()

    clock = iter([0.0, 0.0, 9999.0])  # deadline at 0+timeout, then a check past it
    monkeypatch.setattr(stock_fetch, "_build_opener", lambda: _TrickleOpener())
    monkeypatch.setattr(stock_fetch.time, "monotonic", lambda: next(clock))
    with pytest.raises(OSError, match="time budget"):
        _get_text(f"http://{PUBLIC_IP}/slow")
