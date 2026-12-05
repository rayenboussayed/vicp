"""Logging: one ``vicp`` logger, a file handler shared by all processes, and the ``traced`` decorator."""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import io
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import ParamSpec, TextIO, TypeVar, cast, overload

P = ParamSpec("P")
R = TypeVar("R")
LOG = logging.getLogger("vicp")
_TRACE_DEPTH = threading.local()


class _SharedFileHandler(logging.FileHandler):
    """Append-only handler for a log file that several processes write to.

    POSIX appends a ``write`` atomically. Windows does not: the C runtime seeks to the end of the file and
    then writes, so two workers logging at the same moment can overwrite each other's line. Every record is
    therefore written under a one-byte lock of the file (see ``_lock_writes``).
    """

    def emit(self, record: logging.LogRecord) -> None:
        stream = self.stream
        if stream is None:  # closed handler: there is no file left to write to
            return
        with _lock_writes(stream):
            super().emit(record)
            stream.flush()
            fd = stream.fileno()  # no buffering in user space: the bytes are on disk before the caller gets back
            with contextlib.suppress(OSError):
                os.fsync(fd)


class _Msvcrt:
    """The part of the Windows-only ``msvcrt`` module used here (its stub is empty on other platforms)."""

    LK_LOCK: int
    LK_UNLCK: int

    def locking(self, fd: int, mode: int, nbytes: int, /) -> None: ...


def _appends_need_locking() -> bool:
    """Whether appends to a shared file need an explicit lock on this platform (Windows)."""
    return os.name == "nt"


@contextlib.contextmanager
def _lock_writes(stream: io.TextIOBase) -> Iterator[None]:
    """Serialise one write to ``stream`` where the OS needs the help.

    The lock is a byte of the log file itself (locking past the end of a new file is allowed). It only
    keeps *our* writers apart, which is enough: every process of the run logs through this handler. A
    lock that cannot be taken must not lose the record, so the write then happens unlocked - an
    interleaved line is better than a hole.
    """
    if not _appends_need_locking():
        yield
        return
    msvcrt = cast(_Msvcrt, importlib.import_module("msvcrt"))  # no other platform ever loads it

    fd = stream.fileno()
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


class _StdoutTee(io.TextIOBase):
    """Capture ``print`` output so it lands in the ``.log`` file while staying visible on the console.

    ``setup_logging`` installs this as ``sys.stdout`` whenever a log file is configured. Each complete
    line is emitted back to the ``vicp`` logger (which the file handler persists), and the original
    (un-redirected) stdout is written to as well. The emit call goes through the file handler only, so
    neither this tee nor the logger recurses.
    """

    def __init__(self, mirror: TextIO | None, logger: logging.Logger, console: TextIO | None = None) -> None:
        self._mirror = mirror
        self._logger = logger
        # The stream console log records go to. A reconfiguration (two servers sharing one process)
        # must not hand the previous tee back to a StreamHandler: the tee would emit the record again.
        self._console = console if console is not None else mirror
        self._buffer = ""

    def write(self, s: str) -> int:
        text = s
        self._buffer += text
        if self._mirror is not None:
            try:
                self._mirror.write(text)
                self._mirror.flush()
            except (OSError, ValueError):
                pass
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line != "":
                self._logger.info(line)
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self._logger.info(self._buffer)
            self._buffer = ""
        if self._mirror is not None:
            with contextlib.suppress(OSError, ValueError):
                self._mirror.flush()

    def isatty(self) -> bool:
        if self._mirror is None:
            return False
        try:
            return bool(self._mirror.isatty())
        except (OSError, ValueError, AttributeError):
            return False


def debug_mode(env: Mapping[str, str] | None = None) -> bool:
    """Is the run in debug mode? ``VICP_DEBUG=1`` (or true/yes/on) turns it on."""
    env = os.environ if env is None else env
    return env.get("VICP_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def default_level(env: Mapping[str, str] | None = None) -> str:
    """The minimum log level of this run: ``DEBUG`` in debug mode, ``INFO`` otherwise."""
    return "DEBUG" if debug_mode(env) else "INFO"


def default_log_file(data_dir: str | Path) -> Path:
    """The log file of a run: ``{data_dir}/logs/vicp_<timestamp>.log`` (one file per run)."""
    return Path(data_dir) / "logs" / f"vicp_{datetime.now(UTC):%Y%m%d_%H%M%S}.log"


def setup_logging(log_file: Path | None, file_level: str, console_level: str | None) -> None:
    """(Re)configure the ``vicp`` logger.

    Args:
        log_file: Appended to (UTF-8); ``None`` disables file logging.
        file_level: Minimum level written to ``log_file``.
        console_level: Minimum level printed to stdout; ``None`` disables console output.
    """
    LOG.setLevel(logging.DEBUG)
    LOG.propagate = False
    for handler in list(LOG.handlers):
        LOG.removeHandler(handler)
        handler.close()
    orig_stdout = sys.stdout
    if isinstance(orig_stdout, _StdoutTee) and orig_stdout._console is not None:
        orig_stdout = orig_stdout._console
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = _SharedFileHandler(log_file, encoding="utf-8")
        fh.setLevel(file_level)
        fmt = "%(asctime)s.%(msecs)03d | %(levelname)-7s | pid=%(process)-6d | %(message)s"
        fh.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
        LOG.addHandler(fh)
    if console_level is not None:
        if isinstance(orig_stdout, io.TextIOWrapper):  # legacy Windows code pages must not crash on titles
            orig_stdout.reconfigure(errors="replace")
        sh = logging.StreamHandler(orig_stdout)
        sh.setLevel(console_level)
        sh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        LOG.addHandler(sh)
    if log_file is not None:
        tee = _StdoutTee(None, LOG, console=orig_stdout)
        sys.stdout = tee
    if not LOG.handlers:
        LOG.addHandler(logging.NullHandler())


def speed_text(media_seconds: float, wall_seconds: float) -> str:
    """Throughput as ``"3.20x realtime"`` (media seconds processed per wall second)."""
    if media_seconds <= 0 or wall_seconds <= 0:
        return "n/a"
    return f"{media_seconds / wall_seconds:.2f}x realtime"


@overload
def traced(fn: Callable[P, R], /) -> Callable[P, R]: ...  # noqa: UP047


@overload
def traced(label: str | None = None, /, level: int = logging.INFO) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def traced(  # noqa: UP047
    label_or_fn: Callable[P, R] | str | None = None, /, level: int = logging.INFO
) -> Callable[[Callable[P, R]], Callable[P, R]] | Callable[P, R]:
    """Operation decorator: stdout spec lines plus structured log lines with a health snapshot.

    Use ``@traced`` directly or ``@traced("label", level)``. Keeps the ``[START] name`` / ``[END] name``
    print form (captured into ``.log`` by :func:`setup_logging`), adds ``START/END`` machine state and a
    ``FAIL`` line. The health line comes from the local :func:`health_check` only.
    """

    def wrap(fn: Callable[P, R], label: str | None) -> Callable[P, R]:
        op = label or fn.__qualname__
        callback_name = getattr(fn, "__name__", "<unknown>")

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                _TRACE_DEPTH.depth = getattr(_TRACE_DEPTH, "depth", 0) + 1
                t0 = time.perf_counter()
                print(f"[START] {callback_name}")
                LOG.log(level, "START %s | %s", op, health_check(op))
                try:
                    result = await fn(*args, **kwargs)
                except BaseException as exc:
                    elapsed = time.perf_counter() - t0
                    LOG.error("FAIL  %s | %.3fs | %s: %s", op, elapsed, type(exc).__name__, exc)
                    _TRACE_DEPTH.depth -= 1
                    raise
                elapsed = time.perf_counter() - t0
                print(f"[END] {callback_name} - Elapsed time: {elapsed:.6f} seconds")
                LOG.log(level, "END   %s | %.3fs | %s", op, elapsed, health_check(op))
                _TRACE_DEPTH.depth -= 1
                return cast(R, result)

            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            _TRACE_DEPTH.depth = getattr(_TRACE_DEPTH, "depth", 0) + 1
            t0 = time.perf_counter()
            print(f"[START] {callback_name}")
            LOG.log(level, "START %s | %s", op, health_check(op))
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                elapsed = time.perf_counter() - t0
                LOG.error("FAIL  %s | %.3fs | %s: %s", op, elapsed, type(exc).__name__, exc)
                _TRACE_DEPTH.depth -= 1
                raise
            elapsed = time.perf_counter() - t0
            print(f"[END] {callback_name} - Elapsed time: {elapsed:.6f} seconds")
            LOG.log(level, "END   %s | %.3fs | %s", op, elapsed, health_check(op))
            _TRACE_DEPTH.depth -= 1
            return result

        return cast(Callable[P, R], wrapper)

    if callable(label_or_fn):
        return wrap(label_or_fn, None)
    label = label_or_fn if isinstance(label_or_fn, str) or label_or_fn is None else str(label_or_fn)

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        return wrap(fn, label)

    return decorate


def redact_url(raw: str) -> str:
    """Return a URL with secret-ish query parameters redacted for logging, never password/full token."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    try:
        parsed = urlsplit(str(raw))
    except ValueError:
        return str(raw)
    if parsed.fragment or parsed.query:
        sensitive = {"token", "key", "auth", "sig", "signature", "secret", "password", "pass", "bearer"}
        kept = [
            (k, "<redacted>" if k.split("-", 1)[-1].lower() in sensitive or len(v) > 48 else v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        ]
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(kept, doseq=True), None))
    return str(raw)


def safe_path_text(path: Path, *, home: Path | None = None) -> str:
    """Render a path for logs while folding the home folder to ``~`` so it stays readable."""
    source = Path(home) if home is not None else Path.home()
    try:
        rel = Path(path).resolve().relative_to(source.resolve())
    except (OSError, ValueError):
        return str(path)
    return "~/" + ("", rel.as_posix())[bool(rel.parts)]


def _bootstrap_health(label: str) -> str:
    """A health line for when ``psutil`` cannot be imported yet (best effort, stdlib only)."""
    import platform

    return f"health {label}: bootstrap | os={platform.system()} | python={platform.python_version()}"


def health_check(label: str = "step") -> str:
    """A compact, secret-free system health record (psutil: cpus, cpu percent, ram, disk)."""
    try:
        import psutil
    except ImportError:
        return _bootstrap_health(label)
    try:
        vm = psutil.virtual_memory()
        cpus = psutil.cpu_count(logical=True) or 1
        cpu_pct = psutil.cpu_percent(interval=None)
        anchor = str(Path.cwd().anchor)
        disk = psutil.disk_usage(anchor)
        mb = 1024 * 1024
        gb = 1024 * 1024 * 1024
        return (
            f"health {label}: cpus={cpus} | cpu_percent={cpu_pct:.2f} | "
            f"ram_total={vm.total // mb}MB | ram_available={vm.available // mb}MB | "
            f"disk_free={disk.free // gb}GB"
        )
    except Exception:
        return _bootstrap_health(label)


def system_profile(*, data_dir: Path | None = None, log_path: Path | None = None) -> str:
    """A compact, secret-free system snapshot for logs, as a single line of key=value pairs (psutil only)."""
    import platform

    try:
        import psutil
    except ImportError:
        return "system profile unavailable during bootstrap"
    try:
        vm = psutil.virtual_memory()
        cpus = psutil.cpu_count(logical=True) or 1
        cpu_pct = psutil.cpu_percent(interval=None)
        mb = 1024 * 1024
        parts = [
            f"os={platform.system()}",
            f"python={platform.python_version()}",
            f"cpus={cpus}",
            f"cpu_percent={cpu_pct:.2f}",
            f"ram_total={vm.total // mb}MB",
            f"ram_available={vm.available // mb}MB",
        ]
        try:
            anchor = str(Path(data_dir).anchor) if data_dir is not None else str(Path.cwd().anchor)
            disk = psutil.disk_usage(anchor)
            parts.append(f"disk_free={disk.free // (1024 * 1024 * 1024)}GB")
        except Exception as exc:
            LOG.debug("could not read disk usage: %s", exc)
        if data_dir is not None:
            parts.append(f"data_dir={safe_path_text(Path(data_dir))}")
        else:
            parts.append("data_dir=<not-set>")
        parts.append(f"log={safe_path_text(log_path)}" if log_path is not None else "log=<none>")
        return " | ".join(parts)
    except Exception:
        return "system profile unavailable during bootstrap"
