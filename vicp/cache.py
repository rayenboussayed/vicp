"""Two-tier function-result cache for pure, expensive lookups.

SQLite tier (``cache_entries`` in :class:`~vicp.db.Store`) holds return values that
survive a JSON round trip unchanged (dict/list/str/int/float/bool/None), so they are
shared by every process on the same data directory. Everything else (PIL Images,
ndarrays, model objects) stays in a process-local LRU dict capped at 256 entries.

Use ``@cached`` only on pure functions with no side effects (probes, font lookups,
catalog snapshots, hardware polls). Never on methods that create sessions, submit
jobs, upload blobs or log actions: a cached side effect would silently not happen.

Both tiers are guarded by locks, TTL expiry recomputes on next call, and any cache
failure (unserializable value, closed database, corrupt row) falls back to recompute
or to the memory tier -- the cache never crashes its caller.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar, cast

from .db import JsonValue, Store

P = ParamSpec("P")
T = TypeVar("T")

# -- memory tier: process-local LRU for non-JSON values (and JSON values with no DB) ------
_MEMORY_MAX = 256


@dataclass
class _MemoryEntry:
    """One memory-tier record: the live object plus its expiry (None never expires)."""

    value: Any
    expires_at: float | None


_MEMORY: collections.OrderedDict[str, _MemoryEntry] = collections.OrderedDict()
_MEMORY_LOCK = threading.RLock()

# -- SQLite binding: the Service hands us its Store; without one we stay in memory ------
_STORE: Store | None = None
_STORE_LOCK = threading.RLock()


def bind_store(store: Store | None) -> None:
    """Point the SQLite tier at ``store`` (called by ``Service.__init__``)."""
    global _STORE  # noqa: PLW0603
    with _STORE_LOCK:
        _STORE = store


def unbind_store(store: Store) -> None:
    """Forget ``store``, but only if it is still the bound one (lets tests nest safely)."""
    global _STORE  # noqa: PLW0603
    with _STORE_LOCK:
        if _STORE is store:
            _STORE = None


def _get_store() -> Store | None:
    with _STORE_LOCK:
        return _STORE


# -- stats for health(): cumulative hits/misses plus the live memory footprint -------------
_STATS_LOCK = threading.Lock()
_HITS = 0
_MISSES = 0


def _record_hit() -> None:
    global _HITS  # noqa: PLW0603
    with _STATS_LOCK:
        _HITS += 1


def _record_miss() -> None:
    global _MISSES  # noqa: PLW0603
    with _STATS_LOCK:
        _MISSES += 1


def stats() -> dict[str, int]:
    """Cache counters for ``Service.health()``: hits, misses and live memory entries."""
    with _STATS_LOCK:
        hits, misses = _HITS, _MISSES
    with _MEMORY_LOCK:
        size = len(_MEMORY)
    return {"hits": hits, "misses": misses, "memory_size": size, "memory_max": _MEMORY_MAX}


def reset_stats() -> None:
    """Zero the hit/miss counters (tests only; production counts are cumulative)."""
    global _HITS, _MISSES
    with _STATS_LOCK:
        _HITS, _MISSES = 0, 0


def clear_memory(prefix: str | None = None) -> None:
    """Drop memory-tier entries: all of them, or only keys starting with ``prefix``."""
    with _MEMORY_LOCK:
        if prefix is None:
            _MEMORY.clear()
        else:
            for key in [k for k in _MEMORY if k.startswith(prefix)]:
                del _MEMORY[key]


def invalidate(key: str) -> None:
    """Drop one entry by exact key from both tiers; missing keys are a no-op."""
    with _MEMORY_LOCK:
        _MEMORY.pop(key, None)
    store = _get_store()
    if store is not None:
        with contextlib.suppress(Exception):
            store.cache_invalidate(key)


# -- keys: scope + qualified name + stable JSON dump of the call arguments -----------------
def make_key(
    func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], namespace: str | None = None
) -> str:
    """Stable key for one call: identical calls (kwarg order aside) share a key.

    Arguments serialize with ``default=str`` (Paths, enums, ... become text) and
    ``sort_keys=True``; unserializable argument *values* still key stably via str().
    """
    scope = namespace or func.__module__
    payload = json.dumps({"args": list(args), "kwargs": kwargs}, default=str, sort_keys=True)
    return f"{scope}:{func.__qualname__}:{payload}"


# -- values: only exact JSON round trips may live in SQLite --------------------------------
_JSON_TYPES = (dict, list, str, int, float, bool, type(None))


def _is_jsonable(value: Any) -> bool:
    """True when ``value`` survives SQLite TEXT storage byte-identical.

    The top level must be a plain JSON type (a tuple or frozenset already fails
    here), and the parsed-back value must equal the original, so a dict holding a
    tuple or an int-keyed dict falls through to the memory tier instead of coming
    back with silently changed types.
    """
    if not isinstance(value, _JSON_TYPES):
        return False
    try:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return False
    try:
        return bool(json.loads(raw) == value)
    except ValueError:
        return False


# -- decorator: the only public caching API --------------------------------------------------
def cached(ttl_s: float | None = None, namespace: str | None = None) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Cache a pure function's results with an optional TTL in seconds.

    Lookup order per call: memory tier, then SQLite tier, then recompute. JSON-able
    results persist in SQLite when a Store is bound (otherwise memory); anything
    else lives in memory. Expired entries in either tier recompute transparently.
    """
    if ttl_s is not None and ttl_s < 0:
        raise ValueError("ttl_s must be non-negative")

    def decorate(func: Callable[P, T]) -> Callable[P, T]:
        scope = namespace or func.__module__
        prefix = f"{scope}:{func.__qualname__}:"

        def _store_result(key: str, result: T, now: float) -> None:
            expires_at = now + ttl_s if ttl_s is not None else None
            if _is_jsonable(result):
                store = _get_store()
                if store is not None:
                    # SQLite rejected it (locked, closed, corrupt): memory keeps us warm.
                    with contextlib.suppress(Exception):
                        store.cache_set(key, cast("JsonValue", result), expires_at)
                        return
            # Non-JSON values, unserializable payloads, or no Store bound: memory tier.
            with _MEMORY_LOCK:
                _MEMORY[key] = _MemoryEntry(result, expires_at)
                _MEMORY.move_to_end(key)
                while len(_MEMORY) > _MEMORY_MAX:
                    _MEMORY.popitem(last=False)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            key = make_key(func, args, kwargs, namespace)
            now = time.time()
            # Fast tier first: live objects, no (de)serialization.
            with _MEMORY_LOCK:
                entry = _MEMORY.get(key)
                if entry is not None:
                    if entry.expires_at is None or entry.expires_at > now:
                        _MEMORY.move_to_end(key)
                        _record_hit()
                        return cast("T", entry.value)
                    del _MEMORY[key]
            # Persistent tier: shared across processes on one data directory.
            store = _get_store()
            if store is not None:
                found: bool = False
                value: JsonValue = None
                with contextlib.suppress(Exception):
                    found, value = store.cache_get(key, now)
                if found:
                    _record_hit()
                    return cast("T", value)
            _record_miss()
            result = func(*args, **kwargs)
            _store_result(key, result, now)
            return result

        def invalidate_call(*args: P.args, **kwargs: P.kwargs) -> None:
            """Drop this function's cached result for one argument set from both tiers."""
            invalidate(make_key(func, args, kwargs, namespace))

        def clear_function_cache() -> int:
            """Drop every cached result of this function from both tiers.

            Returns the SQLite rows removed (0 with no Store bound).
            """
            clear_memory(prefix)
            store = _get_store()
            if store is None:
                return 0
            with contextlib.suppress(Exception):
                return store.cache_clear(prefix)
            return 0

        def make_key_call(*args: P.args, **kwargs: P.kwargs) -> str:
            """The cache key this call would use (key-stability tests, debugging)."""
            return make_key(func, args, kwargs, namespace)

        any_wrapper = cast("Any", wrapper)
        any_wrapper.invalidate = invalidate_call
        any_wrapper.cache_clear = clear_function_cache
        any_wrapper.make_key = make_key_call
        return wrapper

    return decorate
