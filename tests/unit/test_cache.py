"""Two-tier function-result cache: SQLite for JSON, process memory for the rest."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from PIL import Image

import vicp.core.cache as cache_mod
from vicp.core.cache import cached
from vicp.core.db import Store


@pytest.fixture
def cache_store(tmp_path: Path) -> Iterator[Store]:
    """A fresh SQLite tier per test, unbound afterwards so tmp stores never leak globally."""
    store = Store(tmp_path / "cache.db")
    cache_mod.bind_store(store)
    cache_mod.clear_memory()
    cache_mod.reset_stats()
    yield store
    cache_mod.clear_memory()
    cache_mod.unbind_store(store)
    store.close()


def test_json_result_roundtrips_through_sqlite(cache_store: Store) -> None:
    calls = 0

    @cached(namespace="test-cache")
    def add(a: int, b: int = 0) -> dict[str, int]:
        nonlocal calls
        calls += 1
        return {"sum": a + b}

    assert add(1, b=2) == {"sum": 3}
    assert calls == 1
    # Kwarg order must not matter: the key sorts arguments.
    assert add.make_key(a=1, b=2) == add.make_key(b=2, a=1)
    # The key names the function for debuggability.
    assert "test_json_result_roundtrips_through_sqlite" in add.make_key(1)
    # Second call is a hit: no recompute.
    assert add(1, b=2) == {"sum": 3} and calls == 1
    assert cache_mod.stats()["hits"] == 1
    # The value really lives in SQLite: drop memory and it still hits.
    key = add.make_key(1, b=2)
    assert cache_store.cache_get(key) == (True, {"sum": 3})
    cache_mod.clear_memory()
    assert add(1, b=2) == {"sum": 3} and calls == 1


def test_non_json_values_stay_in_memory_only(cache_store: Store) -> None:
    image_calls = 0
    tuple_calls = 0

    @cached(namespace="test-cache")
    def make_image(n: int) -> Image.Image:
        nonlocal image_calls
        image_calls += 1
        return Image.new("RGB", (8, 8), (n, 0, 0))

    @cached(namespace="test-cache")
    def with_tuple(n: int) -> dict[str, object]:
        """A dict holding a tuple: dumps fine but never loads back equal, so not SQLite-safe."""
        nonlocal tuple_calls
        tuple_calls += 1
        return {"items": (n, n + 1)}

    img = make_image(7)
    assert isinstance(img, Image.Image) and image_calls == 1
    assert make_image(7) is img and image_calls == 1  # memory hit returns the live object
    assert cache_store.cache_get(make_image.make_key(7)) == (False, None)

    assert with_tuple(1) == {"items": (1, 2)} and tuple_calls == 1
    assert with_tuple(1) == {"items": (1, 2)} and tuple_calls == 1
    assert cache_store.cache_get(with_tuple.make_key(1)) == (False, None)

    # Dropping memory forces a recompute: nothing was persisted.
    cache_mod.clear_memory()
    make_image(7)
    with_tuple(1)
    assert image_calls == 2 and tuple_calls == 2


def test_ttl_expiry_recomputes(cache_store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(cache_mod.time, "time", lambda: now[0])
    calls = 0

    @cached(ttl_s=10, namespace="test-cache")
    def val() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert val() == 1
    assert val() == 1 and calls == 1
    now[0] += 11.0  # past the TTL in both tiers
    assert val() == 2 and calls == 2


def test_zero_ttl_never_hits(cache_store: Store) -> None:
    calls = 0

    @cached(ttl_s=0, namespace="test-cache")
    def val() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert val() == 1
    assert val() == 2 and calls == 2


def test_invalidate_drops_both_tiers(cache_store: Store) -> None:
    calls = 0

    @cached(namespace="test-cache")
    def val(x: int) -> int:
        nonlocal calls
        calls += 1
        return x * 2

    assert val(1) == 2 and calls == 1
    key = val.make_key(1)
    assert cache_store.cache_get(key) == (True, 2)
    val.invalidate(1)
    assert cache_store.cache_get(key) == (False, None)
    assert val(1) == 2 and calls == 2
    assert val.cache_clear() == 1  # one SQLite row removed
    assert cache_store.cache_get(key) == (False, None)


def test_concurrent_calls_are_safe(cache_store: Store) -> None:
    @cached(namespace="test-cache")
    def slow(x: int) -> int:
        cache_mod.time.sleep(0.001)
        return x * 2

    errors: list[BaseException] = []
    results: list[int] = []
    lock = threading.Lock()

    def work(n: int) -> None:
        try:
            got = slow(n % 4)
            with lock:
                results.append(got)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(results) == 32
    assert sorted(results) == sorted((i % 4) * 2 for i in range(32))
    counted = cache_mod.stats()
    assert counted["hits"] + counted["misses"] == 32
