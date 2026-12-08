"""SVG scene tree: deterministic static-subtree hashing and LRU render caching."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import pytest

from vicp.core.svg_scene import (
    RenderStats,
    SubtreeCache,
    SvgNode,
    circle,
    group,
    path,
    rect,
    render,
    static_hash,
    svg,
    text,
)

# static_hash of _cross_process_tree(): the first 16 hex digits of the sha256 over its
# canonical markup. Hardcoded so a change of algorithm (or a move to hash()) fails loudly.
CROSS_PROCESS_HASH = 6391666943186957121

_CROSS_PROCESS_CODE = """
from vicp.core.svg_scene import group, rect, static_hash, svg, text

node = svg(10, 20, [group([rect(1, 2, 3, 4, fill='#fff'), text(5, 6, 'hi & bye')], transform='translate(1 2)')])
print(static_hash(node))
"""


def _cross_process_tree() -> SvgNode:
    return svg(10, 20, [group([rect(1, 2, 3, 4, fill="#fff"), text(5, 6, "hi & bye")], transform="translate(1 2)")])


def test_static_hash_is_deterministic_and_matches_sha256_of_markup() -> None:
    node = _cross_process_tree()
    assert static_hash(node) == CROSS_PROCESS_HASH
    assert static_hash(node) == static_hash(_cross_process_tree())
    digest = hashlib.sha256(render(node).encode("utf-8")).hexdigest()
    assert static_hash(node) == int(digest[:16], 16)


@pytest.mark.parametrize("hash_seed", ["0", "1", "12345"])
def test_static_hash_is_stable_across_processes(hash_seed: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", _CROSS_PROCESS_CODE],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
    )
    assert int(completed.stdout.strip()) == CROSS_PROCESS_HASH


def test_static_hash_distinguishes_different_subtrees() -> None:
    assert static_hash(rect(0, 0, 1, 1)) != static_hash(rect(0, 0, 2, 2))
    assert static_hash(group([rect(0, 0, 1, 1)])) == static_hash(group([rect(0, 0, 1, 1)]))


@pytest.mark.parametrize(
    "node",
    [
        text(0, 0, "hello {name}"),
        rect(0, 0, 1, 1, fill="{color}"),
        group([rect(0, 0, 1, 1), text(0, 0, "{x}")]),
        svg(1, 1, [group([text(0, 0, "a {b} c")])]),
    ],
)
def test_static_hash_rejects_dynamic_subtrees(node: SvgNode) -> None:
    with pytest.raises(ValueError, match="static"):
        static_hash(node)


@pytest.mark.parametrize("content", ["plain", "{unclosed", "closed}", "}{", ""])
def test_lone_braces_are_not_markers(content: str) -> None:
    cache = SubtreeCache()
    stats = RenderStats()
    cache.render(text(0, 0, content), stats)
    assert stats.cache_misses == 1  # treated as static, so it was looked up and cached
    assert cache.get(text(0, 0, content)) is not None


def test_render_counts_hits_and_misses() -> None:
    cache = SubtreeCache()
    tree = svg(10, 10, [rect(0, 0, 1, 1), circle(1, 1, 1)])

    first_stats = RenderStats()
    first = cache.render(tree, first_stats)
    assert first == render(tree)
    assert first_stats == RenderStats(frames=1, nodes=3, cache_hits=0, cache_misses=3)

    second_stats = RenderStats()
    assert cache.render(tree, second_stats) == first
    # The whole static root hits, so no node below it is visited again.
    assert second_stats == RenderStats(frames=1, nodes=1, cache_hits=1, cache_misses=0)
    assert cache.stats() == RenderStats(frames=2, nodes=4, cache_hits=1, cache_misses=3)


def test_dynamic_subtrees_are_never_cached() -> None:
    cache = SubtreeCache()
    tree = svg(10, 10, [text(0, 0, "{label}"), rect(0, 0, 1, 1)])

    first_stats = RenderStats()
    first = cache.render(tree, first_stats)
    assert first == render(tree)
    # Root and text are dynamic (no lookup); only the rect is a static miss.
    assert first_stats == RenderStats(frames=1, nodes=3, cache_hits=0, cache_misses=1)

    second_stats = RenderStats()
    assert cache.render(tree, second_stats) == first
    assert second_stats == RenderStats(frames=1, nodes=3, cache_hits=1, cache_misses=0)


def test_dynamic_nodes_bypass_get_and_put() -> None:
    cache = SubtreeCache()
    node = text(0, 0, "{name}")
    cache.put(node, "<text/>")
    assert cache.get(node) is None


def test_lru_eviction_follows_recent_use() -> None:
    cache = SubtreeCache(max_entries=2)
    a, b, c = rect(0, 0, 1, 1), rect(0, 0, 2, 2), rect(0, 0, 3, 3)
    cache.put(a, "A")
    cache.put(b, "B")
    assert cache.get(a) == "A"  # a becomes the most recently used
    cache.put(c, "C")  # evicts b, the least recently used
    assert cache.get(a) == "A"
    assert cache.get(b) is None
    assert cache.get(c) == "C"
    cache.put(a, "A2")  # re-put refreshes the value and the recency
    assert cache.get(a) == "A2"
    cache.put(b, "B2")  # evicts c
    assert cache.get(c) is None


def test_render_evicts_beyond_max_entries() -> None:
    cache = SubtreeCache(max_entries=1)
    first, second = rect(0, 0, 1, 1), rect(0, 0, 2, 2)
    cache.render(first)
    cache.render(second)  # evicts first
    assert cache.get(first) is None
    assert cache.get(second) is not None


def test_cached_subtree_is_reindented_for_its_depth() -> None:
    cache = SubtreeCache()
    leaf = rect(0, 0, 1, 1)
    shallow = svg(10, 10, [leaf])
    deep = svg(10, 10, [group([group([leaf])])])
    assert cache.render(shallow) == render(shallow)
    deep_stats = RenderStats()
    assert cache.render(deep, deep_stats) == render(deep)
    assert deep_stats.cache_hits == 1  # the leaf is reused three levels down, indented there


def test_render_matches_module_render_on_mixed_trees() -> None:
    cache = SubtreeCache()
    tree = svg(
        100,
        50,
        [
            group(
                [rect(1, 2, 30, 40, fill="#fff", rx=4), text(10, 20, "a < b & c {x}", size=24)],
                transform="translate(1 2)",
                opacity=0.5,
            ),
            path("M 0 0 L 10 10"),
        ],
    )
    expected = render(tree)
    for _ in range(3):
        assert cache.render(tree) == expected


def test_render_without_stats_updates_instance_stats() -> None:
    cache = SubtreeCache()
    cache.render(rect(0, 0, 1, 1))
    assert cache.stats() == RenderStats(frames=1, nodes=1, cache_hits=0, cache_misses=1)


def test_stats_returns_a_copy() -> None:
    cache = SubtreeCache()
    cache.render(rect(0, 0, 1, 1))
    snapshot = cache.stats()
    snapshot.cache_hits = 99
    assert cache.stats() == RenderStats(frames=1, nodes=1, cache_hits=0, cache_misses=1)


def test_clear_drops_entries_but_keeps_stats() -> None:
    cache = SubtreeCache()
    node = rect(0, 0, 1, 1)
    cache.render(node)
    assert cache.get(node) is not None
    before = cache.stats()
    cache.clear()
    assert cache.get(node) is None
    assert cache.stats() == before
    stats = RenderStats()
    assert cache.render(node, stats) == render(node)
    assert stats.cache_misses == 1
