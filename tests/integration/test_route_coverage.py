"""Every /api/editors route must be referenced by at least one integration or e2e test.

Coverage is checked textually: a route counts as covered when its path (with
``{param}`` placeholders treated as any single path segment) appears in a test
file under ``tests/integration`` or ``tests/e2e``. A path string cannot tell
GET from POST, so the assertion is per path; the report still names the methods
each missing path serves.
"""

from __future__ import annotations

import re
from pathlib import Path

from vicp.server.web.editors import router

TESTS = Path(__file__).resolve().parents[1]
TEST_DIRS = (TESTS / "integration", TESTS / "e2e")
SELF = Path(__file__).resolve()


def route_paths() -> dict[str, set[str]]:
    """Every route path on the editors router, mapped to the HTTP methods it serves."""
    paths: dict[str, set[str]] = {}
    for route in router.routes:
        methods = getattr(route, "methods", None) or set()
        paths.setdefault(route.path, set()).update(methods)
    return paths


def path_pattern(path: str) -> re.Pattern[str]:
    """The route path as a regex: ``{param}`` matches one path segment, the end must be a boundary."""
    parts = re.split(r"(\{[^}]+\})", path)
    pattern = "".join(r"[^/\"'\s]+" if part.startswith("{") else re.escape(part) for part in parts)
    return re.compile(pattern + r"(?=[\"'\s]|$)")


def corpus_text() -> dict[Path, str]:
    return {
        p: p.read_text(encoding="utf-8")
        for directory in TEST_DIRS
        for p in sorted(directory.glob("*.py"))
        if p.resolve() != SELF
    }


def test_every_editors_route_appears_in_a_test() -> None:
    corpus = corpus_text()
    missing = [
        f"{'/'.join(sorted(methods))} {path}"
        for path, methods in sorted(route_paths().items())
        if not any(path_pattern(path).search(text) for text in corpus.values())
    ]
    assert not missing, f"{len(missing)} editors route(s) with no test:\n" + "\n".join(missing)
