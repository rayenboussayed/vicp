"""The generated HTTP API reference stays in sync with the FastAPI app it documents."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gen_api_doc.py"
API_DOC = ROOT / "docs" / "API.md"


def _generator() -> ModuleType:
    """Load ``scripts/gen_api_doc.py`` as a module (scripts/ is not an installed package)."""
    spec = importlib.util.spec_from_file_location("gen_api_doc", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_api_doc_is_current() -> None:
    gen = _generator()
    expected = gen.render_api_doc(gen.build_app().openapi())
    assert API_DOC.exists(), f"{API_DOC.relative_to(ROOT)} is missing: run scripts/gen_api_doc.py"
    actual = API_DOC.read_text(encoding="utf-8")
    assert actual == expected, f"{API_DOC.relative_to(ROOT)} is stale: run scripts/gen_api_doc.py"


def test_api_doc_spot_checks_known_routes() -> None:
    gen = _generator()
    spec = gen.build_app().openapi()
    doc = gen.render_api_doc(spec)
    for method, path in (("get", "/healthz"), ("get", "/api/editors/profiles"), ("post", "/api/pipeline/run")):
        assert method in spec["paths"][path], f"{method.upper()} {path} is missing from the app"
        assert gen.route_heading(method, path) in doc, f"{method.upper()} {path} is missing from docs/API.md"
