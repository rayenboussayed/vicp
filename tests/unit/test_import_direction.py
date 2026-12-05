"""AST-based import-direction guard (fallback for import-linter).

Ensures ``vicp.core`` never imports ``vicp.server`` or framework-only modules,
and that the media/engines layers respect the documented dependency rules.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "vicp" / "core"

FORBIDDEN_FRAMEWORK = {"fastapi", "starlette", "uvicorn", "jinja2", "mcp"}


def _iter_py(root: Path):
    yield from root.rglob("*.py")


def _collect_imports(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return []
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.append(node.module)
            if node.level and node.module:
                # relative import within core; resolve roughly
                pass
    return mods


def test_core_does_not_import_server() -> None:
    offenders: list[str] = []
    for path in _iter_py(ROOT):
        for mod in _collect_imports(path):
            if mod == "vicp.server" or mod.startswith("vicp.server."):
                offenders.append(f"{path}: {mod}")
    assert not offenders, "core must not import server:\n" + "\n".join(offenders)


def test_core_does_not_import_framework_libs() -> None:
    offenders: list[str] = []
    for path in _iter_py(ROOT):
        for mod in _collect_imports(path):
            top = mod.split(".")[0]
            if top in FORBIDDEN_FRAMEWORK:
                offenders.append(f"{path}: {mod}")
    assert not offenders, "core must not import framework libs:\n" + "\n".join(offenders)


def test_media_does_not_import_engines_or_service() -> None:
    media_root = ROOT / "media"
    offenders: list[str] = []
    for path in _iter_py(media_root):
        for mod in _collect_imports(path):
            if mod.startswith("vicp.core.engines") or mod == "vicp.core.service":
                offenders.append(f"{path}: {mod}")
            # relative: from ..engines / ..service
            if mod in {"..engines", "..service"}:
                offenders.append(f"{path}: {mod}")
    # also catch relative imports resolved: check raw text for 'from ..engines' / 'from ..service'
    for path in _iter_py(media_root):
        text = path.read_text()
        for bad in ("from ..engines", "from ..service", "import ..engines", "import ..service"):
            if bad in text:
                offenders.append(f"{path}: {bad}")
    assert not offenders, "media must not import engines/service:\n" + "\n".join(offenders)


def test_engines_does_not_import_service() -> None:
    engines_root = ROOT / "engines"
    offenders: list[str] = []
    for path in _iter_py(engines_root):
        text = path.read_text()
        if "from ..service" in text or "vicp.core.service" in text:
            offenders.append(str(path))
    assert not offenders, "engines must not import service:\n" + "\n".join(offenders)
