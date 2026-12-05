# vicp — Core/Server architecture (Phase 1 design)

> Design only. No code changes. Produced by the architect subagent for Phase 1 of
> `~/.opencode/plan/vicp-core-server-refactor.md`. Target layout keeps the existing
> single-level package `vicp/` (repo root `/home/opencode/workspace/vicp`) and splits it
> into `vicp/core/` (pure logic) and `vicp/server/` (framework-bound), matching the plan's
> `vicp/vicp/core` + `vicp/vicp/server` (the extra `vicp/` in the plan is the repo root).

## 1. Module responsibility table

### 1.1 `vicp/core/` — pure logic, no framework deps, no I/O at import time

| New path | Moved from | Responsibility | Framework deps? |
|---|---|---|---|
| `core/__init__.py` | (new) | Re-export `__version__`; package marker | none |
| `core/config.py` | `vicp/config.py` | `Settings` (env), `RuntimeConfig` (SQLite-backed), `PoolName`, `Preset`, `Encoder`, `skia_available` | pydantic/pydantic-settings only |
| `core/db.py` | `vicp/db.py` | SQLite store (sessions, actions, blobs, assets, timelines, jobs, functions, voices, settings, cache) | sqlite3, stdlib |
| `core/assets.py` | `vicp/assets.py` | Content-addressed blob store (SHA-256), streaming writer | stdlib |
| `core/uploads.py` | `vicp/uploads.py` | Plain-file large uploads, confined resolution, GC | stdlib |
| `core/cache.py` | `vicp/cache.py` | Two-tier function-result cache (memory LRU + SQLite) | stdlib |
| `core/jobs.py` | `vicp/jobs.py` | Async pools with live-adjustable concurrency, model reuse | asyncio, stdlib |
| `core/log.py` | `vicp/log.py` | Shared file logger, `traced` decorator, stdout tee | stdlib |
| `core/schemas.py` | `vicp/schemas.py` | Pydantic timeline/layer/effect/source models | pydantic |
| `core/sandbox.py` | `vicp/sandbox.py` | AST validation + subprocess execution of custom functions | stdlib |
| `core/sandbox_worker.py` | `vicp/sandbox_worker.py` | Child process running `run` under restricted builtins/rlimits | stdlib |
| `core/voices.py` | `vicp/voices.py` | Voice enrollment validation + record | stdlib, ffmpeg (subprocess) |
| `core/fonts.py` | `vicp/fonts.py` | Cross-platform font discovery, glyph coverage | fonttools |
| `core/catalog.py` | `vicp/catalog.py` | Effects/audio/sfx/transitions/motions/idles/eases/sources/function kinds/style guide | (imports core.media, core.sandbox, core.schemas) |
| `core/service.py` | `vicp/service.py` | Single implementation of every operation; MCP + dashboard are thin callers | core/*, engines/* |
| `core/media/*` | `vicp/media/*` | Compositor, skia canvas, colors, easing, transitions, text, captions, audio, fx, qc, render, ffmpeg | skia/pillow (optional), stdlib |
| `core/engines/*` | `vicp/engines/*` | Blender scene schema + worker, speech TTS/STT, model install/ensure/remove, pyo worker | optional heavy deps (bpy, TTS, whisper) |
| `core/__init__.py` | (new) | Package marker + re-exports of stable public names | none |

Notes:
- `core/media/colors.py` and `core/media/registry.py` are flagged as possibly dead by the audit; verify with vulture before moving, and delete if unused (out of scope for this doc; tracked in Phase 3).
- `core/config.py` owns `Settings`/`RuntimeConfig` because `core/service.py`, `core/jobs.py`, `core/media/compositor.py` and `core/fonts.py` import them. Keeping config in `core` is required to satisfy "core must not import server".

### 1.2 `vicp/server/` — framework-bound (FastAPI, MCP, config, web dashboard)

| New path | Moved from | Responsibility | Framework deps |
|---|---|---|---|
| `server/__init__.py` | (new) | Package marker | none |
| `server/mcp_server.py` | `vicp/mcp_server.py` | MCP tool adapters over `Service` (`build_server`) | mcp, pydantic |
| `server/web/__init__.py` | `vicp/web/__init__.py` | Package marker | none |
| `server/web/app.py` | `vicp/web/app.py` | FastAPI dashboard, auth, upload API, MCP mount (`create_app`) | fastapi, starlette, jinja2, mcp |
| `server/web/templates/` | `vicp/web/templates/` (data) | Jinja templates | (data files) |
| `server/config.py` | (new, thin) | Server-only settings (bind, allowed hosts, Guard knobs) re-exporting `core.config` names; no duplicate logic | fastapi settings only |
| `server/__main__.py` | `vicp/__main__.py` (logic) | CLI dispatch (`serve`/`stdio`/`token`), uvicorn launch | argparse, uvicorn |

### 1.3 Root package (`vicp/`)

| Path | Role |
|---|---|
| `vicp/__init__.py` | Re-exports `__version__`; backward-compat shim namespace |
| `vicp/__main__.py` | Thin shim → `vicp.server.__main__.main` (keeps `python -m vicp` working) |
| `vicp/<old module>.py` | Backward-compat shims (see §4) |
| `vicp/core/`, `vicp/server/` | New homes (§1.1, §1.2) |

## 2. Dependency direction rules

1. **`vicp.core` must never import `vicp.server`.** (No FastAPI/MCP/uvicorn/jinja imports anywhere under `core/`.)
2. **`vicp.server` may import `vicp.core`** (and framework libs).
3. **`vicp.core.media` must not import `vicp.core.engines`** (media stays a leaf-ish layer; engines depend on media, not the reverse). Engines may import `core.media`, `core.config`, `core.schemas`, `core.jobs`.
4. **`vicp.core.catalog` may import `core.cache`, `core.media.*`, `core.sandbox`, `core.schemas`** only.
5. **`vicp.core.service` is the only orchestrator** allowed to import across core subpackages (assets, cache, catalog, config, db, engines, jobs, log, media, sandbox, schemas, uploads, voices, fonts). Other modules must not import `service`.
6. **No top-level imports of optional heavy engines** (`bpy`, `TTS`, `faster_whisper`) anywhere; probe via `importlib.util.find_spec` (see AGENTS.md).
7. **`core/config.py` is the single owner of settings**; `server/config.py` only re-exports / adds server-only knobs.
8. **Shims (§4) are allowed to import both** `core` and `server` for routing, but must contain no logic.

## 3. Import-linter config

Add to `pyproject.toml`:

```toml
[tool.importlinter]
root_packages = ["vicp"]

[[tool.importlinter.contracts]]
name = "core must not import server"
type = "layers"
layers = [
    "vicp.server",
    "vicp.core",
]

[[tool.importlinter.contracts]]
name = "core must not import framework libs"
type = "forbidden"
source_modules = ["vicp.core"]
forbidden_modules = [
    "fastapi", "starlette", "uvicorn", "jinja2", "mcp",
]

[[tool.importlinter.contracts]]
name = "media must not import engines"
type = "forbidden"
source_modules = ["vicp.core.media"]
forbidden_modules = ["vicp.core.engines"]

[[tool.importlinter.contracts]]
name = "engines must not import service"
type = "forbidden"
source_modules = ["vicp.core.engines"]
forbidden_modules = ["vicp.core.service"]

[[tool.importlinter.contracts]]
name = "media must not import service"
type = "forbidden"
source_modules = ["vicp.core.media"]
forbidden_modules = ["vicp.core.service"]
```

Fallback (if `import-linter` is not added as a dep): a pytest check in
`tests/unit/test_import_direction.py` that walks `vicp/core/**/*.py` with `ast`,
collects `Import`/`ImportFrom`, and fails if any target starts with `vicp.server`
or a forbidden framework module. Recommended to keep both during transition.

Add dev dep: `import-linter>=2.0` (optional; pytest fallback always available).

## 4. Proposed file moves (`git mv` list)

All paths relative to repo root. Execute with `git mv` to preserve history.

```
# Package markers
(new)  vicp/core/__init__.py
(new)  vicp/server/__init__.py
(new)  vicp/server/web/__init__.py

# Core: top-level modules
git mv vicp/config.py            vicp/core/config.py
git mv vicp/db.py                vicp/core/db.py
git mv vicp/assets.py            vicp/core/assets.py
git mv vicp/uploads.py           vicp/core/uploads.py
git mv vicp/cache.py             vicp/core/cache.py
git mv vicp/jobs.py              vicp/core/jobs.py
git mv vicp/log.py               vicp/core/log.py
git mv vicp/schemas.py           vicp/core/schemas.py
git mv vicp/sandbox.py           vicp/core/sandbox.py
git mv vicp/sandbox_worker.py    vicp/core/sandbox_worker.py
git mv vicp/voices.py            vicp/core/voices.py
git mv vicp/fonts.py             vicp/core/fonts.py
git mv vicp/catalog.py           vicp/core/catalog.py
git mv vicp/service.py           vicp/core/service.py

# Core: subpackages
git mv vicp/media                vicp/core/media
git mv vicp/engines             vicp/core/engines

# Server
git mv vicp/mcp_server.py        vicp/server/mcp_server.py
git mv vicp/web                 vicp/server/web
git mv vicp/__main__.py         vicp/server/__main__.py

# Root package
# vicp/__init__.py stays (edited to re-export)
```

Notes on relative-import rewrites required after the move:
- `core/media/*` internal relative imports (`from ..config`, `from ..schemas`, `from ..cache`, `from ..fonts`, `from .colors`, etc.) remain valid because the intra-`core` layout is preserved (media/config/fonts are siblings under `core`).
- `core/engines/speech.py`: `from ..jobs`, `from ..media`, `from .models` remain valid.
- `core/service.py`: `from .config`, `from .assets`, `from .media`, `from .engines`, `from .db`, etc. remain valid.
- `core/catalog.py`: `from .cache`, `from .media.audio`, `from .sandbox`, `from .schemas` remain valid.
- `server/mcp_server.py`: rewrite `from .catalog/.db/.engines.blender/.sandbox/.schemas/.service/.voices` → `from ..core.catalog/.db/.engines.blender/.sandbox/.schemas/.service/.voices`.
- `server/web/app.py`: rewrite `from ..assets/.config/.db/.engines.models/.service` → `from ..core.assets/.config/.db/.engines.models/.service`; `from ..mcp_server` → `from ..mcp_server` (now `server/mcp_server`, sibling) — i.e. `from .mcp_server` or `from ..server.mcp_server` (same package).
- `server/__main__.py`: rewrite `from .config/.service/.log/.web.app/.mcp_server` → `from .core.config/.core.service/.core.log/.server.web.app/.server.mcp_server` (or `from vicp.core...`/`from vicp.server...`).
- `core/fonts.py`: lazy `from .config import Settings` stays valid.
- `core/db.py`: lazy `from .voices import Voice` stays valid.
- `core/voices.py`: `from .media import ffmpeg`, `from .assets import check_name` stay valid.

## 4. Backward-compat shim plan

For one release, keep the old module paths working so existing tests (`tests/` import `vicp.service`, `vicp.config`, …) and
external callers keep working. Shims contain no logic.

Approach: at each old path (`vicp/service.py`, `vicp/config.py`, `vicp/db.py`, `vicp/assets.py`, `vicp/uploads.py`,
`vicp/cache.py`, `vicp/jobs.py`, `vicp/log.py`, `vicp/schemas.py`, `vicp/sandbox.py`, `vicp/sandbox_worker.py`,
`vicp/voices.py`, `vicp/fonts.py`, `vicp/catalog.py`, `vicp/mcp_server.py`, `vicp/web/__init__.py`, `vicp/web/app.py`,
`vicp/__main__.py`, `vicp/media/*`, `vicp/engines/*`) create a thin re-export shim.

Preferred shim implementation (module alias, preserves identity and `__all__`-free exports):

```python
# vicp/service.py  (shim, delete in v0.5.0)
import sys
import vicp.core.service as _impl
sys.modules[__name__] = _impl
```

For subpackages (`vicp/media/`, `vicp/engines/`, `vicp/web/`): replace the directory with a namespace shim package
whose `__init__.py` does the same aliasing to the new package, or keep the directory with an `__init__.py` that re-exports.
Simplest robust option:

```python
# vicp/media/__init__.py  (shim)
import sys
import vicp.core.media as _impl
sys.modules[__name__] = _impl
# also alias submodules so `vicp.media.audio` resolves:
import vicp.core.media.audio as _audio
sys.modules["vicp.media.audio"] = _audio
# ... repeat for each submodule
```

Alternatively keep `vicp/media/` as a real package whose `__init__.py` does `from vicp.core.media import *` and each
submodule file is a one-line `from vicp.core.media.audio import *`. The alias approach is cleaner and avoids drift;
use it for top-level modules and the submodule-alias variant for subpackages.

Deprecation: shims emit no warning in v0.4.0 (silent compat). In v0.5.0 remove shims and bump; document in CHANGELOG.

`vicp/__init__.py` keeps `__version__` and gains:

```python
from vicp.core import *  # noqa: F401,F403  (optional, for convenience)
```

but avoid star-import cycles; minimal change is to keep `__version__` and add `core`/`server` attribute access via
normal imports only if needed. Recommend keeping `__init__.py` minimal (version only) to avoid import-time weight.

Entry point: update `pyproject.toml`:

```toml
[project.scripts]
vicp = "vicp.server.__main__:main"
```

and keep `vicp/__main__.py` shim calling `vicp.server.__main__.main()` so `python -m vicp` still works.

## 5. Phase 1 execution checklist

- [ ] Confirm clean working tree (`git status`); create branch `refactor/core-server-split` (or work on main per plan).
- [ ] Create directories: `vicp/core/`, `vicp/core/media/`, `vicp/core/engines/`, `vicp/server/`, `vicp/server/web/`.
- [ ] Add package markers: `vicp/core/__init__.py`, `vicp/server/__init__.py`, `vicp/server/web/__init__.py`.
- [ ] Execute `git mv` list (§4 moves) for all modules/subpackages.
- [ ] Rewrite imports in moved server files (`server/mcp_server.py`, `server/web/app.py`, `server/__main__.py`) per §4 notes.
- [ ] Update `pyproject.toml`: `[tool.hatch.build.targets.wheel] packages = ["vicp"]` (unchanged, since `vicp/` still the package); add import-linter config (§3); add `import-linter` to `dev` extras; update `[project.scripts]` entry point.
- [ ] Create backward-compat shims at all old paths (§4).
- [ ] Add `tests/unit/test_import_direction.py` (AST-based fallback) enforcing core must not import server/framework libs.
- [ ] Run verification in order:
  - [ ] `ruff check vicp tests && ruff format --check vicp tests`
  - [ ] `mypy vicp tests` (strict)
  - [ ] `vulture vicp tests` and `deptry .`
  - [ ] `pytest -q --no-cov -m "not models" -p no:cacheprovider`
  - [ ] `pytest --cov` (100% line+branch gate)
- [ ] Run `import-linter` (`lint-imports`) if installed; else rely on pytest fallback.
- [ ] Docker build: `docker build -t vicp:ci --build-arg TORCH_BACKEND=none --build-arg EXTRAS="stt blender" .`
- [ ] Smoke: `vicp token`, `vicp serve` (localhost, no token) starts; dashboard + MCP mount respond.
- [ ] Update `AGENTS.md`/`README.md` references to new paths (`vicp.core.*`, `vicp.server.*`).
- [ ] Commit with signed commit; do not push until user approves (plan says push to main on release).

## 6. Risks / notes

- `core/config.py` must stay in `core` (not server) because `core/service.py`, `core/jobs.py`, `core/media/compositor.py`, `core/fonts.py` import `Settings`/`RuntimeConfig`/`PoolName`. Moving config to server would violate the dependency rule.
- `core/catalog.py` imports `core.media.audio.SFX/AUDIO_FX` and `core.media.fx.EFFECTS` and `core.sandbox.SIGNATURES`; keep these as core-internal imports (allowed).
- `core/media/text.py` imports `vicp.fonts` (now `core.fonts`) via `from .. import fonts` — still valid after move.
- `vicp/web/app.py` imports `build_server` from `mcp_server`; after move both are under `server/`, so use `from .mcp_server import build_server` (or `from vicp.server.mcp_server`).
- Optional deps (`skia`, `bpy`, `TTS`, `faster-whisper`) remain optional; import-linter and mypy must not force them.
- Coverage gate (100% line+branch) must still pass; shims are trivial and must be covered (tests already import old paths).

## 7. Summary

This design moves all framework-agnostic logic into `vicp/core/` (media, engines, jobs, cache, db, assets, uploads, voices, fonts, log, schemas, sandbox, catalog, service, config) and all framework-bound code into `vicp/server/` (mcp_server, web dashboard + templates, config re-export, CLI). Dependency direction is strictly `server → core`, enforced by import-linter (layers + forbidden contracts) plus a pytest AST fallback. All old import paths are preserved for one release via no-logic module-alias shims, so the 323+ tests and external callers keep working unchanged. No Rust toolchain is required (Python+Skia contract replication per plan); corpus/CLIP deps remain optional extras.
