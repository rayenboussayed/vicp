# vicp — agent notes

Battery-included MCP video server. `Service` (`vicp/core/service.py`) implements every
operation once; MCP tools (`vicp/server/mcp_server.py`) and the dashboard
(`vicp/server/web/`) are thin callers. Pure logic lives in `vicp/core/` (never
imports `vicp/server` or framework libs - enforced by import-linter contracts in
`pyproject.toml`); old flat import paths (`vicp.service` etc.) are shims, removed
in v0.5.0. Timelines are integer frames at fixed fps; sizes/positions are
fractions of the frame.

## Setup

- Python **3.13** for full extras (`bpy==5.3.0` ships cp313 wheels only;
  `requires-python = >=3.12,<3.15`). CI and `Dockerfile` pin 3.13.
- System packages for local install: `ffmpeg`, `espeak-ng`, fonts with needed
  coverage (`fonts-noto-core` for Arabic).
- Install: `pip install -e ".[dev,stt]" "imageio-ffmpeg>=0.4,<1"` (add
  `tts`/`blender`/`graphics` extras as needed, plus `nle` (OpenTimelineIO),
  `clip` (corpus embeddings), `analysis` (PySceneDetect), `lottie` (thorvg);
  PyTorch comes separately via torch-backend install). There is no `all` extra.
- Pre-commit hooks run `language: system`, so **activate `.venv` before
  committing** or mypy/vulture/deptry/pytest run against the wrong env.
- `cp .env.example .env`, set `VICP_TOKEN` (`vicp token` prints one) before
  `docker compose up -d --build`. Port binds 127.0.0.1 unless `VICP_BIND` set —
  put TLS in front before exposing; `vicp serve` refuses a public bind without
  a token.

## Verify (this order; CI runs them as `checks → tests → docker`)

1. `ruff check vicp tests && ruff format --check vicp tests`
2. `mypy vicp tests` (strict; `tests.*` has `ignore_errors`, heavy third-party
   modules have `ignore_missing_imports` — don't add ignores for `vicp.*`)
3. `vulture vicp tests` and `deptry .`
4. `pytest -q --no-cov -m "not models" -p no:cacheprovider` — default local/CI
   run. `-m models` downloads ~215 MB weights; `pytest --cov` enforces
   **100% line+branch** (`fail_under = 100`, child processes included).
5. Docker: `docker build -t vicp:ci --build-arg TORCH_BACKEND=none --build-arg EXTRAS="stt blender" .`

Test quirks: fixtures build real media with ffmpeg/Pillow (never mocks);
system `ffmpeg` must exist. `filterwarnings` turns `DeprecationWarning` from
`vicp.*` into an error — stay on current APIs. Perf/memory suites assume an
idle machine.

## Conventions that differ from defaults

- Line length 120; ruff `PLR0913/PLR0917/PLR0915`, `PLC0415` ignored on purpose:
  keyword-rich typed signatures become MCP tool schemas, `build_server` is a
  flat declaration list, heavy engines import lazily.
- Heavy optional engines (`bpy`, `TTS`, `faster_whisper`) must be probed with
  `importlib.util.find_spec`, never imported at module top (see
  `engine_availability`). With the bpy wheel, `bmesh`/`mathutils` import only
  after `bpy`.
- Sandbox custom functions run under `python -I` with restricted builtins and
  rlimits; on a shared host turn `eval_enabled` off.
- Deps: no MoviePy (direct ffmpeg pipes in `media/ffmpeg.py`); `pillow>=13,<14`; `opentelemetry-api<1.47`
  ceiling (fastapi >=0.166 fixed its positional `get_logger` call); coqui-tts
  needs the explicit `six` pin; `bpy>=5.3.0,<5.4` ships cp313 wheels only.
  Don't bump these majors blindly.
- Graphics: optional `skia` backend (`VICP_GRAPHICS_BACKEND=skia`, `.[graphics]` extra) for
  anti-aliased vector paths, harfbuzz text shaping, filters and SVG/PDF export. Falls back to
  Pillow when skia cannot import (needs system `libegl1`). `Compositor.backend` reports the
  active one; `vicp/core/media/skia_canvas.py` is the integration point. Don't make skia a hard dep.
- CI (`ci.yml`) triggers on `push` to `main` and every `pull_request`, with
  `cancel-in-progress`. Concurrency group is per-ref.

## Design decisions

### D-001: core/server split with enforced import direction
- Status: accepted.
- Context: logic was entangled with FastAPI/MCP wiring.
- Options: (A) keep a flat package, (B) split `core/` and `server/` with import-linter contracts.
- Decision: B. `vicp/core/` never imports `vicp/server/` or framework libraries; the old flat paths were
  removed in v0.5.0.
- Consequences: every feature is usable from library code, the MCP server and the dashboard; contracts
  fail CI on violations.

### D-002: the Timeline is the single interchange format
- Status: accepted.
- Decision: every feature (film import, shot sequences, scenes, compound clips, NLE export) compiles to
  or consumes `Timeline`: integer frames at a fixed fps, sizes and positions as fractions of the frame.
- Consequences: features compose without new renderers; stored timelines, the render spec and the
  editors all share one schema.

### D-003: Python Skia replaces the Rust/Skia fframes renderer
- Status: accepted (documented as partial in `docs/feature-parity-matrix.md`).
- Context: the objective requires a Python-only ecosystem.
- Options: (A) embed the Rust renderer, (B) implement the same drawing surface with `skia-python`
  and a Pillow fallback.
- Decision: B. `vicp/core/media/skia_canvas.py` is the integration point; Pillow covers everything when
  Skia cannot import.

### D-004: MCP tools and editors are thin callers of `Service`
- Status: accepted.
- Decision: one `Service` method per operation; `vicp/server/mcp_server.py` registers typed wrappers
  and `vicp/server/web/` routes call the same methods. No business logic in either layer.
- Consequences: every MCP tool and dashboard page stays in lockstep with the Service; a feature without a surface is an
  audit finding, not a second implementation.
