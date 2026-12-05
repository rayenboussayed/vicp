# vicp — agent notes

Battery-included MCP video server. `Service` (`vicp/service.py`) implements every
operation once; MCP tools (`vicp/mcp_server.py`) and the dashboard (`vicp/web/`)
are thin callers. Timelines are integer frames at fixed fps; sizes/positions are
fractions of the frame.

## Setup

- Python **3.13** for full extras (`bpy==5.3.0` ships cp313 wheels only;
  `requires-python = >=3.12,<3.15`). CI and `Dockerfile` pin 3.13.
- System packages for local install: `ffmpeg`, `espeak-ng`, fonts with needed
  coverage (`fonts-noto-core` for Arabic).
- Install (README's `.[all,dev]` is stale — there is no `all` extra):
  `pip install -e ".[dev,stt]" "imageio-ffmpeg>=0.4,<1"` (add `tts`/`blender`
  extras as needed; PyTorch comes separately via torch-backend install).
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
- Deps: `pillow<12` until moviepy lifts its cap; `opentelemetry-api<1.46`
  until fastapi fixes its positional `get_logger` call; coqui-tts needs the
  explicit `six` pin. Don't bump these majors blindly.
- Graphics: optional `skia` backend (`VICP_GRAPHICS_BACKEND=skia`, `.[graphics]` extra) for
  anti-aliased vector paths, harfbuzz text shaping, filters and SVG/PDF export. Falls back to
  Pillow when skia cannot import (needs system `libegl1`). `Compositor.backend` reports the
  active one; `vicp/media/skia_canvas.py` is the integration point. Don't make skia a hard dep.
- CI (`ci.yml`) triggers on `push` to `main` and every `pull_request`, with
  `cancel-in-progress`. Concurrency group is per-ref.
