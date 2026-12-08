# Architecture

Technical reference for how vicp is put together: the `core` / `server` split, the
service layer, the MCP server, the FastAPI dashboard and editors, the pipeline system,
provider routing, the SQLite store, checkpoints and the decision log.

Everything below is grounded in the current tree (`vicp/`, `pipeline_defs/`,
`pyproject.toml`).

## 1. Overview

vicp is an MCP video server. One `Service` object implements every operation; the MCP
tools and the web dashboard are thin callers. Media work is done by local engines
(compositor, ffmpeg, pyo, Blender, coqui-tts, faster-whisper) and state lives in SQLite
plus content-addressed blobs.

```
                       ┌───────────────────────────────┐
   AI agent ──MCP─────▶│ vicp/server/mcp_server.py     │─┐
                       │ 103 MCP tools + 1 prompt      │ │
                       └───────────────────────────────┘ │
                                                         │
                       ┌───────────────────────────────┐ │
 operator ──HTTP─────▶│ vicp/server/web/app.py        │─┤
                       │ FastAPI + htmx dashboard      │ │
                       │ 4 editor pages + JSON routers │ │
                       └───────────────────────────────┘ │
                                                         ▼
                       ┌───────────────────────────────────────────┐
                       │ vicp/core/service.py                      │
                       │ the single implementation of every op     │
                       └───────┬───────────────────────┬───────────┘
                               │                       │
             ┌─────────────────▼──────────┐   ┌────────▼──────────────────────────────┐
             │ core/media   core/engines  │   │ core/pipelines                         │
             │ compositor   faster-whisper│   │ runner + YAML manifests                │
             │ ffmpeg       coqui-tts     │   │ checkpoint store + budget              │
             │ render, qc   Blender, pyo  │   │ provider selection per stage           │
             └─────────────────┬──────────┘   └────────┬──────────────────────────────┘
                               │                       │
             ┌─────────────────▼───────────────────────▼──────────────────────────────┐
             │ core/providers  adapters · contracts · selector   core/routing.py     │
             │ core/scoring.py  core/selectors.py  core/budget/                       │
             └─────────────────┬──────────────────────────────────────────────────────┘
                               ▼
              ┌──────────────────────────────────────────────────────────────────────┐
              │ VICP_DATA_DIR (default ~/.vicp)                                      │
              │ vicp.sqlite3 · blobs/ · uploads/ (+voices/) · work/ · models/ · fonts/ │
              └──────────────────────────────────────────────────────────────────────┘
```

## 2. Repository layout

The `vicp/` package is split into a framework-free core and a framework-bound server.

```
vicp/
├── core/                  pure logic: no FastAPI/MCP/uvicorn/jinja imports
│   ├── config.py          Settings (VICP_* env) + RuntimeConfig (SQLite)
│   ├── db.py              SQLite store (sessions, actions, blobs, assets, ...)
│   ├── assets.py          content-addressed blob store (SHA-256)
│   ├── uploads.py         large plain-file uploads, confined resolution, GC
│   ├── cache.py           two-tier function-result cache (memory LRU + SQLite)
│   ├── jobs.py            async job pools, live concurrency, model reuse
│   ├── schemas.py         pydantic timeline / layer / effect / source models
│   ├── catalog.py         effects, sounds, transitions, motions, style guide
│   ├── service.py         the single implementation of every operation
│   ├── media/             compositor, ffmpeg, render, qc, captions, audio, fx
│   ├── engines/           speech (STT/TTS), blender, pyo worker, model manager
│   ├── pipelines/         manifest loader, runner, checkpoint store, handlers
│   ├── providers/         ProviderSpec adapters + 7-dimension selector
│   ├── budget/            Budget (reserve/reconcile, observe/warn/cap)
│   ├── routing.py         per-capability provider chains
│   ├── scoring.py         7-dimension provider scoring
│   ├── selectors.py       fallback-chain selection
│   ├── checkpoint.py      generic JSON checkpoint store
│   ├── decision_log.py    append-only decision audit trail
│   ├── audit/             decision records (kind, chosen, alternatives)
│   └── ...                134 top-level modules in total (film, qc, render, profiles,
│                          plugins, corpus, reference, enhance, rig, character, ...)
├── server/                framework-bound: FastAPI, MCP SDK, uvicorn
│   ├── __main__.py        `vicp serve` / `stdio` / `token` CLI
│   ├── mcp_server.py      MCP tool adapters over Service (`build_server`)
│   └── web/
│       ├── app.py         FastAPI app, Guard middleware, dashboard, MCP mount
│       ├── editors.py     JSON API for the editor surfaces
│       ├── screening_editor.py, edit_editor.py, canvas_editor.py,
│       │   color_editor.py, corpus_editor.py, finish_editor.py,
│       │   backlot.py, pipeline_editor.py
│       └── templates/     Jinja templates (dashboard + 4 editor pages)
├── media/ engines/ web/    backward-compat shims (remove in v0.5.0)
└── *.py                   backward-compat shims (remove in v0.5.0)
```

The root-level modules (`vicp/service.py`, `vicp/config.py`, `vicp/mcp_server.py`, ...)
are no-logic shims that alias the new packages via `sys.modules`, so old import paths keep
working for one release.

Other top-level directories:

| Path | Contents |
| --- | --- |
| `pipeline_defs/` | 17 YAML pipeline manifests |
| `tests/` | `unit/`, `integration/`, `e2e/`, `perf/` suites plus `conftest.py` |
| `docs/` | Feature matrices, audit, architecture notes, this reference |
| `.github/workflows/` | `ci.yml` (checks, tests, docker), `docker.yml` (GHCR on tags) |

## 3. Dependency direction and import contracts

The rule is **server -> core, never the reverse**. It is enforced twice: by
import-linter contracts in `pyproject.toml` (`[tool.importlinter]`) and by an AST check in
`tests/unit/test_import_direction.py`.

| Contract | Rule |
| --- | --- |
| `core must not import server` | Layers: `vicp.server` above `vicp.core` |
| `core must not import framework libs` | `vicp.core` may not import fastapi, starlette, uvicorn, jinja2, mcp |
| `media must not import engines` | `vicp.core.media` may not import `vicp.core.engines` |
| `engines must not import service` | `vicp.core.engines` may not import `vicp.core.service` |
| `media must not import service` | `vicp.core.media` may not import `vicp.core.service` |

Additional conventions from `AGENTS.md`:

- `core/service.py` is the only orchestrator allowed to import across core subpackages.
- Optional heavy engines (`bpy`, `TTS`, `faster_whisper`) are probed with
  `importlib.util.find_spec`, never imported at module top.
- `core/config.py` is the single owner of settings.

Run the contracts with `lint-imports` (import-linter) or the AST tests
(`pytest tests/unit/test_import_direction.py`).

## 4. Service layer

`vicp/core/service.py` is the one implementation of every operation: sessions and
assets, timelines, jobs, TTS/STT, SFX, audio effects, captions, Blender renders, custom
functions, models, health and settings. MCP tools (`vicp/server/mcp_server.py`) and the
dashboard (`vicp/server/web/app.py`) only adapt inputs and call it.

Key mechanics:

- `Service(settings)` owns the `Store`, `AssetStore`, `UploadStore`, `JobManager` and
  `ModelCache`, and refreshes `RuntimeConfig` from SQLite at most once a second
  (`_RUNTIME_REFRESH_S`).
- Heavy operations submit a job to a pool (`render`, `tts`, `stt`, `audio`, `blender`,
  `eval`, `install`) and return a `Job`. Fast lookups return directly.
- Renders are written to `VICP_DATA_DIR/work/<job_id>/`, encoded, saved back as a session
  asset, and the work directory is removed (`Service.render`).
- Custom functions are validated and run in a separate `python -I` process with
  restricted builtins, guarded imports, rlimits, a timeout and an empty working
  directory (`core/sandbox.py`, `core/sandbox_worker.py`).

## 5. MCP server

`vicp/server/mcp_server.py` builds an `MCPServer("vicp", ...)` and declares **103
tools** plus **one prompt** (`explainer_video`). Every tool is wrapped by one adapter that:

1. refreshes the runtime config and refuses to run when the dashboard switch
   (`mcp_enabled`) is off,
2. logs the call (tool, params, status, result summary, error, duration) to the session's
   action history in SQLite,
3. maps any exception to a clean `ToolError`.

Heavy tools submit a job and wait up to `wait_s` seconds while streaming progress
notifications; a longer job returns its id for `job_status`.

Tool areas (see `docs/AGENT_GUIDE.md` for the full list):

| Area | Tools |
| --- | --- |
| Sessions and assets | `session_create`, `session_info`, `session_list`, `asset_import`, `asset_list` |
| Discovery | `catalog_get` |
| Timeline | `timeline_save`, `timeline_get`, `preview_frame`, `still_save`, `timeline_summary`, `timeline_trim` |
| Render and jobs | `render`, `job_status`, `job_cancel` |
| Audio and voice | `tts`, `voice_enroll`, `voice_list`, `voice_delete`, `stt`, `sfx`, `audio_effects`, `captions_export` |
| 3D | `blender_render` |
| Checking | `inspect_frame`, `contact_sheet`, `quality_check` |
| Custom code | `function_create`, `function_list`, `function_get`, `function_delete`, `function_run` |
| Analysis, enhance, finish, color | `film_parse`, `reference_analyze`, `analysis_*`, `enhance_*`, `finish_*`, `color_*`, ... |
| Stock | `stock_search_plan`, `stock_search_live`, `stock_download` |
| Libraries | `library_*` |
| Publish and packaging | `publish_*`, `bundle_build`, `thumbnails_plan`, `watermark_args`, ... |
| Providers, scoring, budget | `provider_contracts`, `score_provider`, `select_provider`, `budget_mode_decide`, `cost_log_entry` |
| Server | `server_status` |

Transports: `vicp serve` serves MCP over streamable HTTP at `/mcp` (bearer token),
`vicp stdio` runs it over stdio for clients that launch the process themselves.

## 6. FastAPI app and editor surfaces

`create_app(svc)` (`vicp/server/web/app.py`) builds the dashboard and mounts the MCP app:

- `FastAPI(title="vicp")` with a lifespan that starts/stops the `Service` and runs the
  MCP session manager.
- `mcp.streamable_http_app(...)` is mounted at `/` **last**, so `/mcp` is served but the
  dashboard routes win first.
- `Guard` is a pure ASGI middleware: token check (bearer for `/mcp` and `/api`, HttpOnly
  cookie for the dashboard), CSRF check (dashboard POSTs must carry htmx's `HX-Request`
  header), and the MCP on/off switch.
- `TrustedHostMiddleware` enforces the Host allowlist (DNS-rebinding guard).
- Jinja2 templates render the dashboard (`index.html`) and the editor pages.

Editor surfaces - `vicp/core/editor_state.py` names five editors (Screening, Edit,
Canvas, Color, Backlot):

| Editor | HTML page | JSON API router |
| --- | --- | --- |
| Screening | `/ui/screening` (`screening.html`) | `/api/screening` |
| Edit | `/ui/edit` (`edit.html`) | `/api/edit` |
| Canvas | `/ui/canvas` (`canvas.html`) | `/api/canvas` |
| Color | `/ui/color` (`color.html`) | `/api/color` |
| Backlot (living storyboard) | - (dashboard surface) | `/api/backlot` |

Four editor pages are served as HTML; Backlot is the fifth editor surface and is
API-only. Further JSON routers back editor features without a dedicated page:
`/api/editors` (film parse, profiles, QC, stock, libraries, providers, bundles,
publish), `/api/corpus`, `/api/finish` and `/api/pipeline`.

Dashboard routes cover overview, MCP toggle, sessions (create/delete/upload), jobs
(cancel), models (install/remove/unload), functions (delete), config (read/update), GC,
and the asset download endpoint `/api/sessions/{id}/assets/{name}`.

## 7. Pipeline system

A pipeline is a YAML manifest plus a table of stage handlers.

### Manifests (`pipeline_defs/`)

17 manifests: `analysis`, `animated_explainer`, `animation`, `avatar`,
`avatar_spokesperson`, `character`, `character_animation`, `cinematic`, `clip_factory`,
`documentary_montage`, `hybrid`, `localization`, `music`, `podcast`, `polish`,
`screen_demo`, `talking_head`.

`vicp/core/pipelines/manifest.py` loads them into a `PipelineManifest`:

```yaml
name: animated_explainer
description: research -> proposal -> script -> scene_plan -> assets -> edit -> compose
render_runtime: remotion        # remotion | hyperframes | ffmpeg
platform_profiles: [youtube_1080p, youtube_shorts]
stages:
  - name: research
    director_skill: pipelines/animated_explainer/research
    tools: [web_search, topic_radar]
    human_gate: false
  - name: proposal
    director_skill: pipelines/animated_explainer/proposal
    tools: [concept_generate]
    human_gate: true
```

Each `Stage` has `name`, `director_skill`, `tools`, `review_criteria`, `human_gate` and
`success_gate`.

### Runner (`vicp/core/pipelines/runner.py`)

`PipelineRunner(manifest, store, budget=..., providers=...)` executes stages in order:

1. Load (or create) the stage `Checkpoint`; carry data from the previous stage forward.
2. If provider candidates are registered for the stage, run `select_provider` and
   `budget.reserve(cost)`. No eligible provider or an exhausted budget stops the run.
3. Mark the checkpoint `running`, call the handler, and save the result (or `failed` on
   an exception, reconciling the budget to zero).
4. On success, reconcile the budget and carry `cp.data` forward.
5. If the stage has a `human_gate` and `stop_on_gate` is set and the checkpoint is not
   approved, mark it `awaiting_approval` and stop.
6. Any failed stage stops the run.

`StageResult(stage, ok, message, data, provider)` is returned per stage.

### Checkpoint store (`vicp/core/pipelines/checkpoint.py`)

`CheckpointStore(project_dir)` keeps one JSON file per stage:

```
<project_dir>/<stage>.json          current checkpoint
<project_dir>/archive/<stage>.<epoch-ms>.json   superseded versions
```

A `Checkpoint` records `stage`, `status` (`pending`, `running`, `awaiting_approval`,
`completed`, `failed`), `approved`, `approved_by`, `approved_at`, `data`,
`decision_log`, `cost_usd` and `timestamp`. `save` archives the previous file before
writing, and `approve(stage)` marks it approved and completed.

### Handlers (`vicp/core/pipelines/handlers.py`)

Handler tables per pipeline (`HANDLERS`, `ANALYSIS_HANDLERS`, `ANIMATION_HANDLERS`,
`AVATAR_HANDLERS`, `AVATAR_ARTIFACT_HANDLERS`, `CHARACTER_HANDLERS`,
`CHARACTER_ANIMATION_HANDLERS`, `CINEMATIC_HANDLERS`, `CLIP_FACTORY_HANDLERS`,
`DOCUMENTARY_MONTAGE_HANDLERS`, `HYBRID_HANDLERS`, `LOCALIZATION_HANDLERS`,
`MUSIC_HANDLERS`, `PODCAST_HANDLERS`, `POLISH_HANDLERS`, `SCREEN_DEMO_HANDLERS`,
`TALKING_HEAD_HANDLERS`). Handlers are pure functions over a checkpoint; heavy asset
generation is stubbed with deterministic scaffolds so a pipeline runs end to end without
API keys.

### Running a pipeline

Through the server (`vicp/server/web/pipeline_editor.py`):

```
GET  /api/pipeline/list
POST /api/pipeline/run   {manifest_path, project_dir, topic, approve_gates, pipeline}
```

The run endpoint loads the manifest, picks the handler table (by `pipeline` or the
manifest name), roots a `CheckpointStore` at `project_dir`, uses a 10 USD `CAP` budget,
registers one synthetic provider per stage, seeds the first checkpoint with the topic,
runs with `stop_on_gate=not approve_gates`, and (when `approve_gates` is set) approves
every successful stage afterwards.

Or directly in Python:

```python
from pathlib import Path
from vicp.core.pipelines import HANDLERS, CheckpointStore, PipelineRunner, load_manifest

manifest = load_manifest("pipeline_defs/animated_explainer.yaml")
runner = PipelineRunner(manifest, CheckpointStore(Path("runs/demo")))
results = runner.run(HANDLERS, stop_on_gate=True)
```

## 8. Provider routing, scoring and budget

Four cooperating pieces (all pure data/arithmetic):

1. **Adapters** (`core/providers/adapters.py`) - 40 `ProviderSpec`s in 5 families
   (video, image, TTS, music, stock).
2. **Routing** (`core/routing.py`) - best-first fallback chains per capability, with
   `require_key` and `budget_per_unit`. `next_available` and `chain_for` resolve a chain
   given the providers currently unavailable (missing key, open circuit, exhausted
   quota).
3. **Scoring** (`core/providers/selector.py`, `core/scoring.py`, `core/selectors.py`) -
   the seven weighted dimensions (task fit 0.30, quality 0.20, control 0.15, reliability
   0.15, cost 0.10, latency 0.05, continuity 0.05); see `docs/PROVIDERS.md`.
4. **Budget** (`core/budget/`) - `Budget(cap_usd, mode)` in `observe`, `warn` or `cap`
   mode with `reserve`, `reconcile`, `estimate` and `over_cap`. The runner reserves a
   provider's cost before a stage and reconciles the actual cost after it, so a capped
   run cannot overspend.

## 9. SQLite store and data directory

`vicp/core/db.py` holds one SQLite database in WAL mode, one shared connection guarded by
an `RLock`, `busy_timeout=5000`, and `PRAGMA foreign_keys=ON` so deleting a session
cascades to its actions, assets, timelines and jobs.

Schema (`SCHEMA_VERSION = 2`, 10 tables):

| Table | Rows |
| --- | --- |
| `sessions` | id, title, created_at, updated_at |
| `actions` | Tool-call audit log: tool, params, status, result, error, duration_ms |
| `blobs` | Content-addressed files: sha256, size, ext, kind |
| `session_assets` | Session asset name -> blob sha256 + metadata |
| `timelines` | Validated timeline JSON per session and name |
| `jobs` | Queued/running/finished jobs with pool, kind, progress, params, result |
| `functions` | Registered custom functions (source, kind, sha256) |
| `voices` | Enrolled cloning voices (consent flag, sample path) |
| `settings` | Live `RuntimeConfig` and other key/value settings |
| `cache_entries` | Function-result cache (value + expiry) |

Data directory (`VICP_DATA_DIR`, default `~/.vicp`, created by `Settings.ensure_dirs`):

```
~/.vicp/
├── vicp.sqlite3     database
├── blobs/           content-addressed assets (SHA-256)
├── uploads/         large session uploads (+ voices/ for enrolled voices)
├── work/            transient render/job work files (removed after the job)
├── models/          whisper/ and coqui/ model weights
└── fonts/           operator fonts
```

## 10. Checkpoints and decision log

Two checkpoint stores exist for different jobs:

| Module | Shape | Used by |
| --- | --- | --- |
| `vicp/core/checkpoint.py` | One JSON file (`checkpoints.json`), `CheckpointStatus` (`pending`, `in_progress`, `awaiting_human`, `completed`, `failed`), `can_complete(cp, human_gate=...)` | Generic resumable stages |
| `vicp/core/pipelines/checkpoint.py` | One file per stage plus an archive, approval metadata, `decision_log` and cost | `PipelineRunner` |

Two decision-log shapes exist as well:

| Module | Record |
| --- | --- |
| `vicp/core/decision_log.py` | `Decision(stage, choice, alternatives, confidence, reasoning, timestamp)` appended to a JSON list; `for_stage` filters it |
| `vicp/core/audit/__init__.py` | `Decision(kind, chosen, alternatives, confidence, reasoning, timestamp)` for provider selection, style, music, voice, renderer or fallback records |

Both are append-only JSON files written by the caller's path, so a run's creative and
technical choices survive across stages and can be replayed or reviewed (the Backlot
surface reads this trail for its Decisions rail).

The canonical artifact types are listed in `vicp/core/artifacts.py` (20 JSON schemas
including `research_brief`, `script`, `scene_plan`, `asset_manifest`, `edit_decisions`,
`render_report`, `publish_log`, `cost_log`, `decision_log` and `final_review`), each
validated for its required keys.

## 11. Testing topology

| Suite | Location | Notes |
| --- | --- | --- |
| Unit | `tests/unit/` | Modules, media units, MCP server, web, DB, sandbox, voices, pipelines, providers, import direction |
| Integration | `tests/integration/` | Cross-module flows |
| End to end | `tests/e2e/` | Real HTTP server, editors/backlot, core modules |
| Performance | `tests/perf/` | Assumes an idle machine |
| Memory | `tests/unit/test_memory_*.py` | `tracemalloc` budgets |

Markers: `perf`, `memory`, `models` (needs ~215 MB of weights and network). The default
run is `pytest -q --no-cov -m "not models" -p no:cacheprovider`; `pytest --cov` enforces
100% line and branch coverage including child processes.
