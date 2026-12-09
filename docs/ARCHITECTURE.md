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
                       │ 168 MCP tools + 1 prompt      │ │
                       └───────────────────────────────┘ │
                                                         │
                       ┌───────────────────────────────┐ │
 operator ──HTTP─────▶│ vicp/server/web/app.py        │─┤
                       │ FastAPI + htmx dashboard      │ │
                       │ 6 editor pages + JSON routers │ │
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
│   ├── config.py          Settings (VICP_* env + config.yaml) + RuntimeConfig (SQLite)
│   ├── db.py              SQLite store (sessions, actions, blobs, assets, ...)
│   ├── assets.py          content-addressed blob store (SHA-256)
│   ├── uploads.py         large plain-file uploads, confined resolution, GC
│   ├── cache.py           two-tier function-result cache (memory LRU + SQLite)
│   ├── jobs.py            async job pools, live concurrency, model reuse
│   ├── schemas.py         pydantic timeline / layer / effect / source models
│   ├── artifact_schema.py named schemas for pipeline stage artifacts
│   ├── catalog.py         effects, sounds, transitions, motions, style guide
│   ├── service.py         the single implementation of every operation
│   ├── media/             compositor, ffmpeg, render, qc, captions, audio, fx, blend,
│   │                      finish, lut, transitions, text, colors, easing, registry,
│   │                      skia_canvas, svg_raster
│   ├── engines/           speech (STT/TTS), blender, pyo worker, model manager
│   ├── pipelines/         manifest loader, runner, checkpoint store, handlers
│   ├── providers/         ProviderSpec adapters + 7-dimension selector
│   ├── budget/            Budget (reserve/reconcile, observe/warn/cap)
│   ├── routing.py         per-capability provider chains
│   ├── scoring.py         7-dimension provider scoring
│   ├── selectors.py       fallback-chain selection
│   ├── provider_engine.py generation path: route, dispatch, normalise into a GenerationResult
│   ├── provider_client.py typed HTTP transport behind the provider adapters (offline-testable)
│   ├── checkpoint.py      generic JSON checkpoint store
│   ├── decision_log.py    append-only decision audit trail
│   ├── audit/             decision records (kind, chosen, alternatives)
│   ├── video_spec.py      fframes Video contract: VideoSpec + per-frame context
│   ├── duration.py        duration kinds for timeline values (fframes parity)
│   ├── scene_graph.py     scene spans on a seconds timeline (fframes Scene parity)
│   ├── media_dir.py       media folder scan and classification (fframes parity)
│   ├── text_layout.py     deterministic text measurement, fitting, line breaking
│   ├── frame_inspect.py   fframes-style frame probe/strip/onion/audio analysis
│   ├── scene_components.py
│   │                      Remotion-style scene components as SVG builders
│   ├── interchange.py     timeline export: CMX3600 EDL and FCPXML 1.10
│   ├── waveform.py        audio waveform peaks for the editor timeline
│   ├── timeline_waveform.py waveform overlays per audio track on the editor timeline
│   ├── timeline_edit.py   trim, split, reorder, disable, gain, speed, fades (pure Timeline -> Timeline)
│   ├── spectrum.py        audio spectrum bars for visualisers (FFT bands to SVG frames)
│   ├── audio_dsp.py       shelving EQ, LUFS normalisation, stereo width, tape rate, limiter
│   ├── keyframes.py       keyframed property overrides for page-clip elements
│   ├── transform_anim.py  keyframed Transform properties over time (sample, merge, serialise)
│   ├── color.py           sRGB colour value, linear-light conversion, keyframed palette
│   ├── lottie.py          minimal pure-Python Lottie evaluator to SVG frames
│   ├── previewer.py       compositor preview: frame range, LRU frame cache, cursor
│   ├── autosave.py        timestamped JSON autosave snapshots with rotation
│   ├── transcript_edit.py Descript-style text-based editing from word timings
│   ├── multicam.py        multicam angle sync and switch planning
│   ├── chroma_key.py      chroma key / despill matting plan for ffmpeg
│   ├── beauty.py          beauty / skin-smoothing filter planning
│   ├── proxy_media.py     proxy media plan: resolution, ffmpeg command, validation
│   ├── face_tracking.py   face box tracking across frames
│   ├── reframe.py         face-following reframe to any aspect (crop path to ffmpeg)
│   ├── compound.py        compound clips / nested films
│   ├── css_transform.py   CSS-driven placement for film.html clips
│   ├── frame_protocol.py  deterministic frame(t) page protocol (host side)
│   ├── page_render.py     deterministic film.html page renderer at frame t (no browser)
│   ├── editor_commands.py command palette registry for the editor panels
│   ├── plugin_manifest.py plugin.json manifest parsing, validation and discovery
│   ├── plugin_runtime.py  plugin runtime registry: workbenches, services, connectors
│   ├── library_view.py    library view: every production on disk, live-first
│   ├── stock_fetch.py     keyless stock clients (NASA, Wikimedia, Openverse, LOC, Met, ...)
│   ├── local_video_gen.py local text-to-video planning, availability probe, frame encoding
│   ├── lipsync_render.py  deterministic mouth animation over a still portrait + ffmpeg mux args
│   ├── rig_player.py      SVG rig player: action timeline over a rig plan per frame -> SVG scene
│   ├── screen_capture.py  screen capture backend selection by platform and availability
│   ├── screen_recorder.py screen capture plan (backend, region, fps) and bounded recording
│   ├── atlas_gateway.py   Atlas Cloud gateway: route catalog and model-family selection
│   ├── agent_skills.py    provider-scoped agent skill registry (Layer 3 knowledge)
│   ├── stage_skills.py    per-stage director instructions as Markdown documents
│   ├── backlot_board.py   backlot living-storyboard state derivation and (de)serialisation
│   ├── job_events.py      JSON-lines job progress events (started/progress/log/completed/...) for the
│   │                      dashboard to tail live and Backlot to replay
│   ├── creative_gates.py  creative hold states waiting for a chat reply
│   ├── replay_run.py      scrubbable replay timeline built from production events
│   ├── per_action_approval.py per-action cost threshold -> approval decision
│   ├── actions.py         declarative action descriptors: schema validation, effect gating
│   ├── keeps_changes_cost.py keeps / changes / cost artifact for a remake
│   ├── storyboard_diff.py semantic storyboard diff for version history
│   ├── determinism.py     frame-level render determinism check
│   ├── project_scaffold.py create and list ready-to-run video projects
│   └── ...                178 top-level modules in total (film, qc, render, profiles,
│                          plugins, corpus, reference, enhance, rig, character, ...)
├── server/                framework-bound: FastAPI, MCP SDK, uvicorn
│   ├── __main__.py        `vicp serve` / `stdio` / `token` CLI
│   ├── mcp_server.py      MCP tool adapters over Service (`build_server`)
│   ├── mcp_client.py      MCP client for plugin connectors (stdio and streamable HTTP)
│   └── web/
│       ├── app.py         FastAPI app, Guard middleware, dashboard, MCP mount
│       ├── editors.py     JSON API for the editor surfaces
│       ├── screening_editor.py, edit_editor.py, canvas_editor.py,
│       │   color_editor.py, corpus_editor.py, finish_editor.py,
│       │   backlot.py, pipeline_editor.py
│       └── templates/     Jinja templates (11: base, dashboard, login, 6 editor pages, plugins, jobs)
├── media/ engines/ web/    backward-compat shims (remove in v0.5.0)
└── *.py                   backward-compat shims (remove in v0.5.0)
```

The root-level modules (`vicp/service.py`, `vicp/config.py`, `vicp/mcp_server.py`, ...)
are no-logic shims that alias the new packages via `sys.modules`, so old import paths keep
working for one release.

Other top-level directories:

| Path | Contents |
| --- | --- |
| `pipeline_defs/` | 19 YAML pipeline manifests |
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

`vicp/server/mcp_server.py` builds an `MCPServer("vicp", ...)` and declares **168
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
| Timeline | `timeline_save`, `timeline_get`, `preview_frame`, `preview_stats`, `still_save`, `timeline_summary`, `timeline_trim` |
| Render and jobs | `render`, `job_status`, `job_cancel` |
| Audio and voice | `tts`, `voice_enroll`, `voice_list`, `voice_delete`, `stt`, `sfx`, `audio_effects`, `captions_export` |
| 3D | `blender_render` |
| Checking | `inspect_frame`, `contact_sheet`, `quality_check` |
| Custom code | `function_create`, `function_list`, `function_get`, `function_delete`, `function_run` |
| Analysis, enhance, finish, color | `film_parse`, `reference_analyze`, `analysis_*`, `enhance_*`, `finish_*`, `color_*`, ... |
| Editor | `editor_state`, `editor_commands`, `interchange_*`, `waveform_peaks`, `keyframes_evaluate`, `autosave_snapshot`, `chroma_key_filter`, `beauty_filter`, `proxy_plan`, `multicam_plan`, `face_tracks`, `duration_resolve`, `frame_protocol_parse`, `parity_*` |
| Stock | `stock_search_plan`, `stock_search_live`, `stock_download` |
| Libraries | `library_*` |
| Plugins | `plugin_discover`, `plugin_runtime_*`, `plugin_services`, `plugin_connectors`, `plugin_service_find`, `plugin_tools`, `plugin_skills`, `plugin_tool_call`, `connector_call` |
| Actions | `actions_list`, `actions_invoke` |
| Publish and packaging | `publish_*`, `bundle_build`, `thumbnails_plan`, `watermark_args`, ... |
| Providers, scoring, budget | `provider_contracts`, `provider_engine_status`, `score_provider`, `select_provider`, `budget_mode_decide`, `cost_log_entry` |
| Generation | `image_generate`, `video_generate`, `music_generate` |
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
Canvas, Color, Backlot); the web app also serves a Library page:

| Editor | HTML page | JSON API router |
| --- | --- | --- |
| Screening | `/ui/screening` (`screening.html`) | `/api/screening` |
| Edit | `/ui/edit` (`edit.html`) | `/api/edit` |
| Canvas | `/ui/canvas` (`canvas.html`) | `/api/canvas` |
| Color | `/ui/color` (`color.html`) | `/api/color` |
| Backlot (living storyboard) | `/ui/backlot` (`backlot.html`) | `/api/backlot` |
| Library | `/ui/library` (`library.html`) | `/api/editors/library/productions` |

Six editor pages are served as HTML. What each page does, the JS that drives it
and the API routes it calls (grepped from the inline scripts and the files in
`static/`):

| Page | What it does | JS | API routes it calls |
| --- | --- | --- | --- |
| `/ui/screening` | Inspect a pasted `film.html`: per-track timeline strip, clickable stage canvas, scene list and clip inspector. | inline script in `screening.html`; `static/screening.js`; `static/editor_transport.js` (through `partials/_transport.html`) | `/api/screening/film/inspect`, `/api/screening/film/timeline`, `/api/screening/point`; `/api/editors/state/scenes` (GET and POST), `/api/editors/state/select`; `/api/editors/state/transport`, `/api/editors/commands/search` |
| `/ui/edit` | Timeline strip with clip selection, trim / split / reorder, plus grade validation, VTT caption parsing and hex-to-RGBA. | inline script in `edit.html`; `static/edit_timeline.js`; `static/editor_transport.js` | `/api/edit/grade/validate`, `/api/edit/captions/parse`, `/api/edit/color/rgba`; `/api/edit/timeline/summary`, `/api/edit/timeline/trim`, `/api/edit/timeline/split`, `/api/edit/timeline/reorder`; the transport routes above |
| `/ui/canvas` | Planning board of note / image / clip / voice nodes: drag to place, connect output to input ports, click a wire to delete it, validate and read issues inline; the board also persists to `localStorage`. | `static/canvas_board.js` | `/api/editors/canvas/validate`, `/api/editors/autosave/save`, `/api/editors/autosave/restore` |
| `/ui/color` | Scope and LUT panel: histogram, waveform and vectorscope over an image, LUT load, curve application. The template puts its markup in a `content` block while `base.html` renders `body`. | inline script in `color.html` (no separate JS file) | `/api/editors/color/histogram`, `/api/editors/color/waveform`, `/api/editors/color/vectorscope`, `/api/editors/lut/load`, `/api/editors/color/curve` |
| `/ui/backlot` | Living storyboard of one production: stage cards (status, cost, duration, updated), board totals, a project selector with recent roots kept in `localStorage`, refresh every 2 s with pause, and a replay scrubber (play/pause over the event log, current frame, recent frames). | `static/backlot.js` | `/api/backlot/state` (GET, `?root=`), `/api/backlot/replay` (GET, `?root=&at=`) |
| `/ui/library` | Every production on disk under one folder, most recently updated first; the status filter and recency sort run in the page. | `static/library.js` | `/api/editors/library/productions` (GET, `?root=`) |

The dashboard (`index.html`) is htmx: the sidebar loads `/ui/*` fragments into
`#main`, and each fragment posts back to its own route family:

| Fragment | Renders | Posts |
| --- | --- | --- |
| `GET /ui/overview` | `partials/overview.html` - health, MCP endpoint, MCP switch (polls every 4 s) | `/ui/mcp/toggle` |
| `GET /ui/sessions` | `partials/sessions.html` - session list | `POST /ui/sessions` |
| `GET /ui/sessions/{id}` | `partials/session.html` - assets, timelines, jobs | `/ui/sessions/{id}/upload`, `/ui/sessions/{id}/delete` |
| `GET /ui/jobs` | `partials/jobs.html` - job table (polls every 2 s) | `/ui/jobs/{id}/cancel` |
| `GET /ui/models` | `partials/models.html` - model catalog and loaded models | `/ui/models/install`, `/ui/models/remove`, `/ui/models/unload` |
| `GET /ui/functions` | `partials/functions.html` - registered functions | `/ui/functions/{name}/delete` |
| `GET /ui/config` | `partials/config.html` - runtime settings | `POST /ui/config`, `POST /ui/gc` |

Further JSON routers back editor features without a dedicated page:
`/api/editors` (film parse, profiles, QC, stock, libraries, providers, bundles,
publish), `/api/corpus`, `/api/finish` and `/api/pipeline`.

The asset API is separate from the fragments: `PUT
/api/sessions/{id}/assets/{name}` streams an upload and `GET
/api/sessions/{id}/assets/{name}` downloads it with `FileResponse`; both sit behind
the Guard token check.

## 7. Pipeline system

A pipeline is a YAML manifest plus a table of stage handlers.

### Manifests (`pipeline_defs/`)

19 manifests: `analysis`, `animated_explainer`, `animation`, `avatar`,
`avatar_spokesperson`, `character`, `character_animation`, `cinematic`, `clip_factory`,
`documentary_montage`, `framework_smoke`, `hybrid`, `localization`, `music`, `podcast`,
`polish`, `screen_demo`, `talking_head`, `vlog`.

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
`SMOKE_HANDLERS`, `TALKING_HEAD_HANDLERS`, `VLOG_HANDLERS`). Handlers are pure functions over a checkpoint; heavy asset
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

1. **Adapters** (`core/providers/adapters.py`) - 63 `ProviderSpec`s in 5 families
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
