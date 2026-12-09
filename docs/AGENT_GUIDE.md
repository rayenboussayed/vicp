# Agent guide

The operating contract for an AI agent working with vicp: how to connect, which MCP
tools exist, how to run a pipeline, where artifacts and checkpoints land, which gates
must pass, and the conventions this repository enforces.

Read this before driving the server, and `docs/ARCHITECTURE.md` / `docs/PROVIDERS.md` for
the internals.

## 1. Operating contract

1. **Start with a session.** Call `session_create` once per task and pass the returned
   `session_id` to every other tool. Assets, timelines, jobs and every tool call (inputs,
   result, error, duration) are stored per session in SQLite.
2. **Read the catalog once.** `catalog_get` returns the available effects, audio effects,
   SFX, transitions, enter/exit motions, idle motions, eases, sources, function kinds and
   the style guide. Use real names from it; do not invent effects.
3. **Bring assets in properly.** `asset_import` accepts base64 up to 3 MiB
   (`VICP_INLINE_UPLOAD_MB`) or a server path under `VICP_IMPORT_ROOTS`. Larger files go
   through the streamed `PUT /api/sessions/{id}/assets/{name}` endpoint. Never assume an
   arbitrary path is readable.
4. **Compose on a timeline.** A timeline is integer frames at a fixed fps; positions and
   sizes are fractions of the frame, so one layout serves 16:9 and 9:16. `timeline_save`
   validates it and returns style warnings - fix them before rendering.
5. **Look before you render.** `preview_frame` draws one frame without encoding;
   `still_save` keeps a full-resolution frame. Iterate cheaply, then `render`.
6. **Heavy work is a job.** `render`, `tts`, `stt`, `sfx`, `audio_effects`,
   `blender_render` and `function_run` submit a job and wait up to `wait_s` seconds with
   progress notifications. If the job is still running you get its id: poll
   `job_status` (optionally with `wait_s`) or stop it with `job_cancel`.
7. **Prove the result.** Before calling anything done, run `quality_check` (spec,
   length, A/V sync, loudness, true peak, black/freeze frames, flashes, pacing) and look
   at a `contact_sheet`. Fix and repeat until the gates pass.
8. **Respect consent and sandboxing.** Clone a voice only with consent
   (`voice_enroll` requires `consent=true`; 3-120 s of clean audio). Custom functions run
   in a sandbox; do not rely on it for hostile code, and leave `eval_enabled` off on a
   shared host.
9. **Do not bypass the switches.** If `server_status` says the MCP server is disabled in
   the dashboard, stop and say so instead of retrying.

## 2. Connect

| Transport | Command | Endpoint |
| --- | --- | --- |
| Streamable HTTP | `vicp serve` | `http://127.0.0.1:8765/mcp`, header `Authorization: Bearer $VICP_TOKEN` |
| stdio | `vicp stdio` | Client launches the process (Claude Desktop, etc.) |

The dashboard is at `http://127.0.0.1:8765` (token as an HttpOnly cookie after login).
Both transports share the same data directory, so stdio sessions show up in the
dashboard too.

### Editor pages and JSON APIs

The dashboard is htmx: its sidebar loads `/ui/*` fragments (`/ui/overview`,
`/ui/sessions`, `/ui/jobs`, `/ui/models`, `/ui/functions`, `/ui/config`) and each
fragment posts back to its own route family (`/ui/mcp/toggle`, `/ui/sessions`,
`/ui/sessions/{id}/upload`, `/ui/sessions/{id}/delete`, `/ui/jobs/{id}/cancel`,
`/ui/models/install`, `/ui/models/remove`, `/ui/models/unload`,
`/ui/functions/{name}/delete`, `/ui/config`, `/ui/gc`). Six full editor pages are served
alongside them, all behind the same token cookie:

| Page | What it does | JS | API routes it calls |
| --- | --- | --- | --- |
| `/ui/screening` | Inspect a pasted `film.html`: timeline strip, stage canvas, scene list, clip inspector. | `screening.html` inline script; `static/screening.js`; `static/editor_transport.js` | `/api/screening/film/inspect`, `/api/screening/film/timeline`, `/api/screening/point`; `/api/editors/state/scenes`, `/api/editors/state/select`; `/api/editors/state/transport`, `/api/editors/commands/search` |
| `/ui/edit` | Timeline strip with trim / split / reorder, grade validation, VTT parsing, hex-to-RGBA. | `edit.html` inline script; `static/edit_timeline.js`; `static/editor_transport.js` | `/api/edit/grade/validate`, `/api/edit/captions/parse`, `/api/edit/color/rgba`; `/api/edit/timeline/summary|trim|split|reorder`; the transport routes |
| `/ui/canvas` | Node planning board (note / image / clip / voice) with wires, validation issues and autosave snapshots. | `static/canvas_board.js` | `/api/editors/canvas/validate`, `/api/editors/autosave/save`, `/api/editors/autosave/restore` |
| `/ui/color` | Scopes (histogram, waveform, vectorscope), LUT load and curve application. | `color.html` inline script | `/api/editors/color/histogram`, `/api/editors/color/waveform`, `/api/editors/color/vectorscope`, `/api/editors/lut/load`, `/api/editors/color/curve` |
| `/ui/backlot` | Living storyboard of one production: stage cards, totals, project selector, 2 s refresh with pause, replay scrubber with play/pause. | `static/backlot.js` | `/api/backlot/state` (GET, `?root=`), `/api/backlot/replay` (GET, `?root=&at=`) |
| `/ui/library` | Every production on disk under one folder, filtered and sorted in the page. | `static/library.js` | `/api/editors/library/productions` (GET, `?root=`) |

Every editor action needs the bearer token on `/api` (or the dashboard cookie) and
dashboard POSTs need htmx's `HX-Request` header. Backlot also exposes
`POST /api/backlot/board`, and the Library page reads the editors router.

## 3. MCP tools by area

168 tools plus the `explainer_video` prompt exist in `vicp/server/mcp_server.py`.

### Sessions and assets
`session_create`, `session_info`, `session_list`, `asset_import`, `asset_list`

### Discovery
`catalog_get`

### Timeline
`timeline_save`, `timeline_get`, `preview_frame`, `preview_stats`, `still_save`,
`timeline_summary`, `timeline_trim`, `timeline_overrides_apply`

### Render and jobs
`render`, `job_status`, `job_cancel`

### Audio and voice
`tts`, `voice_enroll`, `voice_list`, `voice_delete`, `stt`, `sfx`, `audio_effects`,
`captions_export`

### 3D
`blender_render`

### Checking
`inspect_frame`, `contact_sheet`, `quality_check`

### Custom functions
`function_create`, `function_list`, `function_get`, `function_delete`, `function_run`

### Project and media inspection
`film_parse`, `profile_list`, `qc_slideshow_risk`, `reference_analyze`, `corpus_search`,
`media_profile_list`, `media_profile_inspect`, `qc_precompose_gate`, `silence_detect`,
`reframe_plan`, `enhance_upscale`, `enhance_remove_bg`, `enhance_restore_face`,
`color_grade`, `silence_cut`, `reframe`, `audio_enhance`, `enhance_image`,
`color_histogram`, `color_apply_curve`, `finish_reframe`, `finish_silence_cut`,
`finish_audio_mix`, `analysis_scenes`, `analysis_audio`, `analysis_pacing`,
`analysis_image_metrics`, `analysis_beats`, `analysis_subtitle_sync`, `transcript_parse`

### Stock
`stock_search_plan`, `stock_search_live`, `stock_download`

### Character and avatar
`character_bundle`, `avatar_bundle`, `character_design`, `rig_plan`, `pose_library`,
`action_timeline`, `lipsync_render`

### Generation
`image_generate`, `video_generate`, `music_generate`, `local_video_generate`

### Capture
`screen_record`

### Provider and runtime information
`provider_contracts`, `provider_engine_status`, `gpu_info`

### Storyboard
`storyboard_generate`

### Libraries
`library_typography`, `library_transitions`, `library_templates`, `library_sound_packs`,
`library_logo_reveals`, `library_caption_styles`, `library_palettes`, `library_layouts`,
`library_routes`, `library_scan`

### Bundles, publish and packaging
`bundle_build`, `audio_ducking_plan`, `thumbnails_plan`, `publish_chapters`,
`publish_metadata`, `publish_loudness`, `watermark_args`, `publish_localize`,
`publish_render_report`, `publish_log_entry`, `version_diff`, `version_list`, `version_restore`,
`version_merge`, `storyboard_shot_list`, `film_html_parse`, `film_html_overrides`,
`film_html_export`, `film_overrides_apply`

### Scoring, budget and operations
`score_provider`, `select_provider`, `budget_mode_decide`, `slideshow_risk`,
`cost_log_entry`, `runtime_lock`

### Platform and environment
`platform_profile_list`, `profile_get`, `env_parse`, `plugin_discover`,
`plugin_runtime_load`, `plugin_runtime_list`, `plugin_runtime_unload`,
`plugin_services`, `plugin_connectors`, `plugin_service_find`, `plugin_tools`,
`plugin_skills`, `plugin_tool_call`

### Actions and connectors
`actions_list`, `actions_invoke`, `connector_call`

### Editor state, transport and commands
`editor_state`, `editor_state_transport`, `editor_commands`, `editor_command_search`,
`duration_resolve`, `frame_protocol_parse`

### Editor media, interchange and analysis
`chroma_key_filter`, `beauty_filter`, `proxy_plan`, `proxy_media_plan`, `multicam_plan`, `face_tracks`,
`interchange_edl`, `interchange_fcpxml`, `waveform_peaks`, `keyframes_evaluate`,
`autosave_snapshot`

### Parity checks
`parity_compound_flatten`, `parity_css_placement`, `parity_svg_render_cached`

### Production state and gates
`backlot_state`, `checkpoint_status`, `creative_gate_hold`, `replay_build`,
`stage_skill_parse`

### Core module adapters
`spectrum_svg`, `lottie_render`, `batch_render_execute`, `scene_render_info`, `audio_dsp_shelf`,
`provider_request`, `determinism_compare`, `film_import`

### Server
`server_status`

## 4. How to run a pipeline

Pipelines are YAML manifests in `pipeline_defs/` executed by
`vicp/core/pipelines/runner.py`. There is **no MCP tool for pipelines**; run them through
the HTTP API of a running server, or directly in Python.

### Over HTTP (`vicp serve`)

```bash
curl -s http://127.0.0.1:8765/api/pipeline/list \
  -H "Authorization: Bearer $VICP_TOKEN"

curl -s -X POST http://127.0.0.1:8765/api/pipeline/run \
  -H "Authorization: Bearer $VICP_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "manifest_path": "pipeline_defs/animated_explainer.yaml",
        "project_dir": "/tmp/vicp-runs/demo",
        "topic": "why the sky is blue",
        "approve_gates": true
      }'
```

`GET /api/pipeline/list` returns the manifests found on disk and the handler tables that
can run them. `POST /api/pipeline/run` accepts:

| Field | Default | Meaning |
| --- | --- | --- |
| `manifest_path` | required | Path to the YAML manifest |
| `project_dir` | required | Root of the checkpoint store for this run |
| `topic` | `topic` | Seeded into the first stage's checkpoint |
| `approve_gates` | `true` | Approve successful stages and do not stop at human gates |
| `pipeline` | manifest name | Handler table to use |

The endpoint runs with a 10 USD budget in `CAP` mode and one synthetic provider per
stage.

### In Python

```python
from pathlib import Path

from vicp.core.pipelines import HANDLERS, CheckpointStore, PipelineRunner, load_manifest

manifest = load_manifest("pipeline_defs/animated_explainer.yaml")
runner = PipelineRunner(manifest, CheckpointStore(Path("runs/demo")))
results = runner.run(HANDLERS, stop_on_gate=True)

for result in results:
    print(result.stage, result.ok, result.provider, result.message)
```

To run a different pipeline use its handler table (`ANALYSIS_HANDLERS`,
`ANIMATION_HANDLERS`, `AVATAR_HANDLERS`, `CHARACTER_HANDLERS`, `CINEMATIC_HANDLERS`,
`MUSIC_HANDLERS`, `PODCAST_HANDLERS`, `TALKING_HEAD_HANDLERS`, ... - all exported from
`vicp.core.pipelines`).

Notes:

- Stage handlers carry their data forward through checkpoint `data`; later stages read
  earlier outputs (for example `scene_plan` reads `script.lines`).
- Heavy asset generation inside handlers is stubbed with deterministic scaffolds, so a
  pipeline runs end to end without API keys. Treat it as structure, not finished media.
- A `human_gate` stage stops the run (`awaiting_approval`) unless the checkpoint is
  approved or `stop_on_gate=False`.

## 5. Where artifacts and checkpoints land

### Runtime data (`VICP_DATA_DIR`, default `~/.vicp`)

```
~/.vicp/
├── vicp.sqlite3     sessions, actions, assets, timelines, jobs, functions, voices, settings, cache
├── blobs/           content-addressed assets (SHA-256), shared by every session
├── uploads/         large uploads; voices/ holds enrolled voice samples
├── work/            transient job/render files, removed after the job
├── models/          whisper/ and coqui/ weights
└── fonts/           fonts available to text layers
```

MCP results that produce media (renders, TTS, STT, stills, SFX) are saved back as
session assets: the blob in `blobs/`, the name and metadata in `session_assets`. Inspect
them with `asset_list`, fetch them with `GET /api/sessions/{id}/assets/{name}`.

### Pipeline checkpoints (`project_dir`)

`CheckpointStore(project_dir)` writes one JSON file per stage:

```
<project_dir>/<stage>.json
<project_dir>/archive/<stage>.<epoch-ms>.json    superseded versions
```

Each checkpoint holds `stage`, `status` (`pending`, `running`, `awaiting_approval`,
`completed`, `failed`), `approved`, `approved_by`, `approved_at`, `data` (stage output
carried forward), `decision_log`, `cost_usd` and `timestamp`. Resume by running the same
manifest against the same `project_dir`: completed stages are loaded, not redone.

### Decision records

`vicp/core/decision_log.py` and `vicp/core/audit/__init__.py` append decisions
(choice, alternatives, confidence, reasoning) to a caller-supplied JSON path. Keep that
file beside the checkpoints when you want a run's audit trail in one place. Canonical
artifact shapes live in `vicp/core/artifacts.py`.

## 6. Gates to run

Run them in this order (CI runs `checks -> tests -> docker`; activate `.venv` first -
pre-commit hooks are `language: system`):

```bash
ruff check vicp tests
ruff format --check vicp tests
mypy vicp tests
vulture vicp tests
deptry .
lint-imports
pytest -q --no-cov -m "not models" -p no:cacheprovider
pytest --cov
```

| Gate | Command | Pass condition |
| --- | --- | --- |
| Lint | `ruff check vicp tests` | Zero findings |
| Format | `ruff format --check vicp tests` | No reformatting needed |
| Types | `mypy vicp tests` | Strict on `vicp`; `tests.*` relaxed by override |
| Dead code | `vulture vicp tests` | No unused code at confidence 80 |
| Dependencies | `deptry .` | No missing/unused/transitive issues |
| Import contracts | `lint-imports` | All five import-linter contracts kept |
| Tests | `pytest -q --no-cov -m "not models" -p no:cacheprovider` | Default suite green |
| Coverage | `pytest --cov` | 100% line and branch, child processes included |

Notes:

- `-m models` downloads about 215 MB of STT/TTS weights and needs network; leave it
  out unless you are testing model-backed speech.
- Perf and memory markers (`perf`, `memory`) assume an idle machine.
- One test at a time: `pytest tests/unit/test_new_phase3_modules.py::test_name -q`.
- `filterwarnings` turns `DeprecationWarning` from `vicp.*` into an error - stay on
  current APIs.
- Fixtures build real media with ffmpeg and Pillow (never mocks); the system `ffmpeg`
  must exist.
- Docker build (CI's third job):
  `docker build -t vicp:ci --build-arg TORCH_BACKEND=none --build-arg EXTRAS="stt blender" .`

## 7. Project conventions

### Typed

- `mypy` strict for `vicp` (`strict = true`, `warn_unreachable = true`, pydantic plugin);
  no explicit `Any` in new core APIs, `unknown` narrowed at boundaries.
- `tests.*` is under an `ignore_errors` override, but new tests should still be typed
  where cheap.
- Heavy third-party modules have `ignore_missing_imports`; never add an ignore for
  `vicp.*`.

### Documented

- Every module, public class and public function has a docstring that says what it is for
  and what it returns; parameters are described where the name is not enough.
- Comments explain *why* at the decision point, not *what* the line does.
- Keep `README.md`, `AGENTS.md` and the docs in sync when behaviour changes.

### 120 columns

- `ruff` line length is 120. Imports are sorted (`I`), modern syntax is preferred
  (`UP`), and security/simplification/complexity rules are on (`S`, `SIM`, `RUF`, `PL`,
  `PT`, `C4`, `RET`, `ARG`, `PTH`, `N`).
- `PLR0913`, `PLR0917`, `PLR0915` and `PLC0415` are ignored on purpose: keyword-rich typed
  signatures are the MCP tool schemas, `build_server` is a flat declaration list, and
  heavy optional engines import lazily.

### Core vs server

- `vicp/core` must never import `vicp.server`.
- `vicp.core` may not import `fastapi`, `starlette`, `uvicorn`, `jinja2` or `mcp`.
- `vicp.core.media` may not import `vicp.core.engines` or `vicp.core.service`.
- `vicp.core.engines` may not import `vicp.core.service`.
- `vicp.server` may import `vicp.core` (and the framework libraries).
- Enforced by import-linter in `pyproject.toml` and by
  `tests/unit/test_import_direction.py`; check both with `lint-imports` and pytest.

### Other rules

- Python 3.12+ (`>=3.12,<3.15`); 3.13 for the full extras (`bpy` wheel).
- Optional heavy engines (`bpy`, `TTS`, `faster_whisper`) are probed with
  `importlib.util.find_spec`, never imported at module top.
- Prefer a real dependency or an existing core module over new custom code.
- No suppressions to make a gate pass: no `# type: ignore`, `eslint-disable`,
  `#[allow(...)]`, coverage lowers or snapshot/baseline raises without explicit consent.
  Fix the code or the configuration instead.
