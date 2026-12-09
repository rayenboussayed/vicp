# Remaining gaps: every partial and missing row of the three audits

Sources: [`audit-openmontage.md`](audit-openmontage.md), [`audit-openfilm.md`](audit-openfilm.md),
[`audit-fframes.md`](audit-fframes.md), plus the `## Status update (v0.5.11)` sections of the three
feature matrices and the repository history.

Baseline: the audits were last refreshed at v0.5.10 and last edited in the v0.5.11 commit
(`git log -- docs/audit-*.md`); the tree is now v0.5.12 (`pyproject.toml: version = "0.5.12"`).
Every `module::function` cited below as existing was checked with `grep`/`ls` in the current tree.
The "what would close it" column restates the remaining gap recorded by the audit; where a gap
has since been closed or re-checked, the row says so and names the symbol that closed it. This
document changes no code.

Status definitions (same as the audits): **implemented** - a real module/function does the
feature; **partial** - something exists but a named sub-part is missing; **missing** - nothing in
the tree does it; **out-of-scope** - a Node/JS/browser (or Rust/GPU) runtime the pure-Python port
cannot provide, with the Python substitute cited.

## 1. Counts per status at the latest refresh

These are the audits' own summary counts (they match the per-row tables as last refreshed).

**OpenMontage - 103 rows**

| Status | Count |
|---|---|
| implemented | 89 |
| partial | 10 |
| out-of-scope | 3 |
| missing | 1 |
| **total** | **103** |

**OpenFilm - 50 rows**

| Status | Count |
|---|---|
| implemented | 25 |
| partial | 24 |
| out-of-scope | 0 |
| missing | 1 |
| **total** | **50** |

**fframes - 79 rows**

| Status | Count |
|---|---|
| implemented | 57 |
| partial | 2 |
| out-of-scope | 12 |
| missing | 8 |
| **total** | **79** |

The per-row tables in section 3 list exactly these rows: 10 partial + 1 missing (OpenMontage),
24 partial + 1 missing (OpenFilm), 2 partial + 8 missing (fframes) - 46 rows in total.

## 2. What changed since the refresh (re-verified in the current tree)

These are the named gaps that are no longer accurately described by the audit text. They stay in
the tables below with the remaining part stated.

- **OpenMontage #1 (Animated Explainer):** the missing publish stage now exists -
  `pipeline_defs/animated_explainer.yaml` has a `publish` stage and `handlers.py::publish_handler`
  builds the metadata/chapters/thumbnail plan. The voiceover audio is still only planned
  (`handlers.py:273` writes `vo_<sid>.wav` as a filename).
- **OpenFilm #1 (Film container):** the `<style>` block is now interpreted -
  `film_html.py::parse_css_rules` is called by `film_to_timeline` (`film_html.py:545`), with a
  deliberate subset (`_SUPPORTED_CSS`: left/top/width/height/transform/opacity/display).
- **OpenFilm #5 (Clip transforms):** `muted` now reaches the renderer through the film import
  (`film_html.py:197`, `audio=not clip.muted`); `playback.ClipTransform` as a whole is still
  unused by production code.
- **OpenFilm #9 (Vision effects):** landmark-driven beauty now exists as a library function -
  `beauty.py::FaceLandmarks` and `beauty.py::plan_from_landmarks` (line 191). No landmark detector
  ships (the module says so and the caller supplies the landmarks).
- **OpenFilm #20 (Edit/Cut):** the editor backend now has `edit_editor.py::timeline_speed`,
  `timeline_fade`, `timeline_import` (EDL/FCPXML import), `timeline_crop`, `timeline_grade`,
  `timeline_captions` and `timeline_voiceover`, all wired into `static/edit_timeline.js`:
  gain / speed / fades / crop / grade on the selected clip, SRT caption editing and a
  voiceover track with volume. The grade is stored on the timeline itself
  (`schemas.py::Timeline.grade`, `timeline_edit.py::set_grade`) and the renderer applies it with
  `color_grade.py::apply_lut` after encoding (`media/render.py::render`), so the LUT reaches the
  picture; a missing or invalid LUT fails the render instead of shipping it ungraded.
- **OpenFilm #31 (Connectors):** `vicp/server/mcp_client.py` now exists (with
  `tests/unit/test_mcp_client.py`), but no module imports it yet - plugin connectors still cannot
  reach an external MCP server.
- **OpenFilm #19 (Screening):** `static/screening_player.js` was added in v0.5.12 (a frame
  preview player); the audit's named gaps (drag stretches, zoom strip, circle regions, pointing
  from the UI) are not addressed by it.
- **OpenFilm #25 (Agent skills):** `requires` dependency resolution now exists -
  `agent_skills.py::AgentSkill.requires`, `register_skill(requires=...)`, `resolve_requirements`
  (topological order, missing-dependency and cycle errors) and `load_order`. Skills-as-plugins and
  wiring `agent_skills` into the MCP tools remain.
- **fframes #70 (audio examples):** `examples/audio_announce.py` now ships; the podcast,
  teej-podcast and tiktok examples are still absent.

## 3. Every row still marked partial or missing

Blocker categories: **browser-only runtime**, **needs API credentials**, **needs ML model
weights**, **no public API**, **GPU hardware**, **incremental work**. A row can carry a primary
category plus a secondary one in parentheses.

### 3.1 OpenMontage (`docs/audit-openmontage.md`)

| # | Feature | Status | Blocker category | What exists today (verified module::function) | Python substitute | What would close it |
|---|---|---|---|---|---|---|
| 1 | Animated Explainer pipeline | partial | incremental work | `pipeline_defs/animated_explainer.yaml` (8 stages incl. `publish`), `handlers.py::HANDLERS`, `_render_asset_still`, `_asset_render_summary`, `publish_handler` | n/a - the Python pipeline is the implementation | Voiceover audio synthesis (`vo_<sid>.wav` is a planned filename only, `handlers.py:273`) and remote asset generation (assets are planned/rendered stills; provider-backed generation needs keys). The publish stage is closed. |
| 2 | Animation pipeline | partial | incremental work | `pipeline_defs/animation.yaml`, `handlers.py::ANIMATION_HANDLERS`, `animation_storyboard_handler` (three fixed shots), `animation_asset_gen_handler`, `animation_compose_handler` | n/a | Replace the fixed three-shot storyboard with a real planner - `vicp/core/storyboard.py::generate_storyboard` already exists and is used by the explainer scene stage. |
| 4 | Character Animation pipeline | partial | incremental work | `pipeline_defs/character_animation.yaml`, `pipeline_defs/character.yaml`, `handlers.py::CHARACTER_ANIMATION_HANDLERS`, `CHARACTER_HANDLERS`, artifacts `character_design.py`, `rig_plan.py`, `pose_library.py`, `action_timeline.py`, `character_qa.py` | n/a | An SVG rig renderer and a rig player: no `RigPlayer`/`play_rig` exists anywhere in `vicp/` or `tests/` (grep), so poses are stills and the compose stage only builds transform tracks. |
| 8 | Hybrid pipeline | partial | incremental work (provider generation would need API credentials) | `pipeline_defs/hybrid.yaml`, `handlers.py::HYBRID_HANDLERS`, `hybrid_source_ingest_handler`, `hybrid_support_visuals_handler`, `hybrid_compose_handler` | n/a | Support visuals are still stock/corpus references, not generated graphics. Close by drawing them with the existing scene components/SVG rasteriser, or by routing to `image_generate`/`video_generate` (keys required). |
| 9 | Localization & Dub pipeline | partial | incremental work (cloud translation would need API credentials) | `pipeline_defs/localization.yaml`, `handlers.py::LOCALIZATION_HANDLERS`, `localize.py::Locale`, `DubPlan`, `plan_localization`, `validate_locale`, `rtl_locales`, `estimate_cost`, `localization_translate_handler`, `localization_tts_handler`, `localization_lipsync_handler`, `localization_compose_handler` | n/a | A translation engine in the translate handler and real TTS synthesis: the local engine exists (`engines/speech.py::synthesize`), the handler currently reuses supplied clips. |
| 11 | Screen Demo pipeline | partial | incremental work | `pipeline_defs/screen_demo.yaml`, `handlers.py::SCREEN_DEMO_HANDLERS`, `screen_demo_capture_handler` (plans the argv only), `screen_recorder.py::ScreenCapturePlan`, `plan`, `validate`, `ffmpeg_command`, `record`, `record_available`, `screen_capture.py` | n/a | Capture: call `screen_recorder.record` from the capture handler (it already runs a bounded ffmpeg capture behind `confirmed=True` in the `screen_record` MCP tool). Zoom and captions: implement the handlers from the plan instead of fixed numbers. |
| 49 | Stock sources (17 free archives) | partial | no public API (Videvo, Mixkit, JAXA) / WAF on NOAA photo library | `stock_sources.py::STOCK_SOURCES` (17), `stock_search.py::StockQuery`, `plan_search`, `search_sources`, `stock_fetch.py::nasa_search`, `wikimedia_search`, `openverse_search`, `archive_org_search`, `loc_search`, `met_search`, `esa_search`, `noaa_search`, `dareful_search`, `coverr_search`, `pond5_search`, `nara_search`, `pexels_search`, `pixabay_search`, `unsplash_search`, `search_all`, `download` | n/a | Search clients for JAXA, Videvo and Mixkit (14 of 17 have one). JAXA has no usable keyless search API (HTML-only gallery; G-Portal CSW GET has no free-text search); Videvo/Mixkit have no public API - drop them from the catalog or use a licensed agreement. NOAA's photo library is WAF-blocked; `noaa_search` reads NOAA Ocean Exploration's WordPress media API. |
| 54 | Music/SFX providers | partial | no public API | `providers/adapters.py::MUSIC_PROVIDERS` (line 357), `suno` descriptor (line 359), `media/audio.py::SFX`, `synth`, `catalog.py` ("sfx": `SFX.describe()`), `provider_client.py::PROVIDER_ENDPOINTS` (imported by `routing.py`), `music_generate`/`sfx` MCP tools | Local synthesized SFX and beds (`media/audio.py::synth` through the `SFX` registry, `catalog.py`) | A Suno client. Suno exposes no official public API and has no `PROVIDER_ENDPOINTS` entry; keep the synthesized path until a licensed API/gateway exists. |
| 60 | Local GPU generation | partial | GPU hardware / needs ML model weights | `local_gpu.py::GpuGate`, `evaluate`, `from_env`, `describe`, `engines/blender.py`, `local_video_gen.py::MODELS`, `plan`, `available`, `generate`, `encode_args`, MCP `local_video_generate` (`mcp_server.py:2204`) | CPU/Blender alternatives: local Blender rendering (`engines/blender.py`) | A real diffusion pipeline: `local_video_gen.generate` runs only an injected `pipeline` callable and otherwise returns `dry_run` (verified in the source), so a torch/CUDA pipeline plus downloaded weights (ltx-video, cogvideo, wan, hunyuan) is required. `compose.gpu.yaml` exists for a GPU host. |
| 70 | Schema-validated artifacts | partial | incremental work | `artifacts.py::validate` (line 44), `schemas.py` Pydantic models, `artifact_schema.py::SCHEMAS`, `pipelines/runner.py::PipelineRunner(validate_artifacts=...)`, `_validate_stage` (line 94), `pipeline_defs/*.yaml` | n/a | The runner now validates automatically when any stage declares an `artifact` (`validate_artifacts=None`; `True` forces it, `False` disables it, and `StageResult.validated` records whether it ran), but `CheckpointStore.save` does not validate and full JSON Schema (not only Pydantic structural checks) is the remaining stretch. Every manifest that declares artifacts passes `tests/integration/test_pipeline_artifact_parity.py` with validation forced on; stages whose payload is not a canonical artifact shape (the explainer `assets` list, storyboard `shots`, the single-character design payload) stay undeclared. |
| 100 | Makefile setup | missing | incremental work | Nothing - `ls Makefile makefile justfile` fails; the workflow lives in `pyproject.toml` `[project.scripts]`, `docker-compose.yaml` and `AGENTS.md`/README commands | The documented pip/pytest/docker compose commands | Add a Makefile (or justfile) wrapping the documented commands, or record that `vicp`/`pytest`/`docker compose` are the interface. |

### 3.2 OpenFilm (`docs/audit-openfilm.md`)

| # | Feature | Status | Blocker category | What exists today (verified module::function) | Python substitute | What would close it |
|---|---|---|---|---|---|---|
| 1 | Film container (`film.html`) | partial | incremental work | `film_html.py::timeline_to_film_html` (114), `parse_film_html` (143), `parse_css_rules` (307), `film_to_timeline` (514), `film/parser.py::parse_film`, `film_html._caption_layers`, `extract_overrides`/`apply_overrides`, MCP `film_html_export`/`film_import`/`film_html_parse`, web `/api/editors/film/html/parse` | n/a | The named CSS gap is closed with a deliberate subset (left/top/width/height/transform/opacity/display; everything else is dropped). Widening the subset (animation/keyframes - see #6) is the only follow-up; re-status candidate. |
| 2 | Deterministic `frame(t)` page protocol | partial | browser-only runtime | `frame_protocol.py::parse_page_protocol`, `frame_requests`, `sample_requests`, `validate_request`, `page_render.py::render_page_frame`, `page_frame_hashes`, `validate_page`, `protocol_preamble`, MCP `frame_protocol_parse` (`mcp_server.py:1814`), web `/api/editors/frame-protocol/parse` and `/frame-protocol/requests` | `page_render.render_page_frame` executes the page as a Timeline without a browser | Expose `render_page_frame` as an MCP tool/web route (nothing outside tests/perf calls it today). Running the page's own JavaScript under the pinned clock (`protocol_preamble`/`host_clock_prelude`) needs a browser or JS engine and cannot be done in pure Python. |
| 5 | Clip transforms (at, speed, reverse, volume, muted, disabled) | partial | incremental work | `film/parser.py::_FilmParser.handle_starttag`, `film/models.py::Clip`, `playback.py::ClipTransform`, `schemas.VideoSource` (speed/volume_db/reverse), `media/compositor.py::_video_frame`, `_source_time`, `media/audio.py::render_video_layer_audio`, `film_html.py:197` | n/a | `muted` now reaches `VideoSource.audio` at import; speed/reverse/disabled reach the renderer through the schema fields. `playback.ClipTransform` is still called by nothing - fold it into the schemas or delete it so there is one contract. |
| 6 | CSS placement & animation | partial | incremental work | `css_transform.py::CssPlacement`, `placement`, `to_style`, `from_layer`, `validate`, `apply_to_clip_html`, MCP `parity_css_placement`, web `/api/editors/css/placement`, `film_html._placement` | n/a | CSS keyframes on clip time, `--clip-length` and `--fx-*` custom properties (no occurrence of either in `vicp/` - grep), and routing `from_layer` through the film import. |
| 7 | 3D CSS pictures | partial | incremental work | `css_transform.py::to_style` (translateZ/rotateX/rotateY/preserve-3d/perspective), `schemas.Transform` (`rotation_x`, `rotation_y`, `z`) | n/a | The film parser still does not read `--fx-z/rx/ry/ax/ay` (grep finds none), and layers share no perspective camera. |
| 9 | Vision effects (cutout, beauty, chroma key) | partial | needs ML model weights (landmarks) / incremental work (chroma) | `enhance/__init__.py::remove_background`, `plan_matting`, `MattingQuality`, `beauty.py::BeautyPlan`, `plan`, `ffmpeg_filter`, `FaceLandmarks`, `plan_from_landmarks` (191), `face_enhance.py::FaceEnhancePlan`, `media/fx.py::chroma_key`, `chroma_key.py::ffmpeg_filter`, MCP `enhance_remove_bg`/`beauty_filter`/`chroma_key_filter` | Pillow luminance key fallback in `enhance` | Ship an offline face-landmark model (weights) so `plan_from_landmarks` has input, implement the shaping features, and apply the chroma plan to pixels in the compositor instead of returning an ffmpeg string. |
| 10 | Overrides (hand edits) | partial | incremental work | `film_html.py::extract_overrides`, `apply_overrides`, `set_override`, `override_for`, `remove_override`, `validate_overrides`, `overrides.py::OverrideStore`, `apply_overrides`, `load_and_apply`, `store_path`, `read_store`, `service.py::Service.override_store_path`, `_with_overrides`, `render`, `preview_frame`, `film/models.py::Override`, `film/parser.py::_parse_overrides`, `timeline_edit.set_fades`, web `/api/edit/timeline/fade` | n/a | The session store (`<uploads_dir>/<session_id>/overrides.json`) is now applied by `Service.render`/`preview_frame`/`render_frame` (text, transform, fade, volume, split) and overridden clip ids are recorded as `overridden_clips` in the job; an editor that writes the store from the UI, style/lock overrides (no Layer field) and volume-point overrides remain. |
| 19 | Screening | partial | incremental work | `screening_editor.py::inspect_film`, `point_at_region`, `film_timeline`, `static/screening.js`, `static/screening_player.js`, `/api/editors/state/transport`, `/state/select`, `/state/scenes` | n/a | Drag stretches, a zoom strip, circle regions, and pointing from the UI (`screening.js` never calls `/point`). The new `screening_player.js` is a preview player only. |
| 20 | Edit (Cut) | partial | incremental work | `edit_editor.py::timeline_summary`, `timeline_trim`, `timeline_split`, `timeline_reorder`, `timeline_gain`, `timeline_clip_gain`, `timeline_speed`, `timeline_fade`, `timeline_import`, `timeline_crop`, `timeline_grade`, `timeline_captions`, `timeline_voiceover`, `static/edit_timeline.js`, `interchange.py::to_edl`, `to_fcpxml`, `from_edl`, `from_fcpxml`, `validate_export`, MCP `interchange_edl`/`interchange_fcpxml` | n/a | Closed since the refresh: the grade now renders. The LUT lives on the timeline (`schemas.py::Timeline.grade`, `timeline_edit.py::set_grade`) and `media/render.py::render` applies it with `color_grade.py::apply_lut` after encoding (a `graded` flag is in the render report); a missing or invalid LUT fails the render instead of shipping it ungraded. Crop, captions and VO exist on the backend and in the page. |
| 21 | Canvas | partial | incremental work | `canvas_editor.py::validate_board`, `static/canvas_board.js` (nodes, wires, palette, autosave), `editors.py::canvas_node_version_save_endpoint`, `canvas_node_versions_endpoint`, `canvas_group_save_endpoint`, `canvas_groups_endpoint`, `canvas_generate_endpoint` | n/a | Applying board operations into a Timeline. |
| 22 | Color | partial | incremental work | `color_scopes.py::Histogram`, `Waveform`, `Vectorscope`, `curve_lut`, `apply_curve`, `media/lut.py`, `color_grade.py::apply_lut`, `color_match.py`, web `/api/color/*`, MCP `color_histogram`/`color_apply_curve`/`color_grade` | n/a | Colour wheels and a grade editor UI (no "wheel" in `color_scopes.py` or `editors.py` - grep). |
| 23 | MCP server (`openfilm mcp`) | partial | incremental work | `server/mcp_server.py::build_server` (127), `server/web/app.py::create_app`, `__main__.py` | n/a | Tools are static: nothing re-lists them when plugins change (no `refresh_tools`/`relist`/`list_tools` in `mcp_server.py` - grep). |
| 24 | Actions framework | partial | incremental work | `tool_registry.py::ToolSpec`, `ToolRegistry`, `db.py::Action` (119) | n/a | Declarative action descriptors with JSON-Schema input and effects (read/write/spend/send), plus command/agent/MCP surfaces; `ToolRegistry` is not used by the MCP server, and `Action` is only an audit row. |
| 25 | Agent skills (SKILL.md) | partial | incremental work | `agent_skills.py::AgentSkill`, `register_skill`, `skills_for_provider`, `skills_for_capability`, `list_all`, `resolve_requirements`, `load_order`, `stage_skills.py::parse_skill`, `render_skill`, `validate_skill`, `load_skills`, MCP prompt `explainer_video` | n/a | Skills-as-plugins and wiring `agent_skills` into the MCP tools (`stage_skills` is already reachable, `mcp_server.py:1648`). `requires` dependency resolution is closed (topological `load_order`, missing-dependency and cycle errors). |
| 26 | Agent pointing/refs | partial | incremental work | `screening_editor.py::point_at_region` | n/a | Chat references carrying link/kind/label/facts/image and hover/reveal/frame - vicp has no chat UI, so this is a product surface, not just code. |
| 27 | Overrides as hand edits | partial | incremental work | `overrides.py::OverrideStore` (`set`, `get`, `remove`, `read`, `apply`), `store_path`, `read_store`, `service.py::Service._with_overrides` (applied by `render`/`preview_frame`), `film_html` override block functions | n/a | The render path now applies the session store and records `overridden_clips` on the job; an editor that saves the user's tweaks into the store from the UI remains. |
| 28 | Plugin manifest (Agent Plugin 1.0) | partial | incremental work | `plugin_manifest.py::PluginManifest`, `parse_manifest` (121), `validate_manifest` (145), `discover` (188), `discover_entries` (207), `load_entry` (248), `plugin_runtime.py::PluginRegistry`, `shared_registry`, MCP `plugin_discover`/`plugin_runtime_*`, web `/api/editors/plugins/*`, `/ui/plugins` | n/a | The manifest still lacks blocks, opens, shares, permissions and actions (grep finds none in `plugin_manifest.py`). |
| 31 | Connectors (mcp.json) | partial | incremental work | `plugin_runtime.py::ConnectorDescriptor` (83), `find_connector` (387), `connectors_state` (415), MCP `plugin_connectors`, web `/api/editors/plugins/connectors`, `server/mcp_client.py` (library + unit test) | n/a | Wire the declared connectors to `mcp_client` so a connector can actually reach an external MCP server - nothing imports `mcp_client` yet. |
| 32 | Community (plugins/assets/skills/examples) | missing | incremental work | Nothing in `vicp/` (no sharing/marketplace surface) | n/a | A sharing/review/install surface; there is no upstream service to call, so it has to be designed and hosted. |
| 35 | Links (`#clip-id`, `#t=`, `#xywh=`) | partial | incremental work | `film/fragments.py::parse_fragment` (`#t=`, `#track=`) | n/a | `#clip-id` and `#xywh=` forms, and one uniform link scheme across assets and previews. |
| 36 | Media library (`openfilm get`) | partial | no public API / incremental work | `Service.import_asset`, `upload`, `catalog.py::catalog`, `stock_sources.py::STOCK_SOURCES`, `stock_search.py::plan_search`, `stock_fetch.py` clients (+ `search_all`, `download`), MCP `stock_search_live`/`stock_download` | n/a | The same stock clients as OpenMontage #49 (NOAA, JAXA, Videvo, Mixkit), connected-service import, and a sticker/music asset library (SFX are synthesized, `media/audio.py::SFX`). |
| 41 | Face beauty retouch | partial | needs ML model weights / incremental work | `beauty.py::BeautyPlan`, `plan`, `ffmpeg_filter`, `FaceLandmarks`, `plan_from_landmarks`, `face_enhance.py::FaceEnhancePlan`, `enhance/__init__.py::restore_face`, `face_tracking.py::track_faces`, MCP `beauty_filter`/`enhance_restore_face`/`face_tracks` | `restore_face` ONNX path with an unsharp fallback | A face-landmark detector (weights - none ships) and per-feature shaping (slim, eye/lip) parameters; `plan_from_landmarks` only derives smoothing/sharpening from face size. |
| 43 | Color scopes/wheels/curves | partial | incremental work | `color_scopes.py::histogram`, `waveform`, `vectorscope`, `curve_lut`, `apply_curve` | n/a | Colour wheels and a grade editor UI. |
| 44 | Canvas board | partial | incremental work | `canvas_board.js`, `canvas_editor.py::validate_board`, autosave endpoints, node-version/group endpoints, `editors.py::canvas_generate_endpoint` | n/a | Applying board operations into a timeline, and provider-backed generation for the non-text node kinds. |
| 45 | Canvas generate | partial | needs API credentials / incremental work | `providers/adapters.py` descriptors, `selector.select_provider`, `atlas_gateway.py::Gateway`, `find_route`, `routes_for`, `cheapest`, `AtlasClient`, MCP `select_provider`/`score_provider`/`provider_contracts`, generation tools `image_generate`/`video_generate`/`music_generate`/`sfx`/`tts`, `blender_render`, `editors.py::canvas_generate_endpoint`, `_canvas_generate_asset` (2147) | `_canvas_generate_asset` renders real PNG stills via `scene_components` + `media/svg_raster` | Route the generate endpoint to the provider tools for node kinds other than text/number/data; real generation needs provider keys, otherwise it stays a dry run. |

### 3.3 fframes (`docs/audit-fframes.md`)

| # | Feature | Status | Blocker category | What exists today (verified module::function) | Python substitute | What would close it |
|---|---|---|---|---|---|---|
| 22 | SkSL/Shadertoy shaders | missing | GPU hardware (a CPU path is incremental) | None - the only shader use is `media/skia_canvas.py::draw_linear_gradient`; no `RuntimeEffect`/`SkSL`/`ShaderUniforms` in `vicp/` (grep) | None; nearest is the Skia gradient | Implement a SkSL `RuntimeEffect` path on `SkiaCanvas` (Skia can run it on CPU) with uniforms and backdrop sampling; a real-time/Shadertoy-compatible path needs the GPU. |
| 27 | Hardware frame export | partial | GPU hardware | `media/ffmpeg.py::HW_ENCODERS` (19), `encoder_args` (79), `encoder_works` (93), `pick_encoder` (122) | Hardware encoding via ffmpeg when available, else `libx264` | Zero-readback export from the Skia texture (yuv420p/nv12) is a Rust/GPU integration; on the Python side the ffmpeg encoder selection is already done. |
| 59 | Podcast/teej-podcast examples | missing | incremental work | None (`examples/` has no podcast example - `ls`) | `spectrum.py` + `media/captions.py` can draw and caption audio | Add a podcast-visualisation example (audio spectrum + captions). |
| 60 | hello-world | missing | incremental work | None - `examples/` has no starter example (`ls`); `templates.py` is a timeline-slot template library | `templates.py` + `project_scaffold.create_project` | Add a minimal hello-world example. |
| 65 | beta | missing | incremental work | None (`examples/` - `ls`) | n/a | Add the multi-scene example. |
| 66 | marketing | missing | incremental work | None (`examples/` - `ls`) | n/a | Add the marketing example. |
| 70 | audio-announce/podcast/teej-podcast/tiktok examples | missing | incremental work | `examples/audio_announce.py` now ships; no podcast/teej/tiktok example (`ls`) | `spectrum.py`/`waveform.py` for the remaining visuals | Add the podcast, teej and tiktok examples on the existing audio-visualisation modules. |
| 73 | low-poly-art/pixel-memory/anamorphic-video | missing | incremental work | None (`examples/` - `ls`) | n/a | Add these renderer-stress and memorial examples. |
| 74 | Preview timeline layout | missing | incremental work | None - editor templates/scripts have no landscape/portrait placement rule (grep) | The existing editor pages in `server/web/templates/` | Implement the fframes landscape/portrait timeline placement rule in the editor layout. |
| 76 | Keyboard shortcuts | partial | incremental work | `editor_commands.py::COMMANDS` (line 36; 12 commands - Space, Shift+Space, S, T, Delete, Ctrl+A, Ctrl+Z, Ctrl+Shift+Z, +, -, Ctrl+E), `static/edit_timeline.js` arrow stepping | n/a | `[`/`]` scene jump, `,`/`.` frame step and a `T` hide-timeline key (T is trim today), wired in the browser. |

## 4. Out of scope: Node/JS runtimes and their substitutes

From the OpenMontage audit (#61, #62, #68). These are not gaps to close in Python; the substitute is
the documented Python path.

| Audit | # | Runtime | Python substitute (verified) |
|---|---|---|---|
| OpenMontage | 61 | Remotion (React) composer | `media/compositor.py::Compositor`, `media/render.py::render`, `compose_dispatcher.py::ComposeDispatcher`/`RenderRuntime`/`RuntimeSwapError` |
| OpenMontage | 62 | HyperFrames (HTML/GSAP) composer | `film_html.py::timeline_to_film_html`/`parse_film_html`, `precompose.py::precompose_gate` (delivery/slideshow/renderer checks), the Python compositor |
| OpenMontage | 68 | Ink-theater engine (JS/HyperFrames) | `ink_theater.py::InkStroke`/`InkScene`/`MocapPlan`/`plan_scene`/`plan_mocap`/`wobble`, drawn by the Python compositor (no dedicated ink renderer exists) |

The fframes audit's 12 out-of-scope rows are Rust/GPU/native-player features (shaders, 3D, wgpu,
GPU preview, WASM editor, native player, VideoToolbox decode), not Node/JS runtimes; their
row-by-row substitutes are in [`audit-fframes.md`](audit-fframes.md).

## 5. How to close each category

- **browser-only runtime** - cannot run under the pure-Python constraint. Keep and expose the
  Python-side substitute (`page_render.render_page_frame`), and leave the live-page part (the
  page's own JavaScript under a pinned clock) to a browser or JS engine. Do not reimplement a JS
  runtime.
- **needs API credentials** - the user must supply keys (in `.env`, or the provider's own
  environment variable) and restart the service; without a key the provider path is a dry run.
  Never invent an endpoint or hardcode a key.
- **needs ML model weights** - a gated download: ONNX models are declared in
  `enhance/onnx_runner.py::ENHANCE_MODELS`, CLIP/BLIP load lazily in `corpus/embedder.py` and
  `analysis_tools.py`, and diffusion checkpoints are what `local_video_gen` would need. The
  repository's `AGENTS.md` documents that `pytest -m models` downloads ~215 MB of weights, so the
  weight-dependent tests are kept behind that marker.
- **no public API** - there is nothing to call. Either drop the source from the catalog
  (`stock_sources.STOCK_SOURCES`, the `suno` descriptor) or negotiate a licensed access; scraping
  a site that offers no API is not a fix.
- **GPU hardware** - needs a CUDA/GPU host (`compose.gpu.yaml` exists) and GPU-only stacks (torch
  diffusion, Skia GPU surface, native player). On CPU the Python substitutes are the ffmpeg
  encoders, Pillow/Skia CPU rasterisation and the server-side preview.
- **incremental work** - ordinary engineering in the module that already exists: implement the
  named sub-part, keep the pure planners, and add unit/e2e tests (the repository has real-media
  fixtures and per-feature integration suites). Most of the 46 rows are here.

## 6. Limits of this document

- It records the audits' rows, not a fresh full audit: only the partial/missing rows and the
  closures listed in section 2 were re-checked against the tree.
- The missing behaviour in each row comes from the audit's evidence column; the existing
  modules it names were verified to exist in the tree.
- Counts in section 1 are the audits' own and were not recomputed after the v0.5.12 changes.
