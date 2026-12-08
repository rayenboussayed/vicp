# Audit: OpenFilm feature matrix against the vicp codebase

Refreshed at v0.4.98 against the codebase; rows verified individually.

Scope: every row of [`feature-matrix-openfilm.md`](feature-matrix-openfilm.md) (50 features), checked one by one against
`vicp/core/` and `vicp/server/` at commit `a27427c` (v0.4.87). Read-only audit; no code changes.

Method: each row was verified with `grep`/`ls`/`find` in the working tree before being written down. Evidence cites the
module and the function (or class) that does the work. A row is not called implemented because a similar name exists:
the function must actually do what the row describes and be reachable (used by a renderer, an MCP tool or an HTTP route).
The per-row notes in the source matrix were written at analysis time and are treated as historical; this audit reflects
the current code.

## Status legend

| Status | Meaning |
|---|---|
| **implemented** | The feature (or its working vicp equivalent) exists and is wired. |
| **partial** | Some sub-parts exist; the notes say exactly what is missing. |
| **out-of-scope** | Browser/Chromium-only runtime under the pure-Python constraint; the Python substitute is cited. |
| **missing** | Nothing does it. |

## Feature-by-feature table

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 1 | Film container (`film.html`) | partial | Export: `vicp/core/film_html.py:timeline_to_film_html`. Import: `vicp/core/film/parser.py:parse_film` and `film_html.parse_film_html`. MCP: `film_html_parse`; web: `/api/editors/film/html/parse`. | Export writes a stage, track sections and video/image/text/audio/iframe clips. Import returns only a summary (`width`, `height`, `duration`, `tracks`, `clips`) - there is no Film→Timeline reconstruction, so it is not a round-trip. The exported timing is written as `data-at`/`data-end` while the parser reads `at`; CSS look is kept as raw text (`Film.styles`) and never interpreted; `<track>` captions are not parsed. No MCP/web tool exposes `timeline_to_film_html` (library-only). |
| 2 | Deterministic `frame(t)` page protocol | partial | `vicp/core/frame_protocol.py:parse_page_protocol, frame_requests, sample_requests, validate_request`. MCP: `frame_protocol_parse`; web: `/api/editors/frame-protocol/parse`, `/frame-protocol/requests`. | The host side is implemented in pure Python: reads the `window.film = {...}` declaration, plans export/sample requests at exact `t = index/fps`, and validates `t`/`how`/`index`. Actually executing the page and capturing `frame(t)` needs a browser (out of scope); the Python substitute is the protocol planner plus `host_clock_prelude`. |
| 3 | Host clock control | implemented | `vicp/core/frame_protocol.py:host_clock_prelude`. | Generates the JS prelude that pins `performance.now`, `Date.now`, `Math.random` (seeded LCG) and `requestAnimationFrame`/`cancelAnimationFrame` (queued, flushed by `FILM_CLOCK.flush()`) to `FILM_CLOCK.set(t, fps)`. Injecting it into a live page is browser-side. |
| 4 | Media fragments `#t=in,out` | implemented | `vicp/core/film/fragments.py:parse_fragment`; `vicp/core/film/models.py:MediaFragment`; `vicp/core/film_html.py:_clip_source` maps the fragment into `VideoSource.start_s`/`end_s`; `vicp/core/schemas.py:VideoSource.clamped_duration`; `vicp/core/media/compositor.py:_source_time` applies the out point. | The fragment's in/out now reach media decoding: the compositor caps the source span to `[start_s, end_s)` (and the audio renderer does the same). |
| 5 | Clip transforms (at, speed, reverse, volume, muted, disabled) | partial | Parsed: `vicp/core/film/parser.py:_FilmParser.handle_starttag`. Modeled: `vicp/core/film/models.py:Clip`, `vicp/core/playback.py:ClipTransform` (speed, reverse, muted, disabled, volume points, fades, `ffmpeg_atempo`). Applied: `schemas.VideoSource.speed` (le 16), `volume_db`, `audio` in `vicp/core/media/compositor.py:_video_frame` and `vicp/core/media/audio.py:render_video_layer_audio`. | Speed, volume, reverse and disabled reach the renderer (`VideoSource.reverse`, `Layer.enabled`); muted exists only as a field in `playback.ClipTransform`, which nothing calls. |
| 6 | CSS placement & animation | partial | `vicp/core/css_transform.py:placement, to_style, from_layer, validate, apply_to_clip_html`. MCP: `parity_css_placement`; web: `/api/editors/css/placement`. | Converts fraction geometry into px `left/top/width/height` plus `rotate` and a 3D transform, and injects a `style` attribute into a clip snippet. Missing: CSS keyframes on clip time, `--clip-length` and `--fx-*` custom properties. `film_html._placement` emits only left/top/width/height, and `from_layer` is not called by any production path. |
| 7 | 3D CSS pictures | partial | `vicp/core/css_transform.py:to_style` (`translateZ`, `rotateX`, `rotateY`, `transform-style: preserve-3d`, `perspective: 1000px`). | The 3D style string exists and `schemas.Transform` carries `rotation_x`/`rotation_y`/`z`, which `from_layer` passes through; the film parser still does not read `--fx-z/rx/ry/ax/ay` and there is no perspective camera shared by layers. |
| 8 | Color grading `--of-lut` | implemented | `vicp/core/color_grade.py:apply_lut` (ffmpeg `lut3d`, `input_transfer="sdr"/"hlg"/"pq"`); `vicp/core/media/lut.py:load_lut, load_cube, load_ctf, load_clf, apply_cube, transfer_from_hlg, transfer_from_pq`. MCP: `color_grade`. | `.cube`, `.ctf` and `.clf` are parsed, and HDR (HLG/PQ) input is decoded to linear light and mapped to SDR before the LUT. Output is still SDR. |
| 9 | Vision effects (cutout, beauty, chroma key) | partial | Cutout: `vicp/core/enhance/__init__.py:remove_background` (quality-planned ONNX matting with a model fallback chain, else Pillow luminance keying). Beauty: `vicp/core/beauty.py:ffmpeg_filter` and `vicp/core/face_enhance.py`. Key: `vicp/core/media/fx.py:chroma_key` (compositor effect) and `vicp/core/chroma_key.py:ffmpeg_filter`. MCP: `enhance_remove_bg`, `beauty_filter`, `chroma_key_filter`. | Basic versions exist: cutout now has quality modes and alpha refinement (`enhance.MattingQuality/plan_matting`), but beauty is still a generic smartblur/unsharp/eq pass with no face landmarks, and the chroma plan is exposed as an ffmpeg filter string while only the fx `chroma_key` is applied to pixels. |
| 10 | Overrides (hand edits) | partial | `vicp/core/film_html.py:extract_overrides, apply_overrides, set_override, override_for, remove_override, validate_overrides`; `vicp/core/overrides.py:OverrideStore`; `film/models.py:Override`; `film/parser.py:_parse_overrides`; web `/api/edit/timeline/fade` applies fade overrides via `timeline_edit.set_fades`. | Text/style/translate/scale/rotate/fade/volume/lock/split are parsed and stored, and the JSON block edits round-trip as text. Only the fade kind is applied in a reachable path; no renderer reads `Override` or `OverrideStore` (only tests do). |
| 11 | WebVTT words & captions | implemented | `vicp/core/film/vtt.py:parse_vtt` (word tokens `<ts>word`); `vicp/core/media/captions.py:load_words, group_words, to_srt, to_vtt, to_ass, CaptionTrack`; `caption_styles.py:to_ass_header`. MCP: `captions_export`. | Word-level VTT parses and captions export as SRT/VTT/ASS. Styling is ASS; CSS `::cue` styling and regions are browser-only and have no Python equivalent here. |
| 12 | Caption tracks | implemented | `vicp/core/schemas.py:Captions`; `vicp/core/media/compositor.py:caption_image` and `frame`; `media/captions.py:CaptionTrack.active`. | The host draws caption lines over the picture with the active word highlighted (word timings from STT or a JSON asset). film.html `<track kind="captions">` elements are not imported. |
| 13 | Sound mixing | implemented | `vicp/core/media/audio.py:mix, render_timeline_track, render_video_layer_audio, duck_gain`; `vicp/core/audio_mixer.py:MixPlan`; `vicp/core/ducking.py:plan_ducking`; `vicp/core/loudness.py:loudnorm_filter`; mux in `media/render.py:render`. | Voice/music/SFX buses, per-track volume, fades, effects, loop, video-clip sound with speed, and ducking of music under the voice; the final mux is loudness-normalised. Volume automation points are not mixed (see #46). |
| 14 | Compound clips | implemented | `vicp/core/compound.py:NestedLayer, map_time, flatten, validate, to_dict`. MCP: `parity_compound_flatten`; web: `/api/editors/compound/flatten`. | A Timeline nests at `at_f`/`duration_f`/`speed` and flattens with re-timed keyframes/enter/exit and namespaced ids. `flatten` expands layers only: inner transitions, audio and captions stay in the nested film (documented in the module). |
| 15 | Render (film→MP4) | implemented | `vicp/core/media/render.py:render, render_video, render_segment, split, RenderSpec.motion_blur_samples, RenderSpec.supersample, render_frame, _scaled, _downscale`; `vicp/core/service.py:Service.render`; MCP: `render`. | Renders a vicp Timeline (not film.html pages) with parallel segment workers, GPU encoder selection, -14 LUFS mux and frame ranges, and now accumulates sub-frame motion-blur samples and supersamples before a LANCZOS downscale. |
| 16 | Render resume/ranges | implemented | Ranges: `RenderSpec.start_f/end_f`, MCP `render(start_f, end_f)`, `vicp/core/render_queue.py:RenderTask`; resume: `RenderSpec.resume` and the completed-segment reuse in `render_video` (`_complete`, progress counters); cancel: `vicp/core/jobs.py:JobManager.cancel` and MCP `job_cancel`. | An interrupted range render now reuses its finished segment files instead of rendering every segment from scratch. |
| 17 | Look / inspection | implemented | `Service.inspect_frame, contact_sheet, quality_check`; `vicp/core/media/qc.py:report, contact_sheet`; `vicp/core/frame_inspect.py:probe, extract_frame, contact_sheet, audio_analyze`; `vicp/core/frame_sampler.py:plan_samples`; `vicp/core/determinism.py:compare_runs, digest_frames, DeterminismReport`. MCP: `inspect_frame`, `contact_sheet`, `quality_check`, `determinism_compare`. | Single frame, whole-film contact sheet, loudness vs target, black/freeze/flash and pacing checks exist, and two renders of the same range can now be compared frame by frame. |
| 18 | Determinism rule | implemented | `vicp/core/media/compositor.py:Compositor.frame` (a pure function of the frame index), `media/render.py:split/render_segment` (the range is partitioned by frame index), seeded effects (`media/fx.py:film_grain`, particles `seed`, `vicp/core/ink_theater.py` LCG). | The same `t` (frame index) yields the same picture by construction, and parallel segments are disjoint frame ranges of one function. |
| 19 | Screening | partial | `vicp/server/web/screening_editor.py:inspect_film, point_at_region, film_timeline`; `vicp/server/web/static/screening.js`; `/api/editors/state/transport, /state/select, /state/scenes`. | Play/scrub through the transport, scene selection and a point-at-region API exist. Missing: drag stretches, a zoom strip, circle regions, and pointing from the UI (screening.js never calls `/point`). |
| 20 | Edit (Cut) | partial | `vicp/server/web/edit_editor.py:timeline_summary, timeline_trim, timeline_split, timeline_reorder, timeline_gain`; `static/edit_timeline.js`; NLE interchange `vicp/core/interchange.py:to_edl, to_fcpxml, from_edl, from_fcpxml, validate_export`; MCP: `interchange_edl`, `interchange_fcpxml`. | Trim, split and reorder work from the page (gain is an endpoint but not in the UI). Missing from the editor: speed, fades, crop, grade, subtitles and VO. EDL/FCPXML now import as library functions (tested in `tests/unit/test_interchange.py`) beside export, but no MCP tool or web route exposes the import. |
| 21 | Canvas | partial | `vicp/server/web/canvas_editor.py:validate_board`; `vicp/server/web/static/canvas_board.js` (draggable nodes, port-to-port wires, palette, autosave save/restore, clear, validation). | A working planning board with note/image/clip/voice nodes and wires, persisted to localStorage plus the autosave endpoint, with per-node versions and groups (`/api/canvas/nodes/version(s)`, `/api/canvas/groups`; process-local stores). Missing: applying board operations into a timeline, and `/api/canvas/generate` is a deterministic dry-run placeholder. |
| 22 | Color | partial | Scopes/curves: `vicp/core/color_scopes.py:histogram, waveform, vectorscope, curve_lut, apply_curve`; LUTs: `media/lut.py:load_cube`, `color_grade.py:apply_lut`; `color_match.py`; web: `/api/color/*`, `/api/editors/analysis/*`; MCP: `color_histogram`, `color_apply_curve`, `color_grade`. | Scopes, curves and LUT application exist, and preview equals export (both use the same compositor). Missing: colour wheels, and a grade editor UI (the colour page offers only LUT inspection and hex→rgba). |
| 23 | MCP server (`openfilm mcp`) | partial | `vicp/server/mcp_server.py:build_server` (FastMCP, 131 tools, streamable HTTP) served through `vicp/server/web/app.py:create_app`; `vicp/__main__.py` (serve/stdio). | The MCP server itself is fully implemented. Missing from the row: the `_confirmed` flag for spend/send (no tool reads it; `vicp/core/approval_gate.py` and `per_action_approval.py` are unused helpers) and tools are static - they are not re-listed when plugins change. |
| 24 | Actions framework | partial | `vicp/core/tool_registry.py:ToolSpec, ToolRegistry` (capabilities, fallback, support envelope, `auto_discover`); `vicp/core/db.py:Action` (audit record of tool calls). | No declarative action descriptors with JSON-Schema input or effects (read/write/spend/send), and no command/agent/MCP surfaces. `Action` is an audit row, not an action definition; `ToolRegistry` is not used by the MCP server. |
| 25 | Agent skills (SKILL.md) | partial | `vicp/core/agent_skills.py:AgentSkill, register_skill, skills_for_provider, skills_for_capability, list_all`; `vicp/core/stage_skills.py:parse_skill, render_skill, validate_skill, load_skills`; MCP prompt `explainer_video`. | Markdown stage skills parse/render/validate/load and a provider-scoped skill registry exists. Missing: `requires` dependency resolution and skills-as-plugins; neither module is wired into the MCP tools. |
| 26 | Agent pointing/refs | partial | `vicp/server/web/screening_editor.py:point_at_region` (film region under x/y). | Pointing at a film region exists as an API. There are no chat references carrying link/kind/label/facts/image and no hover/reveal/frame - vicp has no chat UI. |
| 27 | Overrides as hand edits | partial | `vicp/core/overrides.py:OverrideStore` (`set`, `get`, `remove`, `read`, `apply`); `vicp/core/film_html.py` override block functions. | Storage and merge exist, but no editor saves user tweaks there and no render path applies them; timeline edits are direct. |
| 28 | Plugin manifest (Agent Plugin 1.0 + openfilm ns) | partial | `vicp/core/plugin_manifest.py:PluginManifest, parse_manifest, validate_manifest, discover, discover_entries, load_entry` (scans `*/plugin.json`); `vicp/core/plugins/__init__.py:load_plugin`; MCP: `plugin_discover`; web: `/api/editors/plugins/discover`, `/plugins/list`, `/plugins/detail` and the `/ui/plugins` page. | The manifest parses name/version/kind/entry/capabilities/description plus requires, workbenches, services and connectors, and `load_entry` can load a plugin entry (sandboxed) - used only by the test-only `PluginRegistry`. Missing: blocks, opens, shares, permissions and actions; `load_plugin` is still unused. |
| 29 | Plugin workbenches | partial | `vicp/core/plugin_runtime.py::PluginRegistry` (`load`/`get`/`list`) registers the workbench entries a manifest declares, loading each plugin entry through `plugin_manifest.load_entry` (sandboxed by default). | Missing: a host surface - nothing in `vicp/server/web/` mounts or renders plugin workbenches or blocks, and the registry is used only by `tests/unit/test_plugin_runtime.py`. |
| 30 | Plugin services | partial | `vicp/core/plugin_runtime.py::PluginRegistry` registers service descriptors (`PluginManifest.services`) and their loaded entries. | Missing: keys, models and a door proxy, and any server route that uses the registry - generation stays built in. |
| 31 | Connectors (mcp.json) | partial | `vicp/core/plugin_runtime.py::PluginRegistry` registers connector entries (`PluginManifest.connectors`) and loads them with the plugin entry. | Missing: an MCP client/connector configuration - vicp is still an MCP server only (`mcp_server.build_server`) and the registry is test-only. |
| 32 | Community (plugins/assets/skills/examples) | missing | Nothing in `vicp/core/` or `vicp/server/`. | No sharing, review or install surface. |
| 33 | Version history / 3-way merge | implemented | `vicp/core/version_history.py:VersionStore` (`snapshot`, `list_versions`, `restore`), `merge3`, `restore_version`; `version_diff.py:diff_versions, diff_content, summarize`; `autosave.py:Autosaver`; `checkpoint.py:CheckpointStore`. MCP: `version_diff`, `autosave_snapshot`; web: `/api/editors/versions/diff`, `/versions/list`, `/versions/restore`, `/versions/merge` and the Screening page's `_version_history.html` panel. | Snapshots, restore, diff, 3-way merge and a version list/restore UI now exist. |
| 34 | Project folder model | implemented | `vicp/core/db.py:Store` (SQLite project state), `assets.py:AssetStore` (SHA-256 content-addressed blobs), `uploads.py`, `media_dir.py:MediaDirectory`, `service.py:resolve_import_path` (import roots), `server/web/backlot.py:board_endpoint` (scans a folder for film.html/storyboard.json). | Equivalent capability with a different representation: DB + content-addressed blobs instead of a `film.html` folder; media is copied into the CAS (not linked); server-side paths are confined to `VICP_IMPORT_ROOTS`. |
| 35 | Links (`#clip-id`, `#t=`, `#xywh=`) | partial | `vicp/core/film/fragments.py:parse_fragment`. | Only `#t=` and `#track=` are parsed. No `#clip-id` or `#xywh=` link form, and no uniform link scheme across assets and previews. |
| 36 | Media library (`openfilm get`) | partial | `Service.import_asset, upload`; `vicp/core/catalog.py:catalog`; `stock_sources.py:STOCK_SOURCES` (17 archives); `stock_search.py:plan_search`; `stock_fetch.py:nasa_search, wikimedia_search, download`. MCP: `stock_search_live`, `stock_download`. | Own media plus metadata of 17 free archives, with live NASA/Wikimedia search and download. Missing: connected services and a sticker/music asset library (SFX are synthesised, `media/audio.py:SFX`). |
| 37 | Media facts (ffprobe) | implemented | `vicp/core/media/ffmpeg.py:probe, has_audio` (cached by size+mtime); `frame_inspect.py:probe`; `media_profiles.py`. MCP: `media_profile_list`, `media_profile_inspect`. | Duration, dimensions, streams and audio presence from ffprobe. |
| 38 | Text-to-speech / voices | implemented | `vicp/core/engines/speech.py:synthesize` (coqui TTS), `vicp/core/voices.py`, `Service.tts, voice_enroll, voice_list, voice_delete`. MCP: `tts`, `voice_enroll`, `voice_list`, `voice_delete`. | Multi-lingual/multi-speaker synthesis with voice cloning from a sample. |
| 39 | Speech-to-text | implemented | `vicp/core/engines/speech.py:transcribe` (faster-whisper, `word_timestamps=True`, VAD), `Service.stt`. MCP: `stt`. | Word-level timings feed the captions layer (#12). |
| 40 | Background removal / matting | implemented | `vicp/core/enhance/__init__.py:MattingQuality, plan_matting, remove_background` (FAST u2netp / HIGH u2net + 1 px feather / ULTRA isnet + edge refinement, with a model fallback chain); `enhance/onnx_runner.py:ENHANCE_MODELS` (u2netp, u2net, isnet); `vicp/core/media/fx.py:chroma_key`; `vicp/core/chroma_key.py:KeyPlan` (threshold/softness/despill). MCP: `enhance_remove_bg`. | Cutout modes and alpha edge treatment now exist; the MCP/web callers use the default HIGH - the mode is a library argument. |
| 41 | Face beauty retouch | partial | `vicp/core/beauty.py:BeautyPlan, plan, ffmpeg_filter`; `face_enhance.py:FaceEnhancePlan`; `enhance/__init__.py:restore_face` (ONNX gfpgan, unsharp fallback); `face_tracking.py:track_faces`. MCP: `beauty_filter`, `enhance_restore_face`, `face_tracks`. | Smoothing/sharpen/brightness/warmth and face restoration exist. Missing: face-landmark-driven features (slim, eye/lip shaping) and per-feature beauty params. |
| 42 | Color transforms (.ctf/.clf/.cube) | implemented | `vicp/core/media/lut.py:detect_format, load_cube, load_ctf, load_clf, load_lut, apply_cube`; `vicp/core/color_grade.py:apply_lut`. | All three formats are parsed (XML LUT1D/LUT3D nodes for `.ctf`/`.clf`), with a non-`.cube` LUT converted to a temporary `.cube` for ffmpeg's `lut3d`. |
| 43 | Color scopes/wheels/curves | partial | `vicp/core/color_scopes.py:histogram, waveform, vectorscope, curve_lut, apply_curve`. | Scopes and curves are implemented (with web/MCP endpoints). Colour wheels and a grade editor UI are missing. |
| 44 | Canvas board | partial | `vicp/server/web/static/canvas_board.js`; `vicp/server/web/canvas_editor.py:validate_board`; autosave endpoints. | Nodes (note/image/clip/voice), port wires, palette, clear, validation and persistence exist, plus per-node versions, groups and a dry-run generate endpoint. Missing: applying ops into a timeline or a real generation. |
| 45 | Canvas generate | partial | `vicp/core/providers/adapters.py` (ProviderSpec descriptors), `providers/selector.py:select_provider`, `atlas_gateway.py:Gateway, find_route, routes_for, cheapest`. MCP: `select_provider`, `score_provider`, `provider_contracts`; generation tools `tts`, `sfx`, `blender_render`. | Provider selection/scoring and descriptors exist, but no image or video generation is implemented in vicp (`adapters.py`: "real HTTP calls live in engines"); the canvas now calls `/api/canvas/generate`, which returns a deterministic dry-run placeholder instead of rendering. |
| 46 | Overrides volume automation | implemented | `vicp/core/volume.py:VolumePoint, gain_at, gain_curve`; `vicp/core/schemas.py:Layer.volume_points`; `vicp/core/media/audio.py:_layer_gain` (applied in `render_video_layer_audio`); `vicp/core/audio_mixer.py:Track.volume_points` (applied in `render_numpy` and as an ffmpeg volume expression). | Volume-point curves are now evaluated into the audio mix in both the numpy mixer and the ffmpeg plan. |
| 47 | Clip fades | implemented | Picture: `schemas.Motion` type `fade` → `media/compositor.py:apply_motion`; sound: `schemas.AudioTrack.fade_in_s/fade_out_s` → `media/audio.py:fade, render_timeline_track`. | Fades exist for picture (as enter/exit motion) and per audio track. |
| 48 | Reverse playback | implemented | Picture: `vicp/core/schemas.py:VideoSource.reverse`; `vicp/core/media/compositor.py:_source_time` (reverse branch) with `vicp/core/video_spec.py:reversed_source_frames`. Sound: `vicp/core/media/audio.py:render_video_layer_audio` reverses the decoded samples, and the `reverse` audio effect exists. Model: `playback.ClipTransform.reverse`; film: `Clip.reverse` parsed and mapped by `film_html._clip_source`. | Reverse playback now works for picture and the layer's own sound; the film import carries the flag into `VideoSource`. |
| 49 | Disabled clips | implemented | `vicp/core/schemas.py:Layer.enabled`; `vicp/core/media/compositor.py:Compositor.frame` skips disabled layers while keeping their timing; `vicp/core/media/audio.py:mix` skips their sound. | A disabled layer keeps its timing but is neither drawn nor mixed. |
| 50 | Speed 0.1-100 | partial | `schemas.VideoSource.speed` (gt 0, le 16) applied in `media/compositor.py:_video_frame` and `media/audio.py:render_video_layer_audio`; `media/audio.py:Speed` effect (0.25-4, pitch follows); `playback.ClipTransform.speed` (0.1..100 comment) + atempo chain (unwired). | Speed works on video and its sound up to 16x; the audio resample changes pitch (not pitch-preserving); the full 0.1-100 range exists only in the unwired playback model. |

## Summary

Counts over the 50 rows:

| Status | Count | Rows |
|---|---|---|
| implemented | 22 | 3, 4, 8, 11, 12, 13, 14, 15, 16, 17, 18, 33, 34, 37, 38, 39, 40, 42, 46, 47, 48, 49 |
| partial | 27 | 1, 2, 5, 6, 7, 9, 10, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 35, 36, 41, 43, 44, 45, 50 |
| out-of-scope | 0 | - |
| missing | 1 | 32 |

Nothing is fully out of scope: the only Chromium-only runtime (executing film pages) is already covered on the host side
by `frame_protocol.py`, and the rest has a Python or web substitute.

Recurring pattern behind most partials: the data models and pure planners exist (film parser, `playback`, `overrides`,
`plugin_manifest`, `providers`), but they are not wired into the renderer, the mix or the editors -
`playback.py`, `agent_skills.py`, `stage_skills.py`, `tool_registry.py` and `plugins.load_plugin` are
called only from tests (or not at all).

## Next batch candidates

Partial/missing rows ordered by the matrix priority and, within a priority, by impact. The first items are the ones
that close P0 gaps or make already-written models actually reach the renderer.

**P0**

1. **#23 MCP server** - add the `_confirmed` gate for spend/send tools (the `approval_gate.py`/`per_action_approval.py`
   helpers already exist) so a paid or sending action cannot run unconfirmed.
2. **#4 Media fragments** - carry the fragment's `end` into the video decode (an out point beside `VideoSource.start_s`)
   so `#t=in,out` trims instead of only shortening the parsed duration.
3. **#17 Look / inspection** - add an automated determinism check (render the same range twice, compare per-frame
   hashes) to the QC report.
4. **#15 Render** - optional motion-blur sampling (accumulate N sub-frame samples per frame) and device-pixel-ratio
   supersampling; the parallel/encoder/loudness core is done.

**P1**

5. **#16 Render resume/ranges** - reuse completed segment files from an interrupted job (the segments are already
   separate files with progress counters).
6. **#1 Film container** - a real Film→Timeline import (read `data-at`/`data-end`, per-clip CSS box, `<track>` captions,
   and the overrides block), and expose `timeline_to_film_html` as an MCP tool.
7. **#10 Overrides** - apply stored overrides on top of a Timeline before rendering (text, style, transform, fade,
   volume points, lock, split), so hand edits survive regeneration.
8. **#5 Clip transforms** - wire `playback.ClipTransform` into the renderer (reverse picture, muted, disabled) or fold
   the fields into `schemas`.
9. **#8 / #42 Color** - parse `.ctf`/`.clf` in `media/lut.py` and handle HDR (HLG/PQ) input before the SDR LUT chain.
10. **#50 Speed** - widen `VideoSource.speed` to the 0.1-100 range with a pitch-preserving audio path (atempo chain)
    instead of the current resample.
11. **#46 Volume automation** - evaluate `VolumePoint` curves into the audio mix.
12. **#20 Edit** - add gain, speed and fade controls to `edit_timeline.js`, and an FCPXML/EDL import beside the export.
13. **#2 frame(t) protocol** - keep as is; the page-execution half is browser-only.

**P2**

14. **#49 Disabled clips** - an `enabled` flag on `Layer` honoured by `Compositor.frame` and `audio.mix`.
15. **#48 Reverse** - reverse the picture source in the compositor (the audio reverse already exists).
16. **#40 / #41 Matting and beauty** - cutout quality modes and face-landmark-driven beauty parameters.
17. **#28 Plugin manifest** - extend the manifest to the full Agent Plugin 1.0 keys and load `entry` through a sandboxed
    loader; then #29 workbenches, #30 services and #31 connectors.
18. **#33 Version history** - a 3-way merge handler and a version list/restore UI on top of `VersionStore`.
19. **#44 / #45 Canvas** - node versions/groups and a generate action that routes to a real engine.
20. **#7 3D CSS** - read the `--fx-*` custom properties and add tilt to `Transform` so `from_layer` can emit real 3D.
