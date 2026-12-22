# Feature parity matrix

Feature-by-feature comparison of the upstream projects researched for vicp.
Status values: **cloned** (working code + tests), **partial** (representative
subset, documented), **out of scope** (different runtime/format, with evidence).
Line numbers are indicative; module paths are the stable reference.

## openfilm (github.com/openfilm/openfilm)

| Upstream feature | vicp implementation | Status | Evidence |
| --- | --- | --- | --- |
| Film document format | `vicp/core/film/` (parser, writer, convert) | cloned | `film/convert.py` `film_to_timeline`, `film/writer.py` `timeline_to_film` (wrapped by `service.py`) |
| Film ↔ timeline conversion with overrides | `film/convert.py` + `service.film_*` tools + `core/overrides.py` | cloned | MCP `film_parse`, `film_convert`, `film_export`; `film_convert` with a session applies its stored overrides (`override_set`/`override_list`/`override_remove`) on top of the generated timeline without modifying source |
| Compound / nested clips | `core/precompose.py` + `Service._render_timeline` inlining | cloned | `expand_compound` with static parent-transform composition into children (position/scale/rotation/opacity incl. keyframes), parent-effect propagation, and parent-animation baking where children carry no keyframes; compositor rejects unexpanded compounds |
| Disabled clips as gaps | `export_nle.py`, compositor layer enable check | cloned | `_gap()` in `export_nle.py` |
| Reverse / range clips | `ffmpeg_tools.py` + schema sources | cloned | ffmpeg video/audio reverse tools |
| Approval gates | `core/approval_gate.py` + `core/pipelines/checkpoint.py`, `runner.py` | cloned | checkpoint approval gate driven by the pipeline runner, plus the dashboard endpoint (`server/web/backlot.py`); there are no `approve_*` MCP tools |
| Provider selection/cost | `core/providers/` (selector, adapters, HTTP) + `core/provider_contracts.py` | cloned | 7-dim scoring + `fal_submit_payload`, `elevenlabs_tts_payload` |
| Host-clock pinning / community sharing | no local contract in a headless server | out of scope | Web/social service, not a render feature |
| NLE interchange | `core/export_nle.py` + `core/import_nle.py` (OTIO ↔ FCP7 XML / OTIO JSON) | cloned | `timeline_to_otio`, `export_fcp7_xml`, `export_otio_json`; Resolve imports both. The reverse mapping (`otio_to_timeline`, `import_otio_json`, MCP `nle_import`) restores media/generator sources, audio tracks, sections and transitions |
| OTIO `.drt` (binary Resolve) | none for the binary format | out of scope | OTIO has no `.drt` adapter and no public code parses it (searched GitHub code: zero results for its XML internals); the ecosystem only *writes* it through a vendored undocumented writer. FCP7 XML and OTIO JSON (`.otio`, lossless metadata, now also imported by `nle_import`) cover the Resolve interchange in Python |

## OpenMontage (github.com/OpenMontageInc/OpenMontage)

| Upstream feature | vicp implementation | Status | Evidence |
| --- | --- | --- | --- |
| Document/decision/cost/event persistence | `core/db.py` generic documents + `audit/` + `core/decision_log.py` | cloned | Session-scoped Canvas/Color/Finish/Corpus editors (all four with dashboard pages); decisions recorded/listed via MCP `decision_record`/`decision_list` |
| Version history (project folders) | `core/version_history.py` + `Service.version_*` | cloned | snapshot/list/restore of a session's timelines and documents via MCP `version_snapshot`/`version_list`/`version_restore` (stored under `data/versions/<session>`) |
| Export bundles | `core/export_bundle.py` + `Service.bundle_export` | cloned | collect a session's assets (all or named) into a confined bundle folder with a manifest via MCP `bundle_export` |
| Canonical artifacts | `core/artifacts.py` + `Service.artifact_*` | cloned | 20 typed pipeline-stage artifacts validated structurally via MCP `artifact_validate`/`artifact_types` |
| Analysis helpers | `core/analysis_tools.py` + `Service.analysis_*` | cloned | transcript statistics and frame-sampling plans via MCP `analysis_transcript_stats`/`analysis_frame_plan` |
| Composition validator | `core/composition_validator.py` + `Service.composition_validate` | cloned | pre-render validation of HyperFrames-style composition dicts (dimensions, layer spans, audio gain) via MCP `composition_validate` |
| Board run simulation | `core/backlot_sim.py` + `Service.backlot_simulate` | cloned | deterministic demo production run (per-stage cost/duration and totals) via MCP `backlot_simulate` |
| Tool contract checks | `core/contract_tests.py` + `Service.contract_check` | cloned | validates tool descriptions against the BaseTool contract (name, execute, schemas, dependencies) via MCP `contract_check` |
| Source media review | `core/source_media.py` + `Service.source_media_*` | cloned | confined asset probe (duration, size, format, streams, display size) plus planning notes via MCP `source_media_probe`/`source_media_implications` |
| Video analysis brief | `core/video_analysis_brief.py` + `Service.video_analysis_brief` | cloned | structured reference-video analysis (probed facts, transcript/pacing/scenes scaffold) for confined session assets via MCP `video_analysis_brief` |
| Board event log | `core/events.py` + `Service.event_*` | cloned | per-session append-only event log (kind + payload + timestamp) with time filtering via MCP `event_emit`/`event_list` |
| Storyboard approval gates | `core/storyboard_gate.py` + `Service.storyboard_gate_*` | cloned | JSON-backed per-session gate store (contact sheet, takes, prompts, costs, scores) with `storyboard_gate_append`/`list`/`approve`/`reject`/`delete` via MCP |
| Paste-a-video planning | `core/paste_video.py` + `Service.paste_video_*` | cloned | reference analysis to differentiated concepts (keeps/changes/look/cost, deterministic scaffold without an LLM key) via MCP `paste_video_plan`/`paste_video_cost` |
| Backlot living storyboard | `server/web/backlot.py` + SSE + replay scrubber | cloned | `board_endpoint`, `stream_endpoint`, `replay_endpoint` |
| Motion-graphics templates | `core/graphics.py` 9 builders | cloned | `template_layers`, MCP `graphics_template` (`shot_recipe_apply` composes layers through `core/shot_compose.py`, not this module) |
| Shot recipe cards | `core/shot_recipes.py` 124 recipes + `core/shot_compose.py` staged compositions + `core/shot_sequence.py` full-film arcs | partial | `shot_recipe_apply` builds a staged timeline with per-category props and a title animation matched to each recipe's prose idiom; `shot_sequence_apply` arranges shots along a named energy arc (promo/launch/explainer/social), with a per-slot recipe override and a configurable per-seam transition. The TS/Remotion demo compositions themselves are not ported. |
| Pipeline manifests | `core/pipeline_defs/` 16 YAMLs | cloned | `pipeline_manifest_path`, wheel packaging verified |
| Cached batch processing | `core/batch.py` | cloned | MCP `batch_process` |
| Plugin loader + dependency order | `core/plugins/loader.py` | cloned | `discover_plugins`, `order_plugins`, entry confinement |
| Delivery promise / platform checks | `core/delivery_promise.py` | cloned | compose gate + MCP delivery tools |
| Provider HTTP payloads | `core/providers/http_adapters.py` | cloned | fal submit/status/result, ElevenLabs/OpenAI TTS bodies, OpenAI-compatible chat, HeyGen v3 avatar submit/status |
| Live Blender socket bridge | `core/engines/blender_socket.py` | cloned | 4 MCP `blender_bridge_*` tools |
| Image enhancement backends | `core/enhance/tools.py` + `enhance` extra | cloned | rembg / Real-ESRGAN / GFPGAN branches wired with lazy imports + declared extra; model weights downloaded at runtime (standard for these tools) |
| Clip Factory pipeline | `core/pipelines/handlers.py` `clip_*` stages | cloned | ingest/rank/cut/caption/compose over one long source (`clip_factory.yaml`) |
| Documentary Montage pipeline | `handlers.py` `documentary_montage_*` | partial | the corpus stage counts files (or lists source names) rather than searching the CLIP index, and the grade stage is a scaffold (`documentary_montage.yaml`); `corpus/search.py` exists but the pipeline does not call it |
| Podcast Repurpose pipeline | `handlers.py` `podcast_*` stages | partial | the transcribe stage is loudness/silence analysis (no speech-to-text) and the audiogram stage returns a scaffold plan (`podcast.yaml`) |
| Screen Demo pipeline | `handlers.py` `screen_demo_*` stages | partial | the capture stage does not capture a screen and the zoom stage is a plan (no pixels are zoomed); cut/captions/compose run (`screen_demo.yaml`) |
| Character animation (Python half) | `core/character.py` + `handlers.py` `character_animation_*` | partial | JSON rig/pose/action data-model bundles (the pipeline stages emit scaffold plans); the GSAP/HyperFrames rendering half is Node and excluded |
| Localization & Dub pipeline | `handlers.py` `localization_*` stages + `engines/translate.py` | partial | transcribe/TTS/lipsync/compose run; translation uses caller-supplied translations or the optional Argos MT engine (`translate` extra, pair downloaded on first use), else an honest block |
| Avatar Spokesperson pipeline | `core/avatar.py` bundles + `core/avatar_render.py` + `core/engines/avatar.py` + HeyGen v3 payload helpers | cloned | bundles plus HeyGen payload helpers; local talking-head rendering with the builtin `lipsync-2d` engine (audio-envelope mouth warp, muxed with the voice track) via MCP `avatar_render` and the editor route `POST /api/editors/avatar/render`, and a backend registry (`avatar_engines`) reporting SadTalker/MuseTalk/Wav2Lip as available only when installed; an installed ML backend plugs in by exposing `render_talking_head(image, audio, out)` (it owns its weights and inference - they remain clone+conda research stacks and Wav2Lip is non-commercial) |
| Reference-driven creation | `core/reference/analysis.py` | partial | wired measurements: probe facts, scene pacing (existing detector), keyframe palette/luma via ffmpeg+Pillow, speech pace from caller-supplied STT words; concepts grounded in those facts via an optional env-configured OpenAI-compatible LLM (`OPENAI_API_KEY`, `VICP_LLM_BASE_URL/MODEL`) with validated parsing and deterministic-scaffold fallback |
| Live web research stage | `handlers.py` `research_handler` + `core/web_research.py` | partial | stock search + source probe, plus live web hits when a SearXNG base URL is configured (`cp.data['searxng_url']`, SSRF-validated fetch, optional `web_engines` selection), plus dedicated YouTube/Reddit/Hacker News passes (`cp.data['web_sources']`) against fixed upstream endpoints through the same SSRF-validated fetch, each parsed from that site's own public response |
| Budget controls | `core/budget/governance.py` + `cost_tracker.py` | cloned | estimate/reserve/reconcile with observe/warn/cap modes and a $0.50 approval threshold |
| Slideshow risk scoring | `core/qc/slideshow.py` | cloned | six-dimension analysis wired into scene planning |
| Post-render self-review gate | `core/self_review.py` | cloned | ffprobe/frame/audio/subtitle/delivery-promise checks after render |
| Style playbooks | `core/style_playbooks.py` + `core/playbooks/*.yaml` | cloned | loader plus the three shipped playbooks (Clean Professional / Flat Motion Graphics / Minimalist Diagram), bundled in the wheel; library-level API (`load_bundled`/`bundled_playbooks`) |
| Stock/archive live fetchers | `core/stock_fetch.py` | cloned | NASA, Wikimedia, Archive.org, OpenVerse (keyless) and Pexels/Pixabay/Unsplash (API key from env, no call without one) all fetch live through the SSRF-validated opener |
| Piper local TTS | `core/engines/piper.py` + `piper:` voices in `ModelManager` | cloned | optional `piper` extra (piper-tts, ONNX voices downloaded keyless from rhasspy/piper-voices); `Service.tts` routes `piper:` models there, per-sentence timings reuse the coqui joiner; fixed voices (no cloning) |

## fframes (github.com/dmtrKovalenko/fframes)

| Upstream feature | vicp implementation | Status | Evidence |
| --- | --- | --- | --- |
| Frame-based integer timeline at fixed fps | `core/schemas.py::Timeline` | cloned | all durations are integer frames |
| SVG/scene composition | `core/media/skia_canvas.py` + compositor | cloned | optional skia backend, Pillow fallback |
| Springs / easings / timeline interpolation | `core/media/easing.py`, `compositor.apply_motion` | cloned | 23 eases, parametric motion |
| Camera moves (`MovingCameraScene`) | `Timeline.camera` (zoom/pan + keyframes) in the compositor | cloned | `camera_at` interpolation, crop-and-rescale |
| Looping animations (`animate_loop`) | `Layer.loop_f` in the compositor | cloned | keyframes + mobject animation repeat every N frames |
| Scene overlap (`Overlap::Previous`) | `CompoundSource.overlap_f` in `precompose` | cloned | nested content starts earlier, window extends, cross-fade keyframe |
| Scene audio (`Scene::audio`) | nested `AudioTrack`s inlined by `precompose` | cloned | tracks shift with the compound offset (incl. overlap), clamped at 0 |
| Scene splitting and multi-scene timeline | `core/precompose.py`, `core/media/render.py` | cloned | segment renders, compound inlining |
| Real-time preview / frame inspection | MCP `preview_frame`, `inspect_frame`, `contact_sheet` | cloned | image-producing tools |
| Audio map / loudness checks | `core/media/audio.py`, `core/audio_analysis.py` | cloned | `audio_analyze`, librosa summary |
| Durations (`FromAudio`/`FromVideo`/`Auto`) | `Service.media_probe`, `Service.timeline_fit`, `Timeline.content_end_f` | cloned | MCP `media_probe`, `timeline_fit` |
| GPU shaders (Skia backend) | `ShaderSource` + `SkiaCanvas.draw_shader` | cloned (generative) | SkSL full-frame shader with uniforms + time; flat-colour fallback without Skia |
| Render/encode via ffmpeg | `core/media/render.py`, `ffmpeg.py` | cloned | parallel segment rendering |
| 3D scenes (perspective, SVG in 3D) | `perspective` layer effect (`fx.py`) + compositor depth ordering/shared-VP path | partial | Flat-plane 3D tilts (`rotate_x`/`rotate_y`, focal, animated `swing`/`swing_x`, layer-local vanishing point) via a Pillow perspective homography, fitted to the layer box; centre `depth`/`depth_swing` reorders overlapping planes per frame; `frame_vp` projects quads about a shared frame vanishing point at composite time, and `depth_test` intersects those planes per-pixel via a depth buffer. PathSource layers under `frame_vp` project their vector points directly (sharp at any tilt; raster fallback for reveal/blend/depth-tested cases). Compound parents with `frame_vp` perspectives carry children rigidly (group centres stamped at expansion, centres+corners rotated as one group, composing over nested compound levels). `Box3dSource`/`Sphere3dSource`/`Cylinder3dSource` add flat-shaded 3D primitives (projected faces, painter-sorted, back-face culled) that re-render at their composed orientation inside tilted groups. `Scene3dSource` adds multi-object scene graphs: per-node position/rotation/scale, parent transform inheritance, one perspective camera, and a single face-level painter sort across all objects (an object crossing the viewer is culled). Free-form mesh editing and skeletal rigs are not ported. |
| Native preview window / web editor | MCP `preview_frame`, `inspect_frame`, `contact_sheet` | partial | A real-time painted preview window and the NodeJS editor are desktop/web UI; the MCP tools inspect frames and contact sheets instead. |
| Rust/Skia GPU renderer | Python skia-python backend | partial | same visual result; different implementation language by design (Python-only objective) |

## Similar tools

| Tool | vicp equivalent | Status | Evidence / reason |
| --- | --- | --- | --- |
| video-shotcraft | shot recipe catalogue + staged composition builder + sequence arcs | partial | 124 recipes, `compose_shot`, `compose_sequence` (promo-energy-arc), MCP `shot_recipe_*`/`shot_sequence_apply`; Remotion's TS compositions are excluded by the Python-only objective, but a Remotion-style JSON composition (fps, size, sequences with text/image/video/audio elements) imports via MCP `remotion_import` |
| librosa | `core/audio_analysis.py` | cloned | tempo, beats, onsets, chroma, mel, MFCC, pitch, HPSS, segmentation |
| Manim | `core/math_text.py` + `MathSource` + `core/mobject.py` (28 animation kinds incl. FadeIn/Write/GrowFromCenter/Transform/Flash/Wiggle, plus AnimationGroup/LaggedStart/Succession via `group`+`lag`+`group_mode`) + `core/plot.py` (`PlotSource`, Axes.plot with axis labels, a NumberPlane unit grid, coordinate markers, a bare-Axes ComplexPlane mode, TangentLine) + `NumberSource` (DecimalNumber, eased) + `TableSource` (Table/Matrix) + `NumberLineSource` (NumberLine) + `AngleSource` (Angle/RightAngle) + `SvgSource` (SVGMobject via Skia) + `CodeSource` (Code, Pygments highlighting) + `TextSource.highlight` (t2c word-colour map) + `TextSource.bullets` (BulletedList) + `TextSource.runs` (MarkupText colour spans) + tick-labelled plot axes + `brace`/`arc` (start/sweep)/`polygon`/`grid`/`cross`/`annulus`/`sector`/`polar_grid`/`elbow`/`polygram`/`polyline`/`double_arrow` shapes (Brace/Arc/RegularPolygon/NumberPlane/Cross/Annulus/Sector/PolarPlane/Elbow/RegularPolygram/Polyline/DoubleArrow) + `dash` outline strokes (DashedLine/DashedVMobject) + `ChartSource` (BarChart vertical/horizontal/pie, animated change_bar_values) + `GraphSource` (Graph/DiGraph) + `PathSource` (VMobject from SVG path data) + SpiralIn/ShrinkToCenter/FocusOn/Unwrite/SpinIn/DrawBorderThenFill/Blink/Broadcast/GrowFromPoint/FadeTransform/FadeInFromPoint/FadeOutToPoint/ShowCreationThenFadeOut/ShowPartial animations + `core/scene.py` play/wait/section/remove/re-add/clear sequencing (also as script steps; sections persist on the timeline) | partial | mathtext expressions, core mobject animations/groups, function plots, animated numbers, tables and code blocks; the imperative engine is ported in plain-data form: immediate mobject mutations (`Scene.mutate`/`set_source`, also script steps), per-frame source factories (`Scene.always_redraw`/`stop_redraw`, coalesced into layers), tracker-driven plot redraws, Scene idle motion, callable updaters baked to keyframes, and pure/stamped shared ValueTrackers |
| pixelfx | `core/pixel_fx.py` + `PixelFxSource` | cloned | 5 procedural effects, cached per frame |
| ffmpeg-skill | `core/media/ffmpeg_tools.py` | cloned | 6 clusters of native ffmpeg tools |
| Seekable copies (openfilm) | `make_proxy(gop=1)` | cloned | all-intra re-encode for fast seeking |
| Render resume (openfilm) | signature-checked segment reuse in `media/render.render_video` | cloned | identical spec+range skips finished segments |
| mcp-for-blender | `core/engines/blender_socket.py` | cloned | JSON-lines client; interactive Blender required (helper only) |
| react-three-rapier | `core/physics3d.py` + `Scene3dNode.physics` | partial | Closed-form bouncing (gravity, floor, restitution) per frame, plus an opt-in multi-body solver (`collide`) with sphere and AABB separation, restitution impulses, impact events, springs, damping, sensors, floor friction and a torque-driven angular response on all three axes with per-shape diagonal inertia (a simplified impulse model, not a contact-manifold solver); colliders are spheres and AABBs (the web engine's full solver) |
| playwright / browser skills | not applicable | out of scope | vicp is a headless render server; no browser-driven UI tests in scope |

## Verification

- Tool surface: `mcp_server.build_server` registers 159 tools; asserted in `tests/unit/test_mcp_server.py`.
- Quality gates: ruff/format, mypy strict, vulture, deptry, import-linter (5 contracts), pytest 100% line+branch.
- Package: `dist/` wheels+sdist through the current release, clean-venv install smoke-tested each bump.

## Additional shipped surface without a row

These exist and are tested but are not separate rows above: the `analysis`,
`animated_explainer`, `animation`, `cinematic`, `hybrid`, `polish` and
`talking_head` pipelines (7 of the 16 YAMLs in `core/pipeline_defs/`); the
screening and edit web editors; `LottieSource`, `VisualizerSource`, draft/range
renders, the onion sheet and one-frame-pop detection; pySBD sentence
segmentation and PySceneDetect; colour grading/scopes/LUTs, media profiles, GPU
detection, the audio mixer/enhancer, finish tools (reframe, silence cutter,
subtitle sync, transcript, beats), local AI model management and the 17-source
stock catalogue; and the library-only
`backlot_sim`, `visual_qa`, `tool_registry`,
`contract_tests`, `compose_dispatcher` and `source_media`
modules.
