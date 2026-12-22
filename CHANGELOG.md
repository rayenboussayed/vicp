# Changelog

All notable changes to vicp are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Earlier history (through 0.5.84)
lives in the git log and the release wheels under `dist/`.

## [Unreleased]

### Changed

- The character design stage emits a validated `CharacterDesign` (id, name,
  style palette or a caller-supplied one, features) instead of a bare plan.

- The hybrid pipeline's support-visuals stage seeds a real overlay timeline
  (source layer, one text label per detected scene, asset registered) instead
  of planning overlay file names.

- The character-animation pipeline builds real artifacts: the rig stage emits a
  validated biped `RigPlan` (parts, parents, pivots) and the scene stage an
  `ActionTimeline` (idle/walk/talk over the requested duration), instead of
  hardcoded plan dicts.

- The animation pipeline's storyboard stage builds its shot list from the
  research hits (title, one kinetic-text shot per hit, outro) instead of a
  fixed template.

- Cinematic pipeline concept/storyboard stages derive real content: concepts
  come from the deterministic `propose_concepts` scaffold (or the configured
  LLM; a caller-supplied concept wins) and the storyboard shot list is built
  from the concept's beats with per-shot durations.

- The documentary and talking-head grade stages apply a real `color_grade`
  effect (named look or explicit `grade_*` overrides) to every layer of a
  seeded timeline instead of only planning it; malformed layers are skipped.

- Multi-point contact manifolds: box face contacts are clipped into up to
  four contact points (Sutherland-Hodgman), each solved with its own
  accumulated impulse; positional correction runs once per pair on the
  deepest point. Warm starting is now opt-in because the slot-matched cache
  was measured neutral-to-worse with manifolds.

- The SAT contact point for face contacts is the other body's centre clamped
  onto the reference face (instead of the midpoint between centres), so
  edge-overlaps no longer inject torque; the now-unused support helper is gone.

- The 3D collider is one SAT path: box-box and mixed sphere/box pairs share
  the oriented-box test (a sphere is a box with equal extents), the support
  point uses face centres for face contacts, and the redundant AABB branch is
  gone.

- The 3D solver's box colliders follow their orientation: the world-axis AABB
  is recomputed from the body's rotation (the exact bound of the oriented
  box), so a turned box collides where its rotated shape reaches.

- Warm starting keys cached impulses by contact normal direction: a pair
  that swaps sides no longer receives a stale impulse from the old normal.

- The 3D contact solver warm-starts: each step seeds contacts with the
  previous step's accumulated normal impulse (`warm_start`, on by default),
  which measurably settles stacks in fewer passes.

- The 3D contact solver accumulates impulses: each contact tracks its total
  normal/tangential impulse, clamped non-negative (and within the Coulomb
  cone), with the restitution target captured once at detection - so extra
  passes converge instead of over-bouncing.

- The 3D collision solver uses sequential impulses: contacts are detected once
  per step, separated positionally, then solved over several velocity passes
  (`solver_iterations`, default 4) with Coulomb friction at body contacts.

- Lip-sync pipeline stages render locally: given a portrait and a voice track
  (plus `project_dir`), `_lipsync_result` drives the builtin talking-head
  engine and reports the frames; a corrupt input or missing ffmpeg blocks the
  stage with the reason instead of crashing.

- Seeded pipeline timelines register their source in `asset_map`, so the
  compose stage can resolve the media (audiogram and screen-demo zoom).

- Podcast repurpose pipeline: the audiogram stage seeds a real visualizer
  timeline over the voice track (bars, aspect-derived frame size) so compose
  renders an audiogram; without a source it keeps its plan.

- Screen demo pipeline: the zoom stage turns `focus_regions` into a real
  camera-keyframed timeline over the source recording (the compose stage then
  renders the pushes); without focus regions it keeps its plan.

- Podcast repurpose pipeline: the transcribe stage accepts a caller
  transcript (`cp.data['transcript']`, e.g. produced by the stt tool) and
  feeds it through the shared transcript path, keeping its source-only audio
  analysis as the fallback.

- Documentary montage pipeline: the corpus stage indexes the local
  `corpus_dir` (`CorpusIndex`, keyword-only without the optional CLIP extra)
  and stores the index JSON, and the search stage ranks that corpus by topic
  alongside stock hits instead of the corpus being counted only.

- Dependencies: `mcp` 2.4.0 and `fastapi` 0.168.3 (`mcp>=2.4.0,<2.5`,
  `fastapi>=0.168.3,<0.169`); the MCP server/client roundtrip and the web
  suite pass on both.

### Added

- Full angular response in the 3D collision solver: contact impulses now
  produce a torque vector with per-axis inertia, so bodies gain angular
  velocity about any axis (x/y/z) and the composed orientation is rendered.

- Physics editor route: `POST /api/editors/physics/simulate` calls
  `Service.scene3d_simulate` (thin caller per D-004), with a `TestClient`
  route test.

- Remotion composition import now maps `solid` (full-frame colour) and
  `shape` elements (shape kind, size, colour, position), not just
  text/image/video/audio.

- Rotational response in the 3D collision solver: an off-centre AABB contact
  impulse now spins the bodies (`spin`/`angle` with per-shape inertia - solid
  sphere or cuboid), composed into the rendered orientation.

- Session overrides for film conversion: `override_set`, `override_list` and
  `override_remove` (MCP + Service) persist hand edits per clip/layer id, and
  `film_convert` accepts an optional `session_id` to apply them on top of the
  generated timeline (the `OverrideStore` finally has a production caller).

- Floor friction and rolling for the 3D collision solver: `Physics3d.friction`
  applies a Coulomb-capped impulse to sliding bodies and turns it into spin,
  so boxes tumble and spheres roll instead of sliding forever.

- Box colliders in the 3D collision solver: non-sphere nodes collide as
  axis-aligned boxes (least-penetration axis) while spheres keep the exact
  sphere path; mixed sphere/box pairs resolve through the AABB path.

- Sensor bodies for the 3D collision solver: `Physics3d.sensor` reports an
  overlap as an impact without applying an impulse or moving the body.

- Collision impact reporting: `scene3d_simulate` (MCP + Service) returns the
  solved body states and every sphere impact (index pair + closing speed) for a
  3D scene at a time, via `physics3d.simulate`/`box3d.simulate_scene3d`.

- Remotion import editor route: `POST /api/editors/remotion/import` calls
  `Service.remotion_import` (thin caller per D-004), with a `TestClient` route
  test.

- Linear damping for the 3D collision solver: `Physics3d.damping` decays a
  body's velocity each fixed step (air drag / viscous settle).

- Spring joints for the 3D collision solver: `Physics3d.spring_to`/`spring_k`/
  `spring_rest` pull a colliding node toward an earlier one (a one-way joint),
  resolved by `simulate_spheres` each fixed step.

- Remotion-style composition import: `remotion_import` (MCP + Service) maps a
  JSON composition (fps, size, durationInFrames, sequences with text/image/
  video/audio elements) onto a stored timeline via `core/remotion_import.py`;
  unsupported element types raise instead of being dropped.

- Bouncing-body motion for 3D scene nodes: `Scene3dNode.physics` (initial
  height, velocity, gravity, restitution, floor) evaluated in closed form per
  frame by `core/physics3d.py`; the compositor passes frame time into
  `render_scene3d`, so scenes animate without keyframes.

- OTIO import: `nle_import` (MCP + Service) maps an OTIO JSON asset back to a
  stored timeline via `core/import_nle.py` (`otio_to_timeline` restores media
  and generator sources, audio tracks, sections and transitions) - the
  inverse of `nle_export` and the Python half of Resolve interchange.

- Avatar render editor route: `POST /api/editors/avatar/render` calls
  `Service.avatar_render` (thin caller per D-004) so the dashboard can render
  talking heads, with a `TestClient` route test.

- ML avatar backend runner contract: an installed SadTalker/MuseTalk/Wav2Lip-
  compatible package plugs into `avatar_render` by exposing
  `render_talking_head(image, audio, out) -> facts`; vicp loads it lazily and
  ingests its output, so backend weights and inference stay with the backend.

- Local avatar engine: `avatar_engines` and `avatar_render` (MCP + Service).
  The builtin `lipsync-2d` engine warps a portrait's mouth from the voice
  envelope (numpy + Pillow + ffmpeg, no ML weights) and muxes the result with
  the voice track; `core/engines/avatar.py` reports the optional SadTalker/
  MuseTalk/Wav2Lip backends and refuses unknown or uninstalled requests
  instead of silently switching engines.

- Board run simulation: `backlot_simulate` (MCP + Service) generates a
  deterministic demo production run (per-stage cost and duration, totals)
  through `core/backlot_sim.py`.

- Tool contract checks: `contract_check` (MCP + Service) validates tool
  descriptions against the BaseTool contract (name, execute, input/output
  schemas, dependencies) through `core/contract_tests.py`.

- Source media review: `source_media_probe` and `source_media_implications`
  (MCP + Service) probe a confined session asset (duration, size, format,
  streams, display size) and derive planning notes from the facts through
  `core/source_media.py`.

- Video analysis brief: `video_analysis_brief` (MCP + Service) returns a
  structured analysis of a confined session asset (probed media facts) through
  `core/video_analysis_brief.py`.

- Board event log: `event_emit` and `event_list` (MCP + Service) append and
  read per-session board events (kind, payload, timestamp) with time
  filtering through `core/events.py`.

- Storyboard approval gates: `storyboard_gate_append`, `storyboard_gate_list`,
  `storyboard_gate_approve`, `storyboard_gate_reject` and `storyboard_gate_delete`
  (MCP + Service) persist per-session scene gates (contact sheet, takes, prompts,
  costs, quality scores) through `core/storyboard_gate.py`.

### Changed

- The session-file validation shared by the decision log and the gate store is
  one `Service._session_file` helper.

- Paste-a-video planning: `paste_video_plan` and `paste_video_cost` (MCP +
  Service) turn a reference analysis into differentiated concepts with a
  look, a tool path and cost estimates via `core/paste_video.py`.

### Changed

- `PasteVideoPlan` carries `target_duration_s` as a real dataclass field
  instead of an attribute smuggled through `__dict__`.

- Composition validator: `composition_validate` (MCP + Service) checks a
  HyperFrames-style composition dict (dimensions, layer spans, audio gain)
  before render via `core/composition_validator.py`.

- Analysis helpers: `analysis_transcript_stats`/`analysis_frame_plan`
  (MCP + Service) expose transcript statistics and evenly spaced frame
  sampling plans from `core/analysis_tools.py`.

- Canonical artifacts: `artifact_validate`/`artifact_types` (MCP + Service)
  validate the 20 pipeline-stage artifact types from `core/artifacts.py`.

- Export bundles: `bundle_export` (MCP + Service) collects a session's assets
  into a confined bundle folder with a manifest, backed by
  `core/export_bundle.py`; `version_history`/`export_bundle` now take
  `Sequence` file lists (no list-invariance friction for callers).

- Version history for sessions: `version_snapshot`/`version_list`/`version_restore`
  MCP tools (and Service methods) snapshot a session's timelines and documents
  under a label and restore them later, backed by `core/version_history.py`.

### Security

- Dashboard editor routes (`/api/editors/*`, the colour LUT endpoints, Backlot roots)
  confine every path argument to `VICP_IMPORT_ROOTS`; Backlot falls back to those
  roots when `VICP_BACKLOT_ROOTS` is unset, and `blender_bridge_execute` honours
  the `eval_enabled` switch like the function sandbox.

### Fixed

- 3D physics scenes longer than 10 s froze silently: the solver's step cap is
  now optional (`max_steps=None`) and the render path runs uncapped, so motion
  continues for the whole scene (cost grows with time).

- `Store.update_job` runs its per-column statements in one transaction (a reader
  can no longer see a half-updated job), with rollback on failure.
- Plot expressions: bare function names evaluate to NaN again (not `KeyError`),
  `round` ndigits is bounded (a huge negative value was a CPU/memory DoS), deep
  hostile expressions return NaN instead of raising, and unvalidated operator
  nodes raise `ValueError`.
- `multicam_cut`: the cut end follows the drift-mapped time, video is padded to
  its exact frame count, rows shorter than a frame can no longer overlap the
  next one, and drift slopes ≤ -1 are rejected.
- Web dashboard: no nested `<main>` landmarks, directly opened fragments get the
  page shell with their HTMX targets (`#main`, `#detail`, `#toast`), and the
  `HX-Request` check matches HTMX's exact value.

### Changed

- `docs/feature-parity-matrix.md` corrected against the code: film tools,
  approval gates, plugin/contracts paths, and the documentary/podcast/screen-demo/
  character/avatar rows no longer overclaim; unrowed shipped surface is listed.

### Changed

- Dashboard accessibility: a `<main>` landmark, the page shell (lang/title) for
  fragments opened directly while HTMX swaps still get raw partials, labels on
  every input and select, scoped table headers and a named icon button. All 18
  dashboard pages score 100 in Lighthouse accessibility.

### Added

- UI and security CI workflows (`unslop.yml`, `security.yml` with SARIF upload);
  every dashboard input now carries a real label (the UI detector is clean on all
  24 templates).

### Changed

- Plot expressions are evaluated by a direct interpreter over the validated AST
  instead of `eval`: no code object is ever compiled, and the power guard keeps
  its int-operand semantics.
- Job updates write each allow-listed column through its own static
  parameterized statement, and `list_jobs` uses literal queries - no SQL is
  built from a variable anywhere (the safe-anything scan is clean).

### Fixed

- `_get_text` clamps a negative size cap, so a direct caller can never turn it into
  an unbounded read (`read(-1)` on a non-seekable body).

- Path confinement for the tools that call core modules directly: MCP
  `reference_analyze`, `silence_detect`, `enhance_remove_bg`, `enhance_upscale`,
  `enhance_restore_face`, `color_histogram`, `color_apply_curve`,
  `analysis_scenes`, `analysis_audio`, `analysis_image_metrics` and
  `analysis_beats` resolve their path/output/weights arguments through
  `VICP_IMPORT_ROOTS` (`Service.confine_path`, URLs excepted for weights), and
  the Blender bridge snapshot path is confined too.
- `scene3d` objects draw the default darkened edges, honour each shape's own
  `rotate_x`/`rotate_y`, and grouped 3D re-renders fall back to the raster warp
  when the composed rotation has roll (which a primitive camera cannot express).
- Web research hardening: hostile payload shapes and truncated HTTP responses
  become structured errors instead of aborting the stage, the YouTube blob is
  decoded linearly with an iterative walk, `sources=[]` means no passes, a
  negative limit yields no hits, and per-source hits are no longer dropped when
  SearXNG is configured too.
- The scene builder no longer emits overlapping layers when a hold is removed
  and re-added at the same frame, and generated layer ids stay within the
  schema limit for long track names and multi-digit play indices.

- `multicam_cut` cuts audio and video on one cumulative frame grid: both streams
  share identical source timestamps per switch row and the edit keeps its
  intended length (audio was sample-exact while video snapped per segment).

- Grouped 3D re-rendering keeps the primitive's own orientation (it is composed
  under the layer perspective and group turns instead of being replaced), and
  now covers `scene3d` layers too: a rigid group turn orbits the scene camera
  rather than warping the finished raster.

### Added

- Per-source web research passes: `site_research` queries YouTube, Reddit and
  Hacker News directly (fixed upstream endpoints, SSRF-validated fetch, each
  parsed from that site's own public response; a failing pass never hides the
  others) and the research stage runs them for `cp.data["web_sources"]`.

- General imperative scene slices: `Scene.mutate`/`set_source` mutate a track's
  pose/source immediately (hold layers, also JSON steps `mutate`/`source`), and
  `Scene.always_redraw`/`stop_redraw` re-create a track's source every frame from
  a factory, coalescing equal runs into plain-data layers at build time.

- 3D scene graph (`Scene3dSource`): several primitives in one scene, each node
  with its own position/rotation/scale and an optional parent whose transform it
  inherits, under a single perspective camera. Every face from every object is
  depth-sorted together, so nearer objects occlude farther ones correctly
  (objects crossing the viewer plane are culled). The box/sphere/cylinder
  renderers now share the same local-geometry helpers as the scene.

- Right-to-left emphasis/highlight/colour-run painting: repaint positions
  mirror within the line and fragments draw with the line direction, instead
  of raising (forced-rtl Latin text paints mirrored rather than failing).

- Shared frame vanishing point: `perspective` gains `frame_vp`, projecting
  quads about a frame-level vanishing point at composite time so parallel
  edges of separate cards converge; past-viewer quads fall back to flat
  placement.

- Pure shared `ValueTracker` for scenes: `Scene.tracker(name, ...)` registers a
  deterministic frame-indexed value (eased/clamped) that multiple tracks'
  updaters can share without mutable state. `Scene.set_tracker` stamps
  imperative values at the cursor (Manim `set_value` step semantics, recorded
  in frame order so builds stay deterministic).

- Per-pixel plane intersection: `perspective` gains `depth_test`, resolving
  overlapping `frame_vp` planes against a compositor depth buffer (inverse
  depth is affine in screen space for a plane) instead of paint order.

- Vector-direct 3D paths: PathSource layers under `frame_vp` project their
  vector points directly (fill/stroke stay sharp at any tilt), with raster
  fallback for reveal/blend/other-effect/depth-tested cases.

- Compound parent transforms compose into inlined children: a compound
  layer's static transform (position rotated/scaled about its anchor,
  scale/rotation/opacity, including keyframed values) now applies to nested
  content instead of being ignored; identity parents remain no-ops. Parent
  effects likewise append after each child's own effect chain, and a parent
  animation bakes per-frame keyframes into children that carry none of their
  own (reveal/flash parent animations fail loudly instead of vanishing).

- Rigid 3D groups: a compound parent with a `frame_vp` perspective now tilts
  its children as one rigid group (centres and corners rotated about the
  parent centre at composite time, composed with each child's own tilt),
  composing over arbitrarily nested compound levels.

- 3D box primitive: `Box3dSource` renders a flat-shaded box (projected faces,
  painter-sorted, back-face culled, configurable default focal so near faces
  do not explode at default orientations).

- 3D sphere/cylinder primitives: `Sphere3dSource` (lat/long shaded quads) and
  `Cylinder3dSource` (side quads + caps), sharing the box projection.
  Primitives inside tilted compound groups now re-render at their composed
  orientation instead of warping as flat planes.

- LLM reference concepts: `propose_concepts` accepts an optional LLM callable
  (`env_llm()` from `OPENAI_API_KEY`/`VICP_LLM_BASE_URL`/`VICP_LLM_MODEL`)
  generating concepts from the measured facts with strict JSON validation and
  deterministic-scaffold fallback; wired into paste-video and the MCP
  reference tool.

### Fixed

- Plot axis labels stay inside the frame: the x label moves above the axis when
  there is no room below (and is clamped into the frame when neither side fits),
  and the rotated y label is centered on the axis and clamped to the image,
  including labels larger than the frame.

- Input validation: `get_document` checks the document name, and multicam
  switch rows must be `[start_s, end_s, camera]` with finite numeric times and
  a non-negative integral camera index (clear errors instead of `IndexError`,
  silent truncation, or NaN reaching ffmpeg).

- Graph node labels pick a contrasting colour, so they stay readable on dark
  node palettes.

- Text colour runs paint across explicit line breaks: a run copied verbatim
  from the source text matches with LF, CRLF or CR breaks, overlapping
  occurrences paint too, and an empty run matches nothing.

- Honest-drop fixes: film export marks skipped layers with a
  `<!-- vicp: skipped ... -->` comment, `.cube` `DOMAIN_MIN`/`DOMAIN_MAX` are
  honoured (zero-span domains rejected), non-`.cube` LUTs are refused by
  name, and an animation group with an explicit `kind` is rejected instead
  of silently ignoring it.

### Security

- Output names are validated before any path is built: `color_grade` and
  `audio_enhance` now reject traversal names up front, LUT paths and
  `media_probe` paths are confined to `VICP_IMPORT_ROOTS`, and
  `enhance_image` takes an asset name (written under the confined outputs dir
  and ingested as a session asset) instead of a caller-chosen filesystem path.
- Confinement hardening: image-sequence patterns cannot escape their frames
  directory, `voice_delete` only unlinks samples inside `uploads/voices`,
  decision-log session ids are validated, blob paths cannot escape the asset
  store, and `get_timeline`/`font_install`/`save_output` plus batch output
  naming parts check names like the other entry points.

### Changed

- `scipy.signal` is imported on first use in the audio DSP, cutting ~40% off
  server startup (464 ms vs 763 ms to import `vicp.server.web.app`).

### Added

- `perspective` layer effect: tilts a layer plane in 3D (`rotate_x`, `rotate_y`, focal)
  through a Pillow perspective homography, fitted to the layer box (fframes 3D idea).
  `swing` animates the yaw with the layer progress; `swing_x` does the same for the
  pitch, and `vanish_x`/`vanish_y` move the vanishing point (the projection centre),
  shifting the foreshortening instead of cancelling out in the fit.

- Tracker-driven plot redraws (Manim `always_redraw` for one function): `PlotSource`
  gains `t_start`/`t_end`/`t_ease`; the expression may use `t`, bound per frame by
  the compositor like `NumberSource` (the tangent shares the same tracker value).

- Scene perpetual motion (bounded `add_updater` subset): `Scene.add(..., idle=...)`
  and the script `idle` field stamp the existing per-layer idle motion on every
  layer of a track while it is on screen.

- Keyless stock fetchers for Archive.org (advancedsearch + metadata file pick,
  preferring video over image over audio) and OpenVerse images, wired into the
  pipeline stock search alongside NASA and Wikimedia.

- Live web research stage: when `cp.data['searxng_url']` configures a SearXNG
  base URL, the research stage also returns structured web hits (title/url/
  snippet/engine) through the SSRF-validated fetcher; failures are noted in the
  research errors, never faked.

- Shipped style playbooks: Clean Professional, Flat Motion Graphics and
  Minimalist Diagram YAMLs bundled in the wheel with `load_bundled()` /
  `bundled_playbooks()` library APIs.

- Offline Piper TTS: `piper:` model names (e.g. `piper:en_US-lessac-medium`)
  route `Service.tts` to the Piper engine (optional `piper` extra, ONNX voices
  downloaded keyless, per-sentence timings reused); fixed voices only — voice
  cloning still needs coqui.

- Localization machine translation: the translate stage runs Argos Translate
  (optional `translate` extra, language pair downloaded on first use) when no
  caller translations are supplied, and blocks honestly when unavailable.

- Key-gated stock fetchers: Pexels, Pixabay and Unsplash search when their API
  keys are set in the environment (`PEXELS_API_KEY`, `PIXABAY_API_KEY`,
  `UNSPLASH_ACCESS_KEY`); without a key they make no call and return no hits.

- Reference analysis measures the real thing: scene pacing from the existing
  detector, keyframe palettes/luma via ffmpeg, and speech pace from supplied
  STT words; concepts carry the measured average shot length and palette.

- HeyGen avatar provider helpers: `heygen_adapter`, avatar/image v3 payload
  builders (script XOR audio), submit and status calls through the generic
  HTTP adapter. Local talking-head engines are not pip-installable research
  stacks, so generation stays provider-side (Wav2Lip is non-commercial).

- Skia shader uniform arrays pack correctly: declarations like
  `uniform float4 arr[2]` now count per-element slots instead of
  undercounting and failing inside Skia.

- Callable Scene updaters (bounded Manim `add_updater`): pure per-frame pose
  deltas attached with `Scene.add_updater` are baked into linear keyframes at
  build time; clearing snaps back to the base pose, and reveal/flash deltas
  fail the build instead of being silently dropped. Library-only (scripts
  carry data, not callables).

- Perspective depth ordering: `depth`/`depth_swing` give a tilted plane a
  centre depth (also feeding its projection), and the compositor reorders
  overlapping planes per frame so a swinging card can cross a static one.

- Web research engine selection: `cp.data['web_engines']` restricts the
  SearXNG engines queried for a research stage.

### Fixed

- Scene scripts validate their shape up front: an empty `play` is rejected, odd
  frame sizes are refused, and track ids leave room for the layer-id suffix.


- Plot tangents use a step independent of the curve sampling and fall back to a
  one-sided difference at a domain boundary.

### Added

- `Scene.clear()`: take every track off screen at the cursor (Manim's
  `Scene.clear`), with tracks re-addable afterwards.

- Graph node labels are fitted: long names truncate with an ellipsis (or vanish on
  a tiny node) instead of overflowing it.

- `ChartSource.horizontal`: sideways bars from a vertical zero baseline
  (Manim `BarChart` orientation), with labels and value tags.

- Memory test tier (`tests/memory`, marker `memory`): tracemalloc budgets for a long
  composited render and an LRU-bound check of the process-local cache.

- Decision log over MCP: `decision_record` and `decision_list` persist a session's
  creative/technical choices (stage, alternatives, confidence, reasoning) in
  `data/decisions/<session>.json`.

- NLE export writes scene sections as markers on the top stack and keeps them in
  the timeline metadata.

### Fixed

- Source-media probing reports the rotation-aware display size, so portrait
  phone footage is planned as portrait.

- `apply_silence_cut` cuts video-only for silent inputs (configured ffprobe),
  drops zero-length ranges and surfaces probe failures.
- `display_size` swaps axes only for quarter turns, ignores unreadable rotation
  values and prefers the display matrix over the legacy rotate tag.
- Text runs paint every occurrence in a line, not just the first.

### Added

- Scene scripts accept `remove`/`add` steps, exposing segment-aware track toggling
  through `scene_apply` and the `/ui/scene` editor; step track ids are validated.

### Fixed

- Editor documents: `list_documents` rejects an unknown session instead of
  returning `[]`, `delete_document` reports whether anything was deleted, and
  `save_document` enforces a size cap (`max_document_mb`, default 32 MB).

- Stroke-only shapes (ring, arc, grid, cross, polyline, elbow, polygram,
  double arrow, line) honour `outline` in solid rendering, matching dashed mode.

- Finish tools write to a partial file and rename it on success, so a failed run
  can no longer delete a previous good output or a concurrent run's file.
- `finish_audio_mix` validates `gain_db` (finite numbers; `null` means 0 dB), and
  the mix honours the requested gains (`normalize=0`) without outlasting the
  picture (`-shortest`).

- Scene builder: re-adding a removed track honours a new `transform`, shows the
  mobject immediately (a hold layer superseded by the next play), and `play` is
  atomic (a failed play commits nothing).

- `PathSource` edge cases: non-finite coordinates are rejected, `Z` follows SVG
  semantics (close only a real subpath, then continue from its start), the fit
  ignores non-drawing points, guards overflowing spans and avoids cancellation
  for paths far from the origin.
- Text layout: a true hanging indent for left/center/right bullets, CRLF and tabs
  normalized before layout, empty paragraphs left unbulleted, the bullet glyph
  font-checked, and one word-key normalizer shared by emphasis and highlight.

### Added

- `shot_sequence_apply(slot_recipes=...)`: keep an arc's timing but choose the
  recipe per slot (validated against the catalogue).

- `Timeline.sections`: named ranges compiled from `Scene.next_section`, validated
  (ordered, inside the timeline) and preserved through save/render specs.

- Scene editor page (`/ui/scene`) and `POST /api/scene`, compiling a Manim-style
  scene script into a session timeline through `Service.scene_apply`.

- Drift-aware multicam: `multicam_sync(windows=...)` fits each camera's clock
  drift and `multicam_cut(drifts=...)` maps switch times through it
  (`camera_time` helper), exposed on the Service and MCP tools.

- Clock-drift-aware audio alignment: `audio.align_audio_windows` + `fit_drift`,
  exposed as `audio_align(windows=...)` in the Service and MCP tool, returning
  per-window offsets and the fitted drift line.

- `TextSource.runs`: inline coloured text spans repainted at their measured
  position (Manim `MarkupText`).

- Shot staging picks the title animation from each recipe's prose idiom
  (typewriter, glitch, spin, zoom) instead of one template per energy.

- `PlotSource.curve` and `complex_axis`: draw a bare plane and label axes
  with real/imaginary values (Manim `ComplexPlane`).

- `PlotSource.marker_points`: dots at data coordinates on the plot
  (Manim `Dot` on `Axes`), with non-finite points skipped.

- `PlotSource.unit_grid`: a light integer-unit grid behind the curve
  (Manim `NumberPlane`).

### Fixed

- Reframe planning uses the rotation-aware display size, so phone videos stored
  sideways with a display-matrix tag are cropped correctly.
- Adversarial review round: exact rational frame allocation in shot sequences and
  span-clamped rescaling; transition/`slot_recipes` validation; the peak energy
  label counted as high energy; real x-axis tick labels on complex planes, origin
  snapping, magnitude-scaled padding, a bounded unit grid and clipped plot content;
  a terminating dash loop, a real `line` shape and per-axis dashed grid spacing;
  centred graph layouts; 4xx mapping for `/api/scene` and `/api/render`, bounded
  render frame fields, NaN-safe job status, CSRF header on the corpus page and the
  saved-asset download link; the multicam `camera_time` sign and a guard against
  collapsed segments.

- `TextSource.bullets`: bulleted paragraphs with a hanging indent for wrapped
  lines (Manim `BulletedList`).

- `PathSource`: arbitrary vector paths (Manim `VMobject`) from absolute
  SVG-style path data (`M/L/H/V/Q/C/Z`), fitted into the layer box.

- `shot_sequence_apply` accepts a `transition` type for the seam between shots
  (default `whip`), exposed through the Service and MCP tool.

- Render surface in the dashboard: `POST /api/render`, `GET /api/jobs/{id}` and
  the `/ui/render` page (submit, poll, download the produced MP4).

- OpenAI text-to-speech helpers: `openai_tts_path()` and `openai_tts_payload()`
  (model, voice, speed 0.25-4, response format), exported from
  `vicp.core.providers`, with validation and unit tests.
