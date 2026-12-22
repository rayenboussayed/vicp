# TODO

Active work plan. Shipped history lives in `CHANGELOG.md`, `LESSON.md` and the git log.

## Open gaps

- [x] 3D layer projection (fframes 3D scenes): `perspective` effect with a Pillow homography
  (`rotate_x`/`rotate_y`/focal), fitted to the layer box.

- [x] 3D scene graph (`Scene3dSource`): multi-object scenes with per-node transforms, parent
  inheritance and one global face-level depth sort under a shared camera.

- [x] Repo-wide 100% branch coverage for optional-dependency paths (skia/torch/clip/lottie) in CI.
  - [x] The optional-deps CI job now installs the blender extra and bpy's system libraries; the
    CI-mimicking venv measured 100% line+branch (only the load-sensitive perf budget flakes at load 20+).

## Blocked / out of scope (documented in docs/feature-parity-matrix.md)

- [x] Manim imperative scene engine: declarative sequencing, updaters baked to keyframes, immediate mutations (`mutate`/`set_source`) and per-frame source factories (`always_redraw`/`stop_redraw`).
- [~] Remotion TS shot compositions: the TS runtime is excluded by the Python-only objective; the data half imports now (`remotion_import` maps a JSON composition to a Timeline).
- [-] fframes Rust/Skia GPU renderer: replaced by the Python Skia backend by design.
- [~] react-three-rapier: bouncing bodies, the multi-body solver (sphere + AABB), impact events (`scene3d_simulate`), springs, damping, sensors, friction-driven spin and angular response to off-centre impulses landed in `physics3d.py`; the full contact-manifold solver and non-AABB colliders are still open.
- [-] OTIO `.drt`: no library/format support exists; FCP7 XML and OTIO JSON cover Resolve.
  Investigated 2026-12-20: .drt is a Resolve-native binary/XML container with no public parser
  (zero GitHub code results for its XML internals; the ecosystem only writes it via a vendored
  undocumented writer). The Python exchange half now round-trips: `nle_export` -> `nle_import`.
- [-] Host-clock pinning and community sharing (OpenFilm): a web service, not a render feature.

## Queued review findings (from the eight-agent adversarial round)

- [x] `font_install`: sha256 refs resolve through the blob, installs are locked.
- [x] Document tools: real session check on list, real `deleted` flag, size cap.
- [x] Finish tools: configured ffmpeg binary; silent inputs and zero-length ranges in
  `apply_silence_cut`.
- [x] Graph source: nodes shrink to keep edges visible, self-loops are drawn.
- [x] Shape outlines: stroke shapes honour `outline` in solid mode; dashed strokes keep their weight.
- [x] `display_size`: quarter turns only, unreadable rotations ignored, display matrix wins.
- [x] Text runs: every occurrence of a run is painted.
- [x] `TextSource.runs` across line breaks: wrapped-line runs already paint each piece
  (`run_spans`); a run carrying an explicit `\n` now maps onto the joining space and paints
  too, and the schema description says so.

## Wiring queue (library-only core modules -> Service/MCP)

One bounded increment per release, each with tests, docs, the full gate and a wheel smoke.

- [x] `paste_video` -> `paste_video_plan`/`paste_video_cost` (0.5.151).
- [x] `storyboard_gate` -> `storyboard_gate_*` (0.5.152); the store aliases stay (they are covered by tests).
- [x] `events` -> `event_emit`/`event_list` (0.5.153).
- [x] `video_analysis_brief` -> `video_analysis_brief` (0.5.154).
- [x] `source_media` -> `source_media_probe` (confined) + `source_media_implications` (pure) (0.5.155).
- [x] `contract_tests` -> `contract_check` (pure) (0.5.156).
- [x] `backlot_sim` -> `backlot_simulate` (pure) (0.5.157).
- [x] ML avatar backend renderer path: each ML backend module exposes
  `render_talking_head(image, audio, out) -> dict` (facts); `engines/avatar.py`
  loads it lazily and `avatar_render` ingests its output, so a user-installed
  SadTalker/MuseTalk/Wav2Lip-compatible package plugs in without vicp vendoring
  its weights. Tested with a fake module; the backends themselves stay optional.
- [x] Editor surface for the avatar engine: a `POST /avatar/render` route in
  `vicp/server/web/editors.py` calling `Service.avatar_render` (thin caller per
  D-004), with an e2e test through the http fixture.
- [-] `tool_registry`: library-only. Its real capability is in-process `auto_discover(package)`,
  which imports arbitrary packages (an import hazard over MCP), and a registry instance has no
  server-side state to expose.
- [-] `compose_dispatcher`: library-only. Dispatch needs caller-registered Python callables that
  cannot cross the MCP JSON boundary without inventing renderers.

## Next feasible slices (scoped by subagent review rounds)

- [x] Manim tracker-driven plot redraw: `PlotSource.t_start`/`t_end`/`t_ease` binding `t`
  per frame in the compositor (mirrors `NumberSource`), whitelist admits `t`.
- [x] Scene perpetual-motion subset: `Scene.add(..., idle=...)` stamping the existing
  `Layer.idle` on play/re-add layers (bounded `add_updater` subset, data-only).
- [x] 3D layer-local vanishing-point offset: `perspective` gains `vanish_x`/`vanish_y`
  (VP-anchored fit) and optional animated pitch `swing_x`.
- [x] OpenMontage gaps: avatar engines. The builtin `lipsync-2d` local engine renders
  talking heads (`avatar_render`); SadTalker/MuseTalk/Wav2Lip are registered backends
  (`avatar_engines`) with the lazy runner contract (see D-008). (Done since: SearXNG web
  research, Argos MT, Piper TTS, shipped style playbooks.)
- [x] RTL emphasis/highlight/run painting: repaint positions mirror within the
  line and fragments draw with the line direction (schema descriptions updated).
- [x] Per-pixel plane intersection for `frame_vp` layers: numpy depth buffer in
  the compositor (inverse-depth affine fit per quad vs the buffer);
  centre-depth ordering already covers non-intersecting planes.
- [x] Compound parent transform composition in `precompose._expand`: compose the
  compound layer's static transform (position rotated/scaled about its anchor,
  scale/rotation/opacity) into inlined children, transforming keyframed
  x/y/scale/rotation/opacity values consistently; parent animation/effects are
  not propagated (documented). Identity parent transforms stay no-ops.

## Notes

- `multicam_cut` now cuts both streams on one cumulative frame grid (identical source
  timestamps), keeping the edit's intended length. Measured over 30 short cuts the A/V
  duration delta is ~1 frame (AAC priming + fps edge) rather than growing with the cuts;
  a truly sample-exact measurement would need raw PCM extraction.

- The memory tier now exists (`tests/memory`, `-m memory`), alongside `tests/perf`.

- Python 3.13; `.venv` with the dev/stt/nle/blender/graphics/analysis/lottie extras.
- `LD_LIBRARY_PATH=~/.cache/vicp-glibs/usr/lib/x86_64-linux-gnu` for skia/bpy imports. The prefix is
  rebuildable from Debian packages; `/tmp` is not stable in this shared container (see `LESSON.md`).
- Quality order: `ruff check` + `ruff format --check` -> `mypy` -> `vulture` -> `deptry` ->
  `lint-imports` -> `pytest -q --cov -m "not models"` (100% line+branch).
