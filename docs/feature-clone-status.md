# Feature-clone status (openfilm / OpenMontage / fframes → vicp)

Evidence-based status after the deep-analysis + implementation round. Verdicts:
**REAL** = works end-to-end in Python; **PARTIAL** = works with documented limits;
**BLOCKED-BY-DESIGN** = honest refusal instead of fabricated output;
**NOT CLONED** = deliberately out of scope (see Future suggestions).

License note: OpenMontage is AGPL-3.0 - its *ideas* were reimplemented
clean-room, no code copied. openfilm/fframes are MIT; their contracts were
replicated in Python (no TS/Rust vendored).

## openfilm (MIT, HTML film format + editors)

| Feature | Status | Where |
|---|---|---|
| film.html parse (tracks/clips/fragments/overrides) | REAL | `vicp/core/film/parser.py` |
| film ↔ Timeline conversion both ways (incl. `dur=` layer durations, loop/reverse/speed) | REAL | `vicp/core/film/convert.py`, `writer.py`; MCP `film_convert`/`film_export` |
| Overrides applied at render/save (transform/text/enabled) | REAL | `vicp/core/overrides.py` (guarded text 1..2000 chars) |
| Disabled clips actually skipped (picture + audio) | REAL | `Layer.enabled`, compositor gate, `audio.mix` gate, `timeline_edit.set_enabled` |
| Reverse playback picture+audio (range-aware, asset-tail without `end_s`) | REAL | `VideoSource.reverse/end_s`, `_source_time`, `render_video_layer_audio` |
| NLE export FCP7 XML / OTIO JSON (Premiere/DaVinci) via OpenTimelineIO | REAL (`nle` extra) | `vicp/core/export_nle.py`; MCP `nle_export` |
| Screening editor (point lists duration/end, time-aware hit-test, circle region, MJPEG playback) | REAL | `server/web/screening_editor.py` |
| Edit editor session persistence (trim/split/reorder/gain/enable round-trip) | REAL (additive) | `server/web/edit_editor.py` session endpoints + `PUT /api/sessions/{id}/timelines/{name}` |
| Canvas/Color editors | REAL | board/film and per-timeline grade persisted via session `documents` (`/api/canvas/{s}/...`, `/api/color/{s}/{tl}/grade`) |
| Plugin manifest/loader (no code exec) | REAL | `vicp/core/plugins/loader.py` (validated manifests, entry confinement, dependency order, duplicate/missing/cycle errors); MCP `plugin_list` |
| Compound clips (nested timelines, window-clipped, cycle/size guards) | REAL | `CompoundSource`, `precompose.expand_compound`, expanded in `Service._render_timeline` |
| Host-clock pinning, community sharing | NOT CLONED | Future suggestions below |

## OpenMontage (AGPL-3.0 ideas, clean-room)

| Feature | Status | Where |
|---|---|---|
| 16 pipeline manifests (now inside the wheel) | REAL | `vicp/core/pipeline_defs/*.yaml` |
| Pipeline handlers do real work (research=live stock search, assets=real downloads, edit=validated Timeline, compose=real render+QC) or block honestly | REAL/BLOCKED-BY-DESIGN | `vicp/core/pipelines/handlers.py` (was: fabricated `final.mp4`/`"qc":"passed"`) |
| Approval gates enforced BEFORE execution; checkpoint traversal/atomicity hardened | REAL | `pipelines/runner.py`, `checkpoint.py`, `approval_gate.enforce` |
| 7-dimension provider scoring + explain/fallback/context normalization | REAL | `vicp/core/providers/selector.py` |
| Real key-gated HTTP provider adapters (fal/ElevenLabs/OpenAI generic client, budget reserve/reconcile) | PARTIAL | `vicp/core/providers/http_adapters.py` (generic client; vendor payload flows per-provider) |
| Stock corpus: NASA/Wikimedia real fetch; CLIP embeddings when `clip` extra present, keyword fallback otherwise | REAL/PARTIAL | `corpus/search.py`, `stock_fetch.py` (SSRF-pinned); session index persisted by the Corpus editor |
| Finish editor (reframe / silence cut / audio mix) | REAL | session-scoped endpoints over `Service.finish_*` (stateless path endpoints kept for compat) |
| Backlot board derivation (stages/decisions/costs/events/storyboard/film counts + approve) | REAL | `server/web/backlot.py` (SSE live stream + replay scrubber, polling fallback) |
| Pre-compose gate / slideshow risk / self-review | REAL | `_render_compose`: self-review always, promise gate when the checkpoint declares `promise_type` (`precompose.py`, `qc/`, `self_review.py`) |
| 60+ provider integrations, Remotion/HyperFrames runtimes | NOT CLONED | Python-only mandate: compositor is the runtime; providers are descriptors + generic HTTP |

## fframes (MIT, Rust/SVG) → Python contract replication

| Feature | Status | Where |
|---|---|---|
| Deterministic frame(t) (pure function of frame index) | REAL | `media/compositor.py` |
| Keyframe timeline + cubic-bezier + damped-spring easings (settle time) | REAL | `media/easing.py`, `EaseSpec` in schemas |
| Parametric easings in timeline JSON/MCP schema | REAL | `CubicBezierEase`/`SpringEase` |
| Draft render (half-size, fastest preset, full-rate audio) | REAL | `media/render.py` `RenderSpec.draft`; MCP `render(draft=)` |
| Range render | REAL | `RenderSpec.start_f/end_f` |
| Onion-skin sheet | REAL | `media/qc.onion_sheet` |
| One-frame-pop detection (+ flash-rate gate) | REAL | `media/qc.one_frame_pops`, `_pops_gate_ok` |
| Deterministic text measurement API (width/break/fit incl. ellipsis/clip/shrink) | REAL | `media/text.py` |
| Lottie source (thorvg, `lottie` extra) | REAL (optional dep) | `LottieSource`, compositor `_lottie_frame` |
| SVG-tree per frame + static-subtree caching, shader layers, native GPU preview, WASM editor | NOT CLONED | Rust/Skia-GPU surface; Python raster cache exists (`_cached`) |
| Audio viz source | REAL | `VisualizerSource` (bars/spectrum/wave), compositor `_visualizer_frame` |

## Similar tools mined

Manim (keyframe/text ideas - covered by easing/text APIs), PySceneDetect
(`analysis` extra in `scene_detect.py`, ffmpeg fallback), Remotion/HyperFrames/
Revideo/Motion Canvas (ideas only; TS runtimes excluded by Python-only mandate),
MoviePy (base renderer), Shotstack/Creatomate (proprietary cloud - not cloned).

## pySBD (sentence boundary disambiguation)

| Feature | Status | Where |
|---|---|---|
| Rule-based sentence segmentation, 23 languages (abbreviations/decimals/initials correct) | REAL | `vicp/core/text_segment.py` (pySBD 0.3.4, MIT, core dep); MCP `text_segment` |
| Pacing `sentence_count` uses real segmentation (was a naive `[.!?]` split) | REAL | `vicp/core/analysis_tools.py` |
| Paragraph script → spoken lines for scene planning | REAL | `pipelines/handlers.py` `_provided_lines` (`text` + optional `language` in cp.data) |
| TTS chunking | PARTIAL | Coqui still splits internally (`split_sentences=True`); agents can pre-segment with `text_segment` for per-sentence synthesis |

## MoviePy removal (Pillow 13 unlock)

MoviePy capped `pillow<12`, blocking Pillow 13 security fixes (26 advisories
in 11.3.0). Its three uses were replaced with direct ffmpeg pipes:
`VideoFrameReader` (random-access decode, `-threads 1` for sandbox RLIMIT
safety) and `RawVideoWriter` in `vicp/core/media/ffmpeg.py`, wired into the
compositor, render workers, and sandbox frame functions. `pip-audit` is now
clean (dev extra); Pillow is `>=13,<14` (`getdata()` migrated to
`get_flattened_data()`).

## ffmpeg-skill (kajisho5, MIT, 41 tools)

Mapped against vicp's existing surface (probe/QC/loudness/silence/reframe/
captions already real). New in this round: shared safety helpers
(`guard_output`, `probe_summary`, `has_filter` in `media/ffmpeg.py`) and
`vicp/core/media/ffmpeg_tools.py`, exposed as session services + MCP tools:

| ffmpeg-skill tool | vicp status |
|---|---|
| probe / look / check | REAL (existing `probe_summary`, contact sheets, `quality_check`) + platform delivery check still to add |
| cut (accurate multi-range) | REAL `ffmpeg_cut` |
| join (normalize, xfade/acrossfade, mixed-audio silence fill) | REAL `ffmpeg_concat` |
| cropdetect | REAL `ffmpeg_cropdetect` |
| deinterlace / denoise / redact / straighten / reverse | REAL `ffmpeg_*` |
| pad / freeze | REAL `ffmpeg_pad`, `ffmpeg_freeze` |
| fit/silence/loudness/caption basics | REAL (pre-existing) |
| insert/background/sequence/metadata | REAL (`still_clip`, `background_clip`, `sequence_clip`, `metadata_write`) |
| grid/waveform/sphere/stabilize/speedramp/loop/broll | REAL in `media/ffmpeg_tools.py` (`grid_composite`, `waveform_video`, `sphere_view`, `stabilize_video`, `speed_ramp`, `loop_clip`, `broll_insert`) |
| look (contact sheet / compare) | REAL (`look_frames`, extends the existing contact sheet) |
| audio typed dynamics/EQ/gain-envelope | REAL (`limiter`, `gate`, `envelope` effects; existing compressor/EQ/pass filters) |
| sync/drift, multicam | PARTIAL: `audio_align` cross-correlation offset + confidence (drift/multicam cutting pending) |
| delivery presets export (youtube/reels/tiktok/shorts/x/linkedin/facebook/h265/av1/prores/copy), proxy, platform `delivery_check` (spec table + safe zones in `core/delivery.py`) | REAL `ffmpeg_export`, `ffmpeg_proxy`, `delivery_check` |
| color HDR→SDR tone mapping, legal-range clamp/measure, typed primary grade + LUT | REAL `tone_map`, `legalize`, `measure_levels`, `apply_grade` |
| graphics templates + brand colors | REAL | `core/graphics.py` (title, lower-third, chapter, progress, countdown, bug, sticker, hook, meme as editable layers); MCP `graphics_template` |
| doctor, tool contract, review report | REAL | `doctor`, `contract` (schemas of every MCP tool via `core/contract.py`), `review_report` |
| batch processing (recipe of ffmpeg steps, content-hash cache, dry-run, force) | REAL | `core/batch.py` + `Service.batch_process` + MCP `batch_process`; recurring/watch runs use the automation server |

## Packaging

- `vicp/core/pipeline_defs/` ships inside the wheel (16 YAMLs verified in a
  clean-venv install + `vicp serve` smoke: `/api/pipeline/list` returns all 16).
- Wheel + sdist in `dist/`; entry point `vicp = vicp.server.__main__:main`.
- Optional extras: `stt`, `tts`, `blender` (cp313), `graphics` (skia), `ai`
  (+spandrel), `clip` (open-clip-torch), `analysis` (scenedetect-headless),
  `lottie` (thorvg-python), `nle` (OpenTimelineIO). No `all` extra.

## Security hardening landed this round

Sandbox: `string.Formatter.get_field` escape closed (static + runtime),
`scipy.io` lazy-submodule walk closed via mediated module proxies in the
worker, split-dunder literals rejected, capped `print`. Stock fetch:
public-IP-only resolution pinned to the dialed IP (anti-rebinding), explicit
opener handlers (no env proxies/file/ftp), total deadline, session-confined
downloads. Checkpoint: stage-name confinement, hardlink-archive atomicity,
stage-mismatch rejection. Guard: cookie-only `/api` mutations require
`HX-Request`; blank `VICP_TOKEN` normalized to unset (fail-open fixed);
non-ASCII-safe token compare. `SQLite synchronous=NORMAL` under WAL
(measured ~100 ms/commit → ~0 on overlay filesystems).

## Pixel-art effects (pixelfx-inspired) — done this round

- `vicp/core/pixel_fx.py`: procedural full-frame effects (fire, rain, snow,
  sparkles, explosion) as pure `render_effect(effect, t, w, h, seed) -> Image`.
- `PixelFxSource` layer kind + compositor `_pixel_fx_frame` (cached per frame).
- Catalog entry `pixel_fx`.

## Math text (Manim-style) — done this round

- `vicp/core/math_text.py`: `render_math` via matplotlib mathtext → RGBA.
- `MathSource` layer kind + compositor `_math_frame`.
- `Service.math_render` + MCP `math_render` tool.

## Mobject animation extras (Manim) — this round

- `vicp/core/mobject.py`: four more Manim animation kinds on top of the
  existing set: `spin_in` (SpinIn), `draw_border_then_fill`
  (DrawBorderThenFill), `blink` (Blink) and `broadcast` (Broadcast).
- Kinds are listed in `vicp/core/catalog.py` and typed in `MobjectKind`
  (`vicp/core/schemas.py`); each maps to the multiplicative/additive
  `MobjectFrame` fields, so they compose with groups, lag and succession.

## Audio analysis (librosa) — done this round

- `vicp/core/audio_analysis.py`: tempo/beats, onsets, chroma, mel, MFCC, pitch,
  spectral features, HPSS, segmentation, full summary, plus `analyze_audio`.
- `Service.audio_analyze` + MCP `audio_analyze` tool.

## Shot recipes (video-shotcraft-inspired) — done this round

- `vicp/core/shot_recipes.py`: 124 curated shot recipes across 10 categories (camera, typography, ui-entrance, effects, transition, interaction, opening, rhythm, outro, data) with id/category/one_liner/duration/energy/tags, plus `categories()`, `get()`, `search()`.
- `Service.shot_recipe_list` / `shot_recipe_get` + MCP `shot_recipe_list` / `shot_recipe_get` tools.

## Adversarial review round 2 (v0.5.25)

Seven subagent reviews (mobject, plot AST, shot modules, shader, Blender
socket, compound expansion, enhance backends) produced fixes across the repo:

- Blender socket: real loopback check (no `127.*` DNS bypass), control-character
  rejection, single overall deadline, poison-on-error, int/str JSON hardening.
- Plot: guarded `**` (integer-power DoS), TypeError -> NaN, finite range
  validation, compiled expression cache, bool constants rejected.
- Mobject: half-open window off-by-one, Succession semantics, overshoot no
  longer clamped, GrowFromEdge direction, child easing honored.
- Shader: int uniforms packed as int32, `makeShader` None check, overflow ->
  ValueError, per-canvas effect cache, `animate` defaults to False, canvas
  closed with the compositor.
- Shot sequence: exact frame allocation, layer-relative times rescaled,
  empty recipe list rejected, energy prefix parsing.
- Compound expansion: disabled clips mute nested audio, bounded fade keyframes,
  sorted keyframes, no fade for looped children.
- Enhance: GFPGAN ndarray contract, RealESRGAN model construction + BGR,
  ONNX output resized back, `scale` validated.

## Security hardening from subagent audit (v0.5.2+)

- Provider HTTP adapters disable automatic redirects so `Authorization` /
  `xi-api-key` headers cannot leak to a redirect target.
- Stock-fetch host validation rejects control characters (NUL truncation bypass).
- Consolidated the duplicate `NoParams` marker type into `media/fx.py`.

## Live Blender bridge (mcp-for-blender-inspired) — done this round

- `vicp/core/engines/blender_socket.py`: typed JSON-lines TCP client for a live
  Blender MCP bridge (loopback by default, capped responses, opt-in remote).
- `Service.blender_bridge_probe/objects/execute/snapshot` + 4 MCP tools.

## Future suggestions (not implemented)

1. ~~Remove flat import shims in v0.5.0~~ — done (v0.5.0).
2. ~~Vendor-specific provider payload flows~~ — done (v0.5.1): fal submit/poll + ElevenLabs TTS bodies.
3. ~~OTIO `.drt` (binary Resolve)~~ - not implementable: no library/format support exists; FCP7 XML covers Resolve import (closed).
4. ~~Repo-wide 100% branch coverage for optional-dependency paths~~ - addressed: added `optional-deps` CI job installing graphics/analysis/lottie/nle/audio_analysis/math extras (v0.5.1).
5. Host-clock pinning and community sharing (OpenFilm) - out of scope for a local headless video server; no local contract to clone (closed).

## Additional future suggestions (subagent audits, not implemented)

1. ~~Bump `ai` extra `transformers` cap~~ — done (v0.5.5): >=5.10.0,<6; MCP research confirmed `pipeline()` API unchanged.
2. ~~Declare an `enhance` extra~~ — done (v0.5.6): realesrgan/rembg/gfpgan/codeformer.
3. ~~Confine dashboard paths~~ — done (v0.5.5): `VICP_BACKLOT_ROOTS`, `VICP_PIPELINE_MANIFEST_ROOTS`, `VICP_PIPELINE_PROJECT_ROOTS` allowlists.
4. ~~Sandbox fail-closed~~ — done (v0.5.5): `VICP_ALLOW_NETWORKED_SANDBOX=1` opt-in required.
5. Apply the render-pipeline performance audit (bounded pixel-fx cache,
   `state`/`base_scale` memoisation, precompose expansion cache, partial audio
   decode) with benchmarks before/after.
6. Consolidate parallel `audit/trail.py` vs `decision_log.py` and `profiles/` vs
   `media_profiles/` systems.
