# Audit: `docs/feature-matrix-fframes.md` against the vicp code

Systematic, row-by-row audit of the fframes feature matrix (79 rows) against `vicp/core/`,
`vicp/server/` and the web editor assets. Every claim below was checked with `grep`/`ls`/file reads;
no module or function is cited unless it exists in the tree.

## Method & status definitions

- **implemented** - the feature (or its Python analog) exists and is usable; the exact module and
  function are cited.
- **partial** - the module exists but a named sub-part is missing; the missing part is stated.
- **out-of-scope** - the feature needs a Rust/GPU/browser-only runtime that the pure-Python port
  cannot provide; the Python-side substitute is cited.
- **missing** - nothing in the tree does it (the closest existing thing is noted, if any).

Notes on examples (#60-#73): these are upstream demo films, not library APIs. They are marked
**partial** when vicp ships the capability the example demonstrates (as a module or template) but not
the example itself, **out-of-scope** when the example depends on an out-of-scope feature, and
**missing** otherwise.

Verification at audit time: `ruff check vicp tests` -> all checks passed;
`mypy vicp tests` -> success, no issues in 339 source files.

## Summary

| Status | Count |
|---|---|
| implemented | 10 |
| partial | 39 |
| out-of-scope | 12 |
| missing | 18 |
| **Total rows** | **79** |

By section:

| Section | Rows | implemented | partial | out-of-scope | missing |
|---|---|---|---|---|---|
| Core rendering model | 1-7 | 2 | 5 | 0 | 0 |
| Animation & text | 8-12 | 2 | 3 | 0 | 0 |
| Media & assets | 13-21 | 4 | 3 | 0 | 2 |
| Shaders, 3D, GPU | 22-27 | 0 | 2 | 3 | 1 |
| Audio | 28-33 | 0 | 6 | 0 | 0 |
| Preview, scrubbing, UX | 34-39 | 0 | 3 | 2 | 1 |
| CLI & inspection | 40-49 | 1 | 8 | 0 | 1 |
| Batch render & scaffolding | 50-53 | 0 | 1 | 1 | 2 |
| Captions & subtitles | 54-56 | 1 | 2 | 0 | 0 |
| Audio visualization & Lottie | 57-59 | 0 | 0 | 0 | 3 |
| Examples | 60-73 | 0 | 4 | 4 | 6 |
| Preview UX details | 74-79 | 0 | 2 | 2 | 2 |

The pattern: the pure-data / contract layer of fframes has been ported well (SVG tree, keyframes and
easings, media directory, duration kinds, scene planning, contact sheets, audio mixing). The gaps
concentrate in **renderer integration** (the SVG tree and `SubtreeCache` are not used by the
compositor), **preview UX**, **media analysis** (Lottie, audio spectrum), and everything that needs
the native GPU player, shaders, in-process 3D or a browser runtime.

---

## Core rendering model

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 1 | Rust SVG tree per frame | implemented | `vicp/core/svg_scene.py`: `SvgNode` (L20), `render()` (L106), `validate()` (L123); exercised by `tests/unit/test_svg_scene.py` | Python analog: a frame is a plain tree serialised to SVG. Determinism comes from pure functions; no thread-per-frame execution model. |
| 2 | `svgr!` macro | implemented | `vicp/core/svg_scene.py`: `svg`/`rect`/`circle`/`text`/`group`/`path` factories, `_has_marker()` (L139), `static_hash()` (L154), `SubtreeCache` (L184) | Factories + `{...}` marker detection + static-subtree hashing cover the macro's semantics. Compile-time codegen does not apply in Python; callers interpolate values directly. |
| 3 | `Video` trait | partial | `vicp/core/video_spec.py`: `VideoSpec` (L38), `FrameContext` (L59), `frame_context()` (L153); `vicp/core/render/__init__.py`: `FrameRenderer` protocol (L9) | Missing: one unified `Video` abstraction exposing `render_frame()`, `define_scenes()` and `audio()` (the pieces exist separately), and `FrameContext.get_lottie()`. |
| 4 | `Duration` / `AudioTimestamp` | partial | `vicp/core/duration.py`: all five kinds (`seconds`, `frames`, `from_audio`, `from_video`, `auto`), `resolve()` (L77), `add`/`sub` (L121/L133), `to_frames()` (L140); MCP `duration_resolve` | Missing: the `AudioTimestamp` variants (`Second`, `Frame`, `Time`, `Eof`, `DurationOfAudio`). Media lengths must be supplied by the caller, not probed. |
| 5 | `Frame` / `FFramesContext` | partial | `vicp/core/video_spec.py`: `FrameContext` with `get_image` (L76), `get_audio` (L80), `get_subtitles` (L84), `get_video` (L88), `text_context()` (L172) | Missing: `get_lottie()`. Media resolution returns validated paths, not decoded pixels/samples; scene info is only `scene_name`. |
| 6 | `Scene` trait | partial | `vicp/core/scene_graph.py`: `Scene` (L21), `plan_scenes()` (L54, overlap cross-fades), `scene_at()` (L96), `auto_duration()` (L108), `validate()` (L118) | Missing: renderer integration - no `ctx.render_scenes` and no `get_scene_info`; scenes are a planning model only (nothing outside the module calls `plan_scenes`; only `docs/ARCHITECTURE.md` mentions it). |
| 7 | `RenderOptions` / `Previewer` | partial | `vicp/core/render/__init__.py`: `RenderJob`/`SceneMarker`; `vicp/core/media/render.py`: `RenderSpec.start_f/end_f`, `render()` (L157) slices audio to the range; `Compositor` caches fonts/images across frames | Missing: the `Previewer` (interactive preview object) and caches that outlive one render. Range render with matching audio is implemented. |

## Animation & text

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 8 | `timeline!` + `frame.animate` | partial | `vicp/core/keyframes.py`: `Keyframe` (L212), `KeyframeTrack` (L227), `track()` (L246), `interpolate()` (L259), `animate()` (L282); `vicp/core/schemas.py`: `Keyframe` (L97); `vicp/core/media/compositor.py`: `interpolate()` (L60), `state()` (L483); MCP `keyframes_evaluate` | Missing: the declarative `timeline!` DSL (`at start [=> end \| , duration d], animate from => to`) and `animate_loop` time wrapping. Keyframe sampling itself works. |
| 9 | Easings | implemented | `vicp/core/keyframes.py`: `EASINGS` (L194) with linear/ease_in/ease_out/ease_in_out/step plus `spring()` (L165, settle time L139) and `cubic_bezier()` (L53); `vicp/core/media/easing.py`: `EASES` (L48), `ease()` (L80) | All six fframes easings exist, including spring with computed settle time and CSS-style cubic-bezier; the media layer adds 23 more curves. |
| 10 | `Transform` | implemented | `vicp/core/schemas.py`: `Transform` (L85), `Keyframe` x/y/scale/rotation/opacity (L97); `vicp/core/media/compositor.py`: `interpolate()` (L60), `state()` (L483) | Translate-like x/y, rotation, scale and opacity are animated per frame. |
| 11 | Text measurement | partial | `vicp/core/text_layout.py`: `FontQuery` (L44), `measure()` (L95), `break_lines()` (L121), `fit()` (L155), `ellipsis()` (L171), `align()` (L187) | Missing: `TextAlign`/`TextOverflow` as types - alignment is a string argument and only the Ellipsis overflow mode exists (no Clip or Marker). Measurement falls back to a heuristic when no font file is given. |
| 12 | `Color` | partial | `vicp/core/palettes.py`: `validate_hex()` (L50), `blend()` (L64); `vicp/core/media/colors.py`: `rgba()` | Hex strings and RGBA parsing only; no linear/sRGB colour value type and no animatable colour attribute. |

## Media & assets

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 13 | `include_media_dir!` macro | partial | `vicp/core/media_dir.py`: `embed_plan()` (L129), `stereo_decode_plan()` (L150), `MediaDirectory` | Missing: actual embedding - files stay on disk at runtime (nothing to compile into). Fonts are registered by file name in `vicp/core/fonts.py`, not by family from an embedded folder. |
| 14 | `MediaDirectory` (runtime folder) | implemented | `vicp/core/media_dir.py`: `MediaDirectory` (L65) with `scan()` (L99), `get()` (L104), `by_kind()` (L117), `manifest()` (L121); path-escape guards | Runtime folder that re-reads on every lookup; `process_media_source()` is replaced by `get()` + `EXT_KINDS` classification. |
| 15 | Image media (`ctx.get_image`) | implemented | `vicp/core/video_spec.py`: `FrameContext.get_image` (L76); `vicp/core/media/compositor.py`: `source()` ImageSource branch (L306) opens and caches the image | PNG/JPG/WebP by extension allow-list. |
| 16 | Audio media (`ctx.get_audio`) | implemented | `vicp/core/video_spec.py`: `get_audio` (L80); `vicp/core/media/audio.py`: `mix()` (L664), `render_timeline_track` (L632); `vicp/core/media/ffmpeg.py`: `decode_audio` | WAV/MP3/M4A; multiformat decoding is delegated to ffmpeg. |
| 17 | Subtitles (`ctx.get_subtitles` + `get_subtitle_phrase`) | partial | `vicp/core/video_spec.py`: `get_subtitles` (L84); `vicp/core/film/vtt.py`: `parse_vtt()` (L24); `vicp/core/media/captions.py`: `to_srt`/`to_vtt`/`to_ass`/`CaptionTrack` | Missing: `get_subtitle_phrase` - no current-cue lookup for a frame from parsed VTT cues (`CaptionTrack.active` works from word timings, not VTT cues). |
| 18 | Video sources (`get_synced_video_frame`, `Clip`, `video_frame_at`) | partial | `vicp/core/schemas.py`: `VideoSource` (L131: start_s, speed, loop, audio, volume_db); `vicp/core/media/compositor.py`: `_video_frame()` (L336) with speed/loop/freeze clamp; `render_video_layer_audio` (L646) | Missing: reverse playback, the per-frame synced video API on the context (`FrameContext.get_video` only resolves a path), and per-clip decoder objects. Video layers do decode frames with offset/speed/loop/freeze today. |
| 19 | Audio visualization (`visualize_audio_frame`) | missing | none - `vicp/core/waveform.py` only computes peak envelopes (`from_samples` L64, `decode_peaks` L75, `to_svg` L99) | No spectrum bars, windowing or smoothing for a frame. |
| 20 | Lottie (feature `lottie`) | missing | none - `vicp/core/media_dir.py` only classifies `.json` as `lottie` (`LOTTIE_EXT`, L25) | No Lottie evaluation or rendering; JSON is never parsed as an animation. |
| 21 | Fonts | implemented | `vicp/core/fonts.py`: `font_index()` (L85), `coverage()` (L151), `find_font()` (L230), `find_shared_font()` (L272); `vicp/core/text_layout.py`: `_font()` (L66) real Pillow metrics; `vicp/core/media/text.py`: `missing_glyphs()` (L51) | System + user fonts indexed per process, glyph coverage checked with fontTools, metrics measured from the actual font file. |

## Shaders, 3D, GPU

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 22 | SkSL/Shadertoy shaders | missing | none - the only shader use is `vicp/core/media/skia_canvas.py`: `draw_linear_gradient()` (L164) via `skia.GradientShader` | No SkSL/Shadertoy program, no `ShaderUniforms`, no backdrop sampling. Skia's `RuntimeEffect` would be the CPU-capable path, but nothing uses it. |
| 23 | 3D scenes (`fframes::three_d`) | out-of-scope | Python substitute: `vicp/core/engines/blender.py`: `BlenderScene` (L85), `run()` (L113), with glTF/OBJ/STL models, materials, lights, camera and world | The three.js-style scene graph with wgpu/CPU rasterizer is a Rust/GPU runtime; vicp's 3D is an external Blender (bpy) render, not in-process. |
| 24 | Custom wgpu passes (`fframes::wgpu_layer`) | out-of-scope | Nearest Python side: `vicp/core/media/skia_canvas.py`: `SkiaCanvas` (optional `skia` backend) | Arbitrary wgpu rendering into a frame texture shared with Skia cannot be replicated in pure Python; SkiaCanvas only offers fixed drawing primitives. |
| 25 | GPU preview (Skia Metal/Vulkan) | out-of-scope | Python substitute: `vicp/server/mcp_server.py`: `preview_frame` (L181) and the editor pages (`vicp/server/web/`) | Native GPU preview window is a Rust player + Skia GPU surface; the dashboard preview renders frames server-side instead. |
| 26 | Skia renderer (10x faster than CPU) | partial | `vicp/core/media/skia_canvas.py`: `SkiaCanvas` (L54), `make_canvas()` (L242), `save_svg()` (L222), `save_pdf()` (L231); optional compositor backend `VICP_GRAPHICS_BACKEND=skia` (`compositor.py` L250-L253); `vicp/core/svg_scene.py`: `SubtreeCache` (L184) | Missing: the Skia renderer that walks an `SvgNode` tree and caches static subtrees as pictures. The Skia canvas is a shape-drawing backend and the subtree cache is only exposed through parity tools (`parity_svg_render_cached`), never used by the compositor. |
| 27 | Hardware frame export | partial | `vicp/core/media/ffmpeg.py`: `HW_ENCODERS` (L19: nvenc/qsv/videotoolbox), `encoder_works()` (L93), `pick_encoder()` (L122), `encoder_args()` (L79) | Hardware encoding is selected when usable, but the fframes feature is zero-readback export from the Skia texture (yuv420p/nv12) - a Rust/Skia integration that stays out of reach. |

## Audio

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 28 | `AudioMap` / `AudioTrack` | partial | `vicp/core/schemas.py`: `AudioTrack` (L230: start_f, role, volume, fades, trim, duration, loop, effects); `vicp/core/audio_mixer.py`: `Track` (L10), `MixPlan` (L21), `MixPlan.ffmpeg_filter()` (L27); `vicp/core/media/audio.py`: `mix()` (L664) | Missing: first-class pan/width/offset/rate fields (pan is an effect, rate is the speed effect), and `duck_under` on `Track` is not honoured by `MixPlan.ffmpeg_filter()` (only the numpy mixer ducks, by role bus). |
| 29 | Audio effects (highpass, peak, shelf, compress, normalize_lufs, rate, width) | partial | `vicp/core/media/audio.py`: `highpass` (L113), `lowpass` (L107), `bandpass` (L125), `eq` peaking (L137), `compressor` (L244), `normalize` peak (L91), `speed` (L217), `pan` (L228), plus reverb/chorus/pitch/bitcrush/tremolo/echo | Missing: shelf EQ, `normalize_lufs`, mid/side `width`, and tape-style `rate`. |
| 30 | Ducking (`duck_under_voice`) | partial | `vicp/core/ducking.py`: `DuckConfig` (L18), `duck_envelope()` (L75), `plan_ducking()` (L101), `ffmpeg_sidechain_filter()` (L118); `vicp/core/media/audio.py`: `duck_gain()` (L618); `vicp/core/schemas.py`: `Ducking` (L243) | Missing: the `hold` stage. Attack, release and merge-gap are implemented, both as a dB envelope plan and as an ffmpeg sidechain filter. |
| 31 | Master bus limiter | partial | `vicp/core/media/ffmpeg.py`: `mux()` (L189) applies a second `loudnorm` pass with `TP=-1.5`; `vicp/core/loudness.py`: delivery profiles + `loudnorm_filter()` | ffmpeg's loudnorm includes true-peak limiting, but there is no explicit -1 dBFS lookahead limiter in the numpy mixer and no windowed-sinc resampler (resampling is ffmpeg's). |
| 32 | Audio mix analysis (`audio analyze`/`at`) | partial | `vicp/core/frame_inspect.py`: `audio_analyze()` (L186) integrated LUFS, true peak, LRA; `vicp/core/audio_analysis.py`: `analyze_audio()` (L23) clipping + silence ratio; `vicp/core/waveform.py`: `to_svg()` (L99) | Missing: short-term LUFS, per-scene loudness, waveform PNG (SVG only), and "which tracks play at time" (no `audio at` equivalent). |
| 33 | `FromAudio`/`FromVideo` duration | partial | `vicp/core/duration.py`: `from_audio()` (L55), `from_video()` (L60), `resolve(audio_s=, video_s=)` (L77) | The duration kinds exist, but vicp never reads media metadata to infer them: the caller must pass the measured length. |

## Preview, scrubbing, UX

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 34 | Native preview window | out-of-scope | Python substitute: `preview_frame` MCP tool (`vicp/server/mcp_server.py` L181) + editor pages | A real-time native GPU window with audio is the Rust player; server-side frame preview is what the Python port offers. |
| 35 | Filmstrip scrubbing | partial | `vicp/server/web/static/editor_transport.js`: scrubber input (L10, L44-L46, L161-L166), command palette; `vicp/server/web/static/edit_timeline.js`: arrow-key stepping (L277-L283) | Missing: the filmstrip itself (thumbnail strip), and click-a-scene-marker to pause on its first frame. The slider scrub and frame stepping exist. |
| 36 | Scene markers | partial | `vicp/core/render/__init__.py`: `SceneMarker` (L17) data model | Missing: any editor UI or behaviour (markers on the timeline, pause-on-first-frame). Nothing renders markers today. |
| 37 | Editor preview (WASM) | out-of-scope | Python substitute: `vicp/server/web/editors.py` + REST endpoints in `vicp/server/web/app.py` | The WASM bridge/Vite editor is a browser runtime; vicp's editors are server-rendered pages. |
| 38 | Preview buffer (4 prepared scene trees) | missing | none - `vicp/core/media/compositor.py` only has per-layer `_cache`/`_videos` dicts | No prepared-scene-tree ring buffer, no prepare-only-frame-under-pointer policy, no decoder pixel-buffer reuse. |
| 39 | `--scale`, `--renderer` global flags | partial | `vicp/core/service.py`: `preview_frame(..., width)` (L382); `VICP_GRAPHICS_BACKEND` (compositor L250-L253); runtime encoder preference (`Settings.encoder`, `ffmpeg.pick_encoder`) | The capabilities exist as settings/arguments, but the CLI (`vicp/server/__main__.py`) only accepts `--host`/`--port`: no `--scale` or `--renderer` flags. |

## CLI & inspection

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 40 | `fframes::cli` command set | partial | `vicp/server/__main__.py`: only `serve`, `stdio`, `token`. Equivalents as MCP tools: `render`, `still_save`, `preview_frame`, `contact_sheet`, `inspect_frame`, `quality_check`, `timeline_summary`, `analysis_audio` | Missing from the command surface: `onion`, `svg`. Everything else is reachable as an MCP tool instead of a CLI subcommand. |
| 41 | `render [RANGE] [--draft]` | partial | `vicp/core/service.py`: `render(..., start_f, end_f)` (L424); `vicp/server/mcp_server.py`: `render(start_f, end_f)` (L198) | Missing: `--draft` (half size + fastest preset). Range rendering, parallel segments and GPU encoder selection are implemented. |
| 42 | `frame TIME [--svg] [--crop] [--zoom] [--ids]` | partial | `vicp/core/service.py`: `save_still()` (L388), `preview_frame()` (L382), `inspect_frame()` (L753); MCP `still_save`/`preview_frame`/`inspect_frame` | Missing: `--svg`, `--crop`, `--zoom` and `--ids` (element outlining). Frame PNG export and width-scaled preview work. |
| 43 | `strip [RANGE\|TIMES] -n N` | implemented | `vicp/core/media/qc.py`: `contact_sheet()` (L172) - evenly spaced, labelled tiles; `vicp/core/service.py`: `contact_sheet()` (L764); MCP `contact_sheet` (L333) | Labelled grid implemented; time-range/times-list selection is replaced by even sampling over the asset. |
| 44 | `onion RANGE -n N` | partial | `vicp/core/frame_inspect.py`: `onion_times()` (L105) | Only timestamp planning exists; no blended onion-skin image and no command.|
| 45 | `svg TIME` | partial | `vicp/core/svg_scene.py`: `render()` (L106); `vicp/core/media/skia_canvas.py`: `save_svg()` (L222, Skia backend only, falls back to PNG) | Missing: exporting one timeline frame as an SVG document end to end (no command or service method does it; the compositor rasterises with Pillow/Skia).|
| 46 | `timeline` | partial | `vicp/core/timeline_edit.py`: `summary()` (L103) - fps, size, duration, layers, audio; MCP `timeline_summary` (L686) | Missing: scene frame/second ranges (the `Timeline` model has no scene concept) and a CLI output.|
| 47 | `inspect [RANGE] [--every] [--pops]` | partial | `vicp/core/media/qc.py`: `report()` (L127) - duration window, A/V length, codec/pix_fmt, fps, audio, loudness, true peak, black, freeze, flash; `vicp/core/service.py`: `lint_timeline()` (L105) - poster frame, legibility floor, flash density, layers past the end; `vicp/core/composition_validator.py`: `validate_composition()` (L22) | Missing: missing media/fonts/glyphs against the asset set, text cut by canvas edge (only a legibility floor is checked), NaN transforms, `--pops` one-frame-pop detection, `--every` sampling, and the exit-code contract. |
| 48 | `--json` global flag | partial | `vicp/server/mcp_server.py`: every tool returns JSON (`_jsonable`, L67) | Structured JSON output exists over MCP; there is no CLI `--json` flag and no JSON progress events on stderr (progress lives in the job record).|
| 49 | `--crop`, `--zoom` frame options | missing | none - `inspect_frame()` only accepts a `width` (L753); `reframe_plan`/`reframe` crop the output video, not a frame for detail inspection | No rectangle crop or zoom for inspection.|

## Batch render & scaffolding

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 50 | Batch render example (conference-splash-screen) | partial | `vicp/core/batch_render.py`: `RenderJob` (L12), `BatchPlan` (L24), `plan_batch()` (L72), `partition()` (L102); `vicp/core/render_queue.py`: `RenderQueue` (L22), `plan_queue()` (L56) | Planning and partitioning exist; no batch execution path (neither module is used outside tests) and no example film. |
| 51 | `cargo fframes new` scaffolding | missing | none - `vicp/core/templates.py` is a timeline-slot template library (`TEMPLATES`, `instantiate()` L131), not project scaffolding | Nothing scaffolds a video project/crate with an editor bridge. |
| 52 | `scripts/new-video.sh` bootstrap | missing | none | No bootstrap script for new video projects. |
| 53 | Nightly/release publishing | out-of-scope | upstream CI/crates publishing, not a runtime feature | Not applicable to the Python port; vicp has its own `.github` workflows. |

## Captions & subtitles

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 54 | Captions example | partial | `vicp/core/media/captions.py`: `to_srt` (L40), `to_vtt` (L48), `to_ass` (L61), `CaptionTrack` (L86); `vicp/core/caption_styles.py`: `STYLES`, `to_ass_header` (L108); `vicp/core/caption_edit.py`; MCP `captions_export` (L307), `library_caption_styles` (L891) | The Captions module effects and word highlights exist, but no showcase film ships. |
| 55 | WebVTT parser (`webvtt-parser`) | partial | `vicp/core/film/vtt.py`: `parse_vtt()` (L24) with `<ts>word` word timings; `vicp/core/film/models.py`: `WebVTT`/`WebVTTCue` (L95-L105); `vicp/core/media/captions.py`: `to_vtt()` (L48) | Parsing and writing are implemented; missing the "current cue for frame" lookup (no `get_subtitle_phrase` equivalent).|
| 56 | Caption rendering in SVG | implemented | `vicp/core/media/compositor.py`: `caption_image()` (L583), `frame()` caption placement (L617-L627); `vicp/core/media/captions.py`: `CaptionTrack.active()` (L93) | Captions are drawn as part of the frame (not burned post-hoc) with active-word highlighting. They are rasterised with Pillow rather than emitted as `SvgNode`s - the frame-level contract is met, the SVG-node detail is not.|

## Audio visualization & Lottie

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 57 | Lottie support (feature `lottie`) | missing | none - only `.json` extension classification in `vicp/core/media_dir.py` (L25) | No Lottie player/evaluator. |
| 58 | Audio announce example | missing | none - waveform peaks exist (`vicp/core/waveform.py`), no spectrum visualisation | Example depends on the missing audio-visualisation feature. |
| 59 | Podcast/teej-podcast examples | missing | none | No podcast visualisation example.|

## Examples (ecosystem)

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 60 | hello-world | missing | none - `vicp/core/templates.py` is a timeline-slot template library, not a starter video | No minimal starter example ships. |
| 61 | fframes-intro | partial | `vicp/core/beats.py`: `detect_beats()` (L40), `nearest_beat()` (L75); `vicp/core/music_sync.py` | Beat-grid analysis exists; no launch-video example. |
| 62 | made-of-motion | out-of-scope | depends on shaders (#22) | Needs SkSL/Shadertoy layers. |
| 63 | arm | out-of-scope | depends on 3D (#23); substitute Blender engine | Third-party 3D example. |
| 64 | signal-lab | partial | `vicp/server/mcp_server.py`: `explainer_video` prompt | An explainer prompt exists; no example film. |
| 65 | beta | missing | none | No multi-scene example.|
| 66 | marketing | missing | none | No marketing example.|
| 67 | shaders / neon-triangle / shader-mode | out-of-scope | depends on shaders (#22) | GPU shader examples. |
| 68 | svg-in-3d | out-of-scope | depends on 3D (#23) | Nested SVG inside a 3D monitor. |
| 69 | captions | partial | `vicp/core/media/captions.py`, `vicp/core/caption_styles.py` (see #54) | Caption presets and highlights exist; the example film does not. |
| 70 | audio-announce / podcast / teej-podcast / tiktok | missing | none | Depends on audio visualisation (#19). |
| 71 | lottie | missing | none | Depends on Lottie (#20/#57); no example. |
| 72 | conference-splash-screen | partial | `vicp/core/batch_render.py`: `plan_batch()` (L72), `partition()` (L102) | Batch planning exists; no splash-screen example. |
| 73 | low-poly-art / pixel-memory / anamorphic-video | missing | none | Renderer stress-test and memorial examples do not exist. |

## Preview UX details (from README)

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 74 | Preview timeline layout | missing | none - editor pages have their own layout (`vicp/server/web/templates/*.html`), with no landscape/portrait placement rule | The fframes layout rule is not implemented.|
| 75 | Drag filmstrip to scrub | partial | `vicp/server/web/static/editor_transport.js` scrubber; `edit_timeline.js` arrows | Scrubbing works via the slider; no filmstrip thumbnails and no scene-marker click.|
| 76 | Keyboard shortcuts | partial | `vicp/core/editor_commands.py`: `COMMANDS` (L36) - Space, Shift+Space, S, T, Delete, Ctrl+A, Ctrl+Z, Ctrl+Shift+Z, +, -, Ctrl+E; `vicp/server/web/static/edit_timeline.js`: arrow stepping (L277-L283) | Missing: `[`/`]` scene jump, `,`/`.` frame step and `T` hide timeline (and the fframes keys are not wired in the browser).|
| 77 | VideoToolbox / software decode | out-of-scope | Python substitute: ffmpeg software decode (`vicp/core/media/ffmpeg.py`); hardware *encoders* are supported (`pick_encoder`, L122) | Hardware decode selection belongs to the Rust native player.|
| 78 | Idle decoder release | missing | none - `vicp/core/media/compositor.py`: `_videos` dict is closed only in `close()` (L276-L280) | No idle release or pixel-buffer reuse across frames.|
| 79 | GPU preview draws via Skia | out-of-scope | Python substitute: `preview_frame` server-side render | Needs the native GPU player.|

---

## Next batch (partial/missing rows, ordered by priority)

Priority follows the matrix's P0/P1/P2 column; within a priority, cheap-and-visible first.

### P0 - core parity

1. **#55 WebVTT cue lookup** - add a cue-at-time helper on `WebVTT` (parsing already exists). Tiny, and it closes #17 too.
2. **#17 `get_subtitle_phrase`** - current subtitle line for a frame in `FrameContext`; needs #55.
3. **#30 Ducking `hold`** - one field in `DuckConfig` plus envelope logic; everything else is done.
4. **#41 `render --draft`** - a half-size/fast-preset option on `RenderSpec`; range rendering already works.
5. **#42 frame options `--crop/--zoom/--ids`** - extend `inspect_frame`/`save_still`; `--ids` can outline nodes from the timeline layers.
6. **#11 Text overflow modes** - add `TextAlign`/`TextOverflow` (Clip, Marker) beside `ellipsis()`.
7. **#47 inspect gaps** - missing media/font/glyph scan, canvas-edge text check, NaN transform check, `--pops`, exit codes.
8. **#3 Video trait** - one `Video` protocol (`render_frame`, `define_scenes`, `audio`) over `VideoSpec`/`FrameContext`, plus `get_lottie`.
9. **#8 `timeline!` + `animate_loop`** - declarative track builder and looping sampler over the existing `KeyframeTrack`.
10. **#28 AudioMap fields** - pan/width/offset/rate on tracks and honour `duck_under` in `MixPlan.ffmpeg_filter`.

### P1 - strong value

11. **#26 Skia SVG-tree renderer** - make the compositor render `SvgNode` trees through `SkiaCanvas` and use `SubtreeCache` static pictures (the pieces already exist).
12. **#6 Scene rendering integration** - `render_scenes`/`get_scene_info` over `ScenePlan`, with cross-fades.
13. **#7 Previewer** - a reusable preview object (frame range + shared caches) on top of `Compositor`.
14. **#4 AudioTimestamp** - the five timestamp variants next to `Duration`.
15. **#29 Remaining audio DSP** - shelf EQ, LUFS normalize, mid/side width, tape rate.
16. **#32 Mix analysis extras** - short-term LUFS, per-scene loudness, waveform PNG, tracks-at-time.
17. **#35/#36/#75/#76 Editor UX** - filmstrip thumbnails, scene markers on the timeline, drag-to-scrub, fframes-style keys.
18. **#40/#39 CLI surface** - `--scale`/`--renderer` flags and `onion`/`svg` commands (or document the MCP-only surface).
19. **#13 Media embed** - at least family-based font registration and an audio decode step for `MediaDirectory` entries.
20. **#18 Video reverse** and a per-frame synced-video API on `FrameContext`.
21. **#20/#57 Lottie** - a pure-Python Lottie evaluator (or an optional dependency) feeding `SvgNode`s.
22. **#46 Timeline scenes** - a scene field or derived scene ranges in `Timeline`/`summary`.

### P2 - nice to have

23. **#38 Preview buffer** and **#78 idle decoder release** - performance work around the compositor's media caches.
24. **#19 Audio spectrum visualisation** - spectrum bars from the numpy audio, then the #58/#59/#70 examples.
25. **#44 Onion-skin blend** - render `onion_times` frames into one blended PNG.
26. **#45 Frame-to-SVG export** - serialise a composited frame as SVG (Skia path already has `save_svg`).
27. **#49 Crop/zoom inspection**, **#50 batch execution**, **#51/#52 scaffolding/bootstrap**.
28. **#12 Color type**, **#33 media-probed durations**, and the remaining P2 examples (#60, #64, #65, #66, #69, #72, #73).
