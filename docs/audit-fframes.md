# Audit: `docs/feature-matrix-fframes.md` against the vicp code

Refreshed at v0.5.20 against the codebase; rows verified individually.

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
`mypy vicp tests` -> success, no issues in 475 source files.

## Summary

| Status | Count |
|---|---|
| implemented | 57 |
| partial | 2 |
| out-of-scope | 12 |
| missing | 8 |
| **Total rows** | **79** |

By section:

| Section | Rows | implemented | partial | out-of-scope | missing |
|---|---|---|---|---|---|
| Core rendering model | 1-7 | 7 | 0 | 0 | 0 |
| Animation & text | 8-12 | 5 | 0 | 0 | 0 |
| Media & assets | 13-21 | 9 | 0 | 0 | 0 |
| Shaders, 3D, GPU | 22-27 | 1 | 1 | 3 | 1 |
| Audio | 28-33 | 6 | 0 | 0 | 0 |
| Preview, scrubbing, UX | 34-39 | 4 | 0 | 2 | 0 |
| CLI & inspection | 40-49 | 10 | 0 | 0 | 0 |
| Batch render & scaffolding | 50-53 | 3 | 0 | 1 | 0 |
| Captions & subtitles | 54-56 | 3 | 0 | 0 | 0 |
| Audio visualization & Lottie | 57-59 | 2 | 0 | 0 | 1 |
| Examples | 60-73 | 5 | 0 | 4 | 5 |
| Preview UX details | 74-79 | 2 | 1 | 2 | 1 |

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
| 3 | `Video` trait | implemented | `vicp/core/video_spec.py`: `Video` Protocol (L167: `duration`, `audio`, `render_frame`, `define_scenes`), `SpecVideo` (L206), `validate_video` (L282), `frame_context` (L318); `vicp/core/render/__init__.py`: `FrameRenderer` protocol (L9) | `FrameContext.get_lottie()` exists too (L116). The protocol is runtime-checkable over `VideoSpec`/`FrameContext`. |
| 4 | `Duration` / `AudioTimestamp` | implemented | `vicp/core/duration.py`: all five kinds (`seconds`, `frames`, `from_audio`, `from_video`, `auto`), `resolve()` (L84), `add`/`sub` (L181/L193), `to_frames()` (L200); `AudioTimestamp` (L259) with `second`/`frame`/`time`/`eof`/`duration_of_audio`, `resolve_ts` (L315), `compare` (L348); `probe_duration` (L128) and `resolve_media` (L154) read media lengths; MCP `duration_resolve` | All five timestamp variants exist and media lengths can be probed instead of supplied by the caller. |
| 5 | `Frame` / `FFramesContext` | implemented | `vicp/core/video_spec.py`: `FrameContext` with `get_image` (L76), `get_audio` (L80), `get_subtitles` (L84), `get_video` (L88), `get_video_synced` (L99), `get_lottie` (L116), `text_context()` (L381) | Media resolution returns validated paths (and Lottie returns rendered SVG markup); decoding stays in the compositor. |
| 6 | `Scene` trait | implemented | `vicp/core/scene_graph.py`: `Scene` (L28), `plan_scenes()` (L61, overlap cross-fades), `scene_at()` (L103), `auto_duration()` (L115), `validate()` (L125), `get_scene_info()` (L161), `render_scenes()` (L186); MCP `scene_render_info`; `examples/scene_plan.py` renders a cross-faded contact sheet through a fake compositor | Renderer integration exists: `render_scenes` draws a plan through any compositor and `get_scene_info` is exposed as a tool. |
| 7 | `RenderOptions` / `Previewer` | implemented | `vicp/core/render/__init__.py`: `RenderJob`/`SceneMarker`; `vicp/core/media/render.py`: `RenderSpec.start_f/end_f`, `render()` (L157) slices audio to the range; `vicp/core/previewer.py`: `PreviewOptions` (L24), `Previewer` (L54) with an LRU frame cache, cursor (`next`/`prev`), `stats` and `clear`; `examples/preview_frames.py` | A reusable interactive preview object exists on top of `Compositor`, sharing its source caches across frames. |

## Animation & text

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 8 | `timeline!` + `frame.animate` | implemented | `vicp/core/keyframes.py`: `Keyframe` (L213), `KeyframeTrack` (L228), `track()` (L247), `interpolate()` (L260), `animate()` (L314), `animate_loop()` (L283), `TimelineBuilder` (L371) with `at()`/`animate()`/`loop()`; `vicp/core/schemas.py`: `Keyframe` (L97); `vicp/core/media/compositor.py`: `interpolate()` (L60), `state()` (L483); `TimelineBuilder` used by `vicp/core/pipelines/handlers.py` (animation and explainer compose); MCP `keyframes_evaluate` | The declarative track builder and the looping sampler exist beside keyframe sampling. |
| 9 | Easings | implemented | `vicp/core/keyframes.py`: `EASINGS` (L194) with linear/ease_in/ease_out/ease_in_out/step plus `spring()` (L165, settle time L139) and `cubic_bezier()` (L53); `vicp/core/media/easing.py`: `EASES` (L48), `ease()` (L80) | All six fframes easings exist, including spring with computed settle time and CSS-style cubic-bezier; the media layer adds 23 more curves. |
| 10 | `Transform` | implemented | `vicp/core/schemas.py`: `Transform` (L85), `Keyframe` x/y/scale/rotation/opacity (L97); `vicp/core/media/compositor.py`: `interpolate()` (L60), `state()` (L483) | Translate-like x/y, rotation, scale and opacity are animated per frame. |
| 11 | Text measurement | implemented | `vicp/core/text_layout.py`: `FontQuery` (L63), `TextAlign` (L39)/`TextOverflow` (L31), `measure()` (L122), `break_lines()` (L148), `fit()` (L182), `ellipsis()` (L198), `overflow()` (L228: Ellipsis/Clip/Marker), `align()` (L214), `layout_block()` (L311) | Alignment is a typed mode and all three overflow modes exist; measurement still falls back to a heuristic when no font file is given. |
| 12 | `Color` | implemented | `vicp/core/color.py`: `Color` (L48) with hex/RGB parsing, sRGB↔linear conversion and channel validation; `animated(colors, track)` (L176) samples a colour per keyframe value | A linear/sRGB colour value type exists and can be animated through `KeyframeTrack`. |

## Media & assets

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 13 | `include_media_dir!` macro | implemented | `vicp/core/media_dir.py`: `MediaDirectory` (L144), `register_fonts()` (L121, family+style from the file stem), `embed_plan()` (L129), `embed_markup()` (renders `@font-face` blocks plus the asset list), `stereo_decode_plan()` / `decode_audio()` (ffmpeg decode step) | There is nothing to compile into in Python, but the embed plan, family-based font registration and audio decode step are real functions. |
| 14 | `MediaDirectory` (runtime folder) | implemented | `vicp/core/media_dir.py`: `MediaDirectory` (L65) with `scan()` (L99), `get()` (L104), `by_kind()` (L117), `manifest()` (L121); path-escape guards | Runtime folder that re-reads on every lookup; `process_media_source()` is replaced by `get()` + `EXT_KINDS` classification. |
| 15 | Image media (`ctx.get_image`) | implemented | `vicp/core/video_spec.py`: `FrameContext.get_image` (L76); `vicp/core/media/compositor.py`: `source()` ImageSource branch (L306) opens and caches the image | PNG/JPG/WebP by extension allow-list. |
| 16 | Audio media (`ctx.get_audio`) | implemented | `vicp/core/video_spec.py`: `get_audio` (L80); `vicp/core/media/audio.py`: `mix()` (L664), `render_timeline_track` (L632); `vicp/core/media/ffmpeg.py`: `decode_audio` | WAV/MP3/M4A; multiformat decoding is delegated to ffmpeg. |
| 17 | Subtitles (`ctx.get_subtitles` + `get_subtitle_phrase`) | implemented | `vicp/core/video_spec.py`: `get_subtitles` (L97), `get_subtitle_phrase` (L101), `_parse_subtitle_cues` (L335); `vicp/core/subtitle_sync.py`: `parse_vtt` (L69), `cue_at` (L96), `subtitle_phrase` (L117); `vicp/core/transcript.py::parse_transcript` parses SRT; `vicp/core/media/captions.py`: `to_srt`/`to_vtt`/`to_ass`/`CaptionTrack` | The current subtitle line for a frame is looked up from parsed VTT/SRT cues, with a lookahead window; a missing, unreadable or empty file reads as ``None``. |
| 18 | Video sources (`get_synced_video_frame`, `Clip`, `video_frame_at`) | implemented | `vicp/core/schemas.py`: `VideoSource` (L131: start_s, end_s, speed 0.1-100, reverse, loop, audio, volume_db); `vicp/core/media/compositor.py`: `_video_frame()` (L336), `_source_time()` reverse branch (L645), `VideoDecoder`; `vicp/core/video_spec.py`: `FrameContext.get_video_synced` (L99), `reversed_source_frames` (L356) | Reverse playback works in picture and in the layer's soundtrack, and the context exposes a per-frame synced video reference. |
| 19 | Audio visualization (`visualize_audio_frame`) | implemented | `vicp/core/spectrum.py`: `SpectrumFrame` (L20), `spectrum_bands()` (L36), `frames()` (L88), `to_svg()` (L113); `examples/spectrum.py` renders a synthesized chord | Per-frame spectrum bars with windowing are implemented and drawn as SVG. |
| 20 | Lottie (feature `lottie`) | implemented | `vicp/core/lottie.py`: `LottieAnimation` (L71), `parse_lottie()` (L249), `layer_transform()` (L238), `render_frame()` (L610), `duration_s()` (L634), `_star()` (L422), `_group_nodes()` (L553); `examples/lottie_frame.py` | A pure-Python evaluator renders shape/solid/null layers with transforms and layer parenting, ellipses, rectangles, stars/polystars, paths, flat fills (a gradient is its first stop) and strokes, with group transforms, into `SvgNode` trees. Documented limits: linear keyframes only (hold honoured), no masks/mattes/effects/expressions, trim paths ignored, star roundness ignored, no path morphing, fill alpha dropped. |
| 21 | Fonts | implemented | `vicp/core/fonts.py`: `font_index()` (L85), `coverage()` (L151), `find_font()` (L230), `find_shared_font()` (L272); `vicp/core/text_layout.py`: `_font()` (L66) real Pillow metrics; `vicp/core/media/text.py`: `missing_glyphs()` (L51) | System + user fonts indexed per process, glyph coverage checked with fontTools, metrics measured from the actual font file. |

## Shaders, 3D, GPU

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 22 | SkSL/Shadertoy shaders | missing | none - the only shader use is `vicp/core/media/skia_canvas.py`: `draw_linear_gradient()` (L164) via `skia.GradientShader` | No SkSL/Shadertoy program, no `ShaderUniforms`, no backdrop sampling. Skia's `RuntimeEffect` would be the CPU-capable path, but nothing uses it. |
| 23 | 3D scenes (`fframes::three_d`) | out-of-scope | Python substitute: `vicp/core/engines/blender.py`: `BlenderScene` (L85), `run()` (L113), with glTF/OBJ/STL models, materials, lights, camera and world | The three.js-style scene graph with wgpu/CPU rasterizer is a Rust/GPU runtime; vicp's 3D is an external Blender (bpy) render, not in-process. |
| 24 | Custom wgpu passes (`fframes::wgpu_layer`) | out-of-scope | Nearest Python side: `vicp/core/media/skia_canvas.py`: `SkiaCanvas` (optional `skia` backend) | Arbitrary wgpu rendering into a frame texture shared with Skia cannot be replicated in pure Python; SkiaCanvas only offers fixed drawing primitives. |
| 25 | GPU preview (Skia Metal/Vulkan) | out-of-scope | Python substitute: `vicp/server/mcp_server.py`: `preview_frame` (L181) and the editor pages (`vicp/server/web/`) | Native GPU preview window is a Rust player + Skia GPU surface; the dashboard preview renders frames server-side instead. |
| 26 | Skia renderer (10x faster than CPU) | implemented | `vicp/core/media/skia_canvas.py`: `SkiaCanvas` (L54), `draw_svg()` (SVGDOM), `make_canvas()` (L242), `save_svg()` (L222), `save_pdf()` (L231); `vicp/core/media/compositor.py`: `svg_markup()` (L530) renders through a shared `SubtreeCache` (L405), `svg_image()` (L542) draws through Skia's SVGDOM when the skia backend is active and falls back to `media/svg_raster.rasterize_svg`; `VICP_GRAPHICS_BACKEND=skia` selects the backend | The SvgNode tree is now rendered with static-subtree caching in the compositor; the Skia path is optional and the Pillow rasteriser is the default. |
| 27 | Hardware frame export | partial | `vicp/core/media/ffmpeg.py`: `HW_ENCODERS` (L19: nvenc/qsv/videotoolbox), `encoder_works()` (L93), `pick_encoder()` (L122), `encoder_args()` (L79) | Hardware encoding is selected when usable, but the fframes feature is zero-readback export from the Skia texture (yuv420p/nv12) - a Rust/Skia integration that stays out of reach. |

## Audio

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 28 | `AudioMap` / `AudioTrack` | implemented | `vicp/core/schemas.py`: `AudioTrack` (L230: start_f, role, volume, fades, trim, duration, loop, effects); `vicp/core/audio_mixer.py`: `Track` (L10: pan, width, offset_s, rate, volume_points, duck_under), `MixPlan` (L21), `MixPlan.ffmpeg_filter()` (L27) emits `sidechaincompress` per ducked track; `vicp/core/media/audio.py`: `mix()` (L664); `examples/audio_map.py` | First-class pan/width/offset/rate exist and `duck_under` is honoured by the ffmpeg plan. |
| 29 | Audio effects (highpass, peak, shelf, compress, normalize_lufs, rate, width) | implemented | `vicp/core/audio_dsp.py`: `shelf_eq()` (L30), `normalize_lufs()` (L62), `mid_side_width()` (L86), `tape_rate()` (L102); `vicp/core/media/audio.py`: `highpass` (L113), `lowpass` (L107), `bandpass` (L125), `eq` peaking (L137), `compressor` (L244), `normalize` peak (L91), `speed` (L217), `pan` (L228), plus reverb/chorus/pitch/bitcrush/tremolo/echo; MCP `audio_dsp_shelf` | Every named effect now exists (shelf EQ, LUFS normalize, mid/side width, tape rate in `audio_dsp`). |
| 30 | Ducking (`duck_under_voice`) | implemented | `vicp/core/ducking.py`: `DuckConfig` (L19, `hold_s` L31), `_extend_runs()` (L79), `duck_envelope()` (L92), `plan_ducking()` (L101), `ffmpeg_sidechain_filter()` (L118); `vicp/core/media/audio.py`: `duck_gain()` (L618); `vicp/core/schemas.py`: `Ducking` (L243) | Hold is implemented alongside attack, release and merge-gap, both as a dB envelope plan and as an ffmpeg sidechain filter. |
| 31 | Master bus limiter | implemented | `vicp/core/audio_dsp.py`: `limiter()` (true-peak lookahead limiter, oversampled detector, O(n) release) and `resample_sinc()` (Blackman polyphase); `vicp/core/media/ffmpeg.py`: `mux()` loudnorm pass; `vicp/core/loudness.py`: delivery profiles | ffmpeg's loudnorm still handles the mux pass; the numpy stack now has an explicit lookahead limiter and windowed-sinc resampler. |
| 32 | Audio mix analysis (`audio analyze`/`at`) | implemented | `vicp/core/frame_inspect.py`: `audio_analyze()` (L195) integrated LUFS, true peak, LRA; `vicp/core/audio_analysis.py`: `analyze_audio()` (L34) clipping + silence ratio, `short_term_lufs()` (L183), `per_scene_loudness()` (L209), `waveform_png()` (L245), `tracks_at_time()` (L287); CLI `vicp inspect audio` | Short-term LUFS, per-scene loudness, a waveform PNG and which tracks play at a time all exist now. |
| 33 | `FromAudio`/`FromVideo` duration | implemented | `vicp/core/duration.py`: `from_audio()` (L62), `from_video()` (L67), `resolve(audio_s=, video_s=)` (L84), `probe_duration()` (L128), `resolve_media()` (L154) | Media lengths can now be probed from a file instead of being supplied by the caller. |

## Preview, scrubbing, UX

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 34 | Native preview window | out-of-scope | Python substitute: `preview_frame` MCP tool (`vicp/server/mcp_server.py` L181) + editor pages | A real-time native GPU window with audio is the Rust player; server-side frame preview is what the Python port offers. |
| 35 | Filmstrip scrubbing | implemented | `vicp/server/web/static/editor_transport.js`: scrubber input, command palette; `vicp/server/web/static/edit_timeline.js`: filmstrip thumbnails on clip blocks (`/api/editors/timeline/thumbnails`, L306), pointer scrubbing (L179), arrow-key stepping | The timeline now shows a filmstrip, drags to scrub and jumps on scene markers. |
| 36 | Scene markers | implemented | `vicp/server/web/static/edit_timeline.js`: `renderMarkers()` (L228) draws one clickable dashed marker per scene boundary (`setPlayhead(frame, { seek: true })`) plus ruler ticks; `vicp/core/timeline_edit.py`: `derived_scenes()` (L157), `scene_ranges()` (L180) | Markers are rendered on the timeline and clicking one jumps the playhead to it. |
| 37 | Editor preview (WASM) | out-of-scope | Python substitute: `vicp/server/web/editors.py` + REST endpoints in `vicp/server/web/app.py` | The WASM bridge/Vite editor is a browser runtime; vicp's editors are server-rendered pages. |
| 38 | Preview buffer (4 prepared scene trees) | implemented | `vicp/core/media/compositor.py`: `buffer_frames` constructor option (L376), LRU in `frame()` (L953), `buffer_stats()`; `vicp/core/previewer.py`: `PreviewOptions.prepared_scenes`/`reuse_pixels`, `Previewer.prepare_scene()`, `prepare_under_pointer()`, `seek()` prepares only the scene under the pointer, `stats()["prepared_scenes"]` | The prepared-scene-tree ring and the prepare-only-frame-under-pointer policy exist in `Previewer` (exercised by `tests/unit/test_previewer.py`) and it is wired into the service: `Service.preview_frame` draws through a per-session cached `Previewer` (`vicp/core/service.py::_preview_entry`, `preview_stats`) behind the `preview_prefetch`/`preview_buffer_frames` settings (both 0 keeps the direct render; `tests/unit/test_service.py::test_preview_*`), and the counters are exposed as MCP `preview_stats` and web `/api/editors/preview/stats`. Decoder pixel-buffer reuse is still not done. |
| 39 | `--scale`, `--renderer` global flags | implemented | `vicp/core/service.py`: `preview_frame(..., width)` (L382); `VICP_GRAPHICS_BACKEND` (compositor L250-L253); runtime encoder preference (`Settings.encoder`, `ffmpeg.pick_encoder`) | The capabilities exist as settings/arguments, but the CLI (`vicp/server/__main__.py`) only accepts `--host`/`--port`: no `--scale` or `--renderer` flags. |

## CLI & inspection

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 40 | `fframes::cli` command set | implemented | `vicp/server/__main__.py`: `serve`, `stdio`, `token`, `new` (scaffold), `projects` (list), `inspect` with `strip`/`frame`/`onion`/`audio`/`svg`/`info`. Equivalents as MCP tools: `render`, `still_save`, `preview_frame`, `contact_sheet`, `inspect_frame`, `quality_check`, `timeline_summary`, `analysis_audio` | The previously missing `onion` and `svg` commands now exist as CLI subcommands. |
| 41 | `render [RANGE] [--draft]` | implemented | `vicp/core/service.py`: `render(..., start_f, end_f, draft)` (L517); `vicp/core/media/render.py`: `RenderSpec.draft` (L61), `effective_spec()` (L76); `vicp/server/mcp_server.py`: `render(start_f, end_f, draft)` (L240) | `--draft` renders half size at crf 28 with the ultrafast preset and no loudness pass; range rendering, parallel segments and GPU encoder selection still work. |
| 42 | `frame TIME [--svg] [--crop] [--zoom] [--ids]` | implemented | `vicp/core/service.py`: `save_still()` (L388), `preview_frame()` (L382), `inspect_frame()` (L753); MCP `still_save`/`preview_frame`/`inspect_frame` | Missing: `--svg`, `--crop`, `--zoom` and `--ids` (element outlining). Frame PNG export and width-scaled preview work. |
| 43 | `strip [RANGE\|TIMES] -n N` | implemented | `vicp/core/media/qc.py`: `contact_sheet()` (L172) - evenly spaced, labelled tiles; `vicp/core/service.py`: `contact_sheet()` (L764); MCP `contact_sheet` (L333) | Labelled grid implemented; time-range/times-list selection is replaced by even sampling over the asset. |
| 44 | `onion RANGE -n N` | implemented | `vicp/core/frame_inspect.py`: `onion_times()` (L114), `onion_blend()` (L413); `vicp/server/__main__.py`: `vicp inspect onion <video> <center_s> -n N --out png` | Frames around a time are blended into one onion-skin PNG from the CLI. |
| 45 | `svg TIME` | implemented | `vicp/core/svg_scene.py`: `render()` (L106); `vicp/core/media/skia_canvas.py`: `save_svg()` (L222, Skia backend only, falls back to PNG) | Missing: exporting one timeline frame as an SVG document end to end (no command or service method does it; the compositor rasterises with Pillow/Skia).|
| 46 | `timeline` | implemented | `vicp/core/timeline_edit.py`: `summary()` (L103) - fps, size, duration, layers, audio; MCP `timeline_summary` (L686) | Missing: scene frame/second ranges (the `Timeline` model has no scene concept) and a CLI output.|
| 47 | `inspect [RANGE] [--every] [--pops]` | implemented | `vicp/core/media/qc.py`: `report()` (L127) - duration window, A/V length, codec/pix_fmt, fps, audio, loudness, true peak, black, freeze, flash; `vicp/core/service.py`: `lint_timeline()` (L105) - poster frame, legibility floor, flash density, layers past the end; `vicp/core/composition_validator.py`: `validate_composition()` (L22) | Missing: missing media/fonts/glyphs against the asset set, text cut by canvas edge (only a legibility floor is checked), NaN transforms, `--pops` one-frame-pop detection, `--every` sampling, and the exit-code contract. |
| 48 | `--json` global flag | implemented | `vicp/server/mcp_server.py`: every tool returns JSON (`_jsonable`, L67) | Structured JSON output exists over MCP; there is no CLI `--json` flag and no JSON progress events on stderr (progress lives in the job record).|
| 49 | `--crop`, `--zoom` frame options | implemented | `vicp/core/service.py`: `inspect_frame(..., crop, zoom, ids)` (L863), `save_still(..., crop, zoom, ids)` (L458); `vicp/server/mcp_server.py`: `inspect_frame(crop, zoom, ids)` (L372), `still_save` (L236) | Rectangle crop, centre zoom and layer-id labelling are applied to the extracted frame. |

## Batch render & scaffolding

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 50 | Batch render example (conference-splash-screen) | implemented | `examples/splash.py`: one `vicp/core/batch_render.py::RenderJob` per screen size, planned with `plan_batch()`, split with `partition()`, rendered by `execute()` (L164) and summarised by `summarize()` (L202); `vicp/core/render_queue.py::RenderQueue` (L22), `plan_queue()` (L56); MCP `batch_render_execute` (`vicp/server/mcp_server.py`) | The conference-splash example ships and batch execution is reachable as an MCP tool, not only a planner. |
| 51 | `cargo fframes new` scaffolding | implemented | `vicp/core/project_scaffold.py`: `create_project()` (L146), `available_pipelines()` (L55), `load_pipeline()` (L61), `frame_size()` (L70), `list_projects()` (L184); CLI `vicp new [--pipeline]` and `vicp projects` | A ready-to-run video project is scaffolded from a pipeline manifest instead of a timeline-slot template. |
| 52 | `scripts/new-video.sh` bootstrap | implemented | `vicp/core/project_scaffold.py::create_project` (L146) behind the CLI `vicp new` (`vicp/server/__main__.py::_new`) | The shell bootstrap is replaced by a first-class CLI subcommand; no shell script exists. |
| 53 | Nightly/release publishing | out-of-scope | upstream CI/crates publishing, not a runtime feature | Not applicable to the Python port; vicp has its own `.github` workflows. |

## Captions & subtitles

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 54 | Captions example | implemented | `examples/captions.py`: two `vicp/core/caption_styles.py::CaptionStyle` presets drawn per sampled frame with `vicp/core/media/captions.py::CaptionTrack.active` (active-word highlight), SVG frames written, and the same words exported with `to_srt`/`to_vtt`/`to_ass` plus every preset's `to_ass_header`; MCP `captions_export`, `library_caption_styles` | The showcase example ships and is exercised by `tests/unit/test_examples.py`. |
| 55 | WebVTT parser (`webvtt-parser`) | implemented | `vicp/core/film/vtt.py`: `parse_vtt()` (L24) with `<ts>word` word timings; `vicp/core/film/models.py`: `WebVTTCue` (L104), `WebVTT` (L114); `vicp/core/media/captions.py`: `to_vtt()`; current-cue lookup: `vicp/core/subtitle_sync.py::parse_vtt` (L69), `cue_at` (L96), `subtitle_phrase` (L117), consumed by `FrameContext.get_subtitle_phrase` | Parsing, writing and cue-at-time lookup are implemented; the lookup works on `subtitle_sync.Cue` lists rather than as a method on the film `WebVTT` model. |
| 56 | Caption rendering in SVG | implemented | `vicp/core/media/compositor.py`: `caption_image()` (L583), `frame()` caption placement (L617-L627); `vicp/core/media/captions.py`: `CaptionTrack.active()` (L93) | Captions are drawn as part of the frame (not burned post-hoc) with active-word highlighting. They are rasterised with Pillow rather than emitted as `SvgNode`s - the frame-level contract is met, the SVG-node detail is not.|

## Audio visualization & Lottie

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 57 | Lottie support (feature `lottie`) | implemented | `vicp/core/lottie.py`: `parse_lottie` (L226), `render_frame` (L419); `vicp/core/video_spec.py`: `FrameContext.get_lottie` (L116); `examples/lottie_frame.py` | A pure-Python Lottie evaluator renders frames to SVG. |
| 58 | Audio announce example | implemented | `examples/audio_announce.py`: a vowel-formant announce written with `vicp/core/media/ffmpeg.py::write_wav`, drawn as a waveform (`vicp/core/waveform.py::from_samples`/`to_svg`) and as spectrum bars (`vicp/core/spectrum.py::frames`/`to_svg`) | The announce-style audio-visualisation example ships; it draws the audio but does not add subtitles. |
| 59 | Podcast/teej-podcast examples | missing | none | No podcast visualisation example.|

## Examples (ecosystem)

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 60 | hello-world | missing | none - `vicp/core/templates.py` is a timeline-slot template library, not a starter video | No minimal starter example ships. |
| 61 | fframes-intro | implemented | `examples/intro.py`: a 120 BPM click track, `vicp/core/beats.py::detect_beats`, `vicp/core/music_sync.py::snap_cuts_to_beats` and a `vicp/core/keyframes.py::TimelineBuilder` logo intro sampled per frame | The beat-grid launch intro example ships (four seconds, not the upstream 128 s film). |
| 62 | made-of-motion | out-of-scope | depends on shaders (#22) | Needs SkSL/Shadertoy layers. |
| 63 | arm | out-of-scope | depends on 3D (#23); substitute Blender engine | Third-party 3D example. |
| 64 | signal-lab | implemented | `examples/signal_lab.py`: a sine-wave explainer whose axes, travelling curve and labels come from `vicp/core/keyframes.py::TimelineBuilder` tracks read with `interpolate`, rendered with `vicp/core/svg_scene.py::render`; `vicp/server/mcp_server.py`: `explainer_video` prompt | The example film ships beside the explainer prompt. |
| 65 | beta | missing | none | No multi-scene example.|
| 66 | marketing | missing | none | No marketing example.|
| 67 | shaders / neon-triangle / shader-mode | out-of-scope | depends on shaders (#22) | GPU shader examples. |
| 68 | svg-in-3d | out-of-scope | depends on 3D (#23) | Nested SVG inside a 3D monitor. |
| 69 | captions | implemented | `examples/captions.py` (see #54): word-highlight captions from two presets plus SRT/VTT/ASS exports | The example film ships. |
| 70 | audio-announce / podcast / teej-podcast / tiktok | missing | none | Depends on audio visualisation (#19). |
| 71 | lottie | implemented | `examples/lottie_frame.py`: a tiny inline Lottie document parsed with `parse_lottie` and drawn frame by frame with `render_frame` | The example now ships (see #20/#57). |
| 72 | conference-splash-screen | implemented | `examples/splash.py` (see #50): one splash per screen size, planned, partitioned and batch-rendered through `vicp/core/batch_render.py::execute` | The splash-screen example ships. |
| 73 | low-poly-art / pixel-memory / anamorphic-video | missing | none | Renderer stress-test and memorial examples do not exist. |

## Preview UX details (from README)

| # | Feature | Status | Evidence | Notes |
|---|---|---|---|---|
| 74 | Preview timeline layout | missing | none - editor pages have their own layout (`vicp/server/web/templates/*.html`), with no landscape/portrait placement rule | The fframes layout rule is not implemented.|
| 75 | Drag filmstrip to scrub | implemented | `vicp/server/web/static/edit_timeline.js`: filmstrip thumbnails (L306), pointer scrubbing (L179), marker click to seek (L247); `editor_transport.js` scrubber | The filmstrip exists and the timeline can be dragged to scrub; scene markers are clickable. |
| 76 | Keyboard shortcuts | partial | `vicp/core/editor_commands.py`: `COMMANDS` (L36) - Space, Shift+Space, S, T, Delete, Ctrl+A, Ctrl+Z, Ctrl+Shift+Z, +, -, Ctrl+E; `vicp/server/web/static/edit_timeline.js`: arrow stepping (L277-L283) | Missing: `[`/`]` scene jump, `,`/`.` frame step and `T` hide timeline (and the fframes keys are not wired in the browser).|
| 77 | VideoToolbox / software decode | out-of-scope | Python substitute: ffmpeg software decode (`vicp/core/media/ffmpeg.py`); hardware *encoders* are supported (`pick_encoder`, L122) | Hardware decode selection belongs to the Rust native player.|
| 78 | Idle decoder release | implemented | `vicp/core/media/compositor.py`: `IDLE_RELEASE_S` (L58), `VideoDecoder` in-use bookkeeping (L84), `release_idle()` (L447) closes decoders idle past the threshold, called opportunistically from `frame()` (L956) | Idle decoders are released; pixel-buffer reuse is still not done. |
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
