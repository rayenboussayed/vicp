# Feature Matrix: fframes/fframes → vicp

Source: GitHub upstream https://github.com/dmtrKovalenko/fframes (crates.io `fframes` 1.4.2), analyzed via the GitHub tree API (2828 entries), raw source files fetched for core crates (`fframes`, `svgr-macro`, `fframes-skia-renderer`, `fframes-media`, `fframes-three-d`, `fframes-native-player`, `fframes-editor-controller`) and the `skills/fframes-video` reference docs; partial shallow clone at `/tmp/opencode/refs/fframes` (network-limited). License: MIT (`LICENSE.txt`). All rows inherit license MIT.

## Legend

- **Priority**: P0 = core parity / must-have; P1 = strong value, schedule next; P2 = nice-to-have / ecosystem.
- **vicp mapping**: existing vicp capability or gap.
- **Deps**: upstream/runtime dependencies.
- **Python-only note**: fframes is originally Rust, but vicp replicates its contract in pure Python + Skia (`skia-python`) so no Rust toolchain is required. GPU acceleration comes from Skia's GL backend (optional `graphics` extra).

## Status update (v0.5.20)

v0.5.20 added automatic artifact-schema validation of each pipeline stage's output before its checkpoint write (`validate_artifacts` in `pipelines/runner.py`), opt-in remote asset stills (`remote_assets: true` with a provider key, falling back to local PNGs and recording `asset_source` / `remote_error`), CLI JSON progress events (`--json-events` on stderr while `--json` stays alone on stdout), an append-only checkpoint history archive that removes the O(n²) rewrite, and another perf/memory expansion.

v0.5.19 added plugin-declared agent skills (`register_plugin_skills` in `agent_skills.py`, the `plugin_skills` MCP tool), publishing through a plugin connector, Backlot new-project creation, deeper pipeline stages, an audit refresh and another perf/memory expansion.

v0.5.18 added the nine blend modes in the compositor (`media/blend.py`, with the `blend_mode` layer alias), artifact validation across all 19 pipeline manifests, the actions and connector MCP tools with an e2e suite, and another perf/memory expansion.

v0.5.17 added pixel chroma keying (`chroma_key.apply_key` behind the `chroma` effect), blend modes (`media/blend.py`), explainer voice-over stages, four more provider endpoints, the actions and connector tools (`actions_list`, `actions_invoke`, `connector_call`) and another perf/memory expansion.

v0.5.16 added the SVG rig player (`rig_player.py`), CSS keyframes on clip time, the rendered grade LUT, a color_grade ingest fix and another perf/memory expansion.

v0.5.13-0.5.15 added film import tools, a NOAA stock client, deeper pipeline stages, canvas-to-timeline and colour wheels, then the actions framework (`actions.py`), plugin tool dispatch (`plugin_tools`, `plugin_tool_call`), overrides on render, screening interactions, edit crop/grade/captions/voice-over and another perf/memory expansion.

v0.5.12 added the explainer publish stage, film CSS interpretation, the screening preview player, the job event log (`job_events.py`), the film.html import endpoint and another perf/memory expansion.

v0.5.11 added the MCP connector client (`mcp_client.py`, moved into `vicp/server/`), the preview stats surface (`preview_stats`), Lottie shapes and another perf/memory expansion.

v0.5.10 added service previewer wiring, film track captions and override import, pitch-preserving audio speed, the Backlot replay scrubber and another perf/memory expansion.

v0.5.9 added real pipeline asset renders, canvas generate PNGs and a further expanded perf/memory test suite.

v0.5.7-0.5.8 added the local video generation path (`local_video_gen.py`), the lipsync renderer (`lipsync_render.py`), frame captioning, the MCP capture / lipsync / local-gen tools (`screen_record`, `lipsync_render`, `local_video_generate`), avatar lipsync compose, 21 video providers, manifest artifact validation and the service proxy.

v0.5.5-0.5.6 added the page-protocol renderer (`page_render.py`), the plugin service surface (`plugin_services`, `plugin_connectors`, `plugin_service_find`), Pexels/Pixabay/Unsplash stock clients, the framework-smoke pipeline, semantic search, the Atlas Cloud client, face reframe tools, screen capture and YAML configuration.

v0.5.4 added workbench hosting in the plugin runtime, the keyless stock clients (`stock_fetch.py`), Backlot events (`events.py`) and an expanded perf/memory test suite.

v0.5.0 added the provider engine (`generate` / `engine_status`), the plugin runtime host surface (`plugin_runtime_*` MCP tools), real compose renders across pipelines and the edit import UI.

v0.4.98-0.4.99 added the expanded CLI surface, a lookahead limiter and sinc resampler, the prepared-scene buffer and more examples.

v0.4.96-0.4.97 added EDL/FCPXML import, 3D tilt transform, canvas node versions/groups, matting quality modes, 6 MCP tools, 12 provider clients, 4 examples and expanded e2e/perf/memory tests.

Latest releases added the plugins UI and version-history UI, project scaffolding, artifact schema validation, provider routing and a provider HTTP client, and more examples.

The per-row notes below are historical (written at analysis time). Current mapping of the fframes feature set onto vicp:

**Implemented**
- SVG tree + macro equivalent: `vicp/core/svg_scene.py` (`SvgNode` tree, `svg/rect/circle/text/group/path` factories, XML-escaped `render()`, recursive `validate()`) - the Python analog of the Rust SVG tree and `svgr!` DSL.
- Video/timeline model: `vicp/core/schemas.py` (`Timeline`, `Layer`, sources) plus `vicp/core/film/` (film parser) and `vicp/core/film_html.py` (film.html import/export).
- Keyframe animation + easings: `vicp/core/keyframes.py` (`Keyframe`, `KeyframeTrack`, linear/ease-in/out/in-out/step, `interpolate`, `animate`).
- Text and typography: `vicp/core/typography.py` (text animations, stagger, word times), `vicp/core/fonts.py`.
- CLI-equivalent inspection: `vicp/core/frame_inspect.py` (probe, strip times, onion times, frame extraction, contact sheet, ebur128 audio analyze) mirrors `fframes strip/frame/onion/audio analyze`.
- Batch rendering: `vicp/core/batch_render.py` (RenderJob, BatchPlan, partition across workers).
- Preview/playback: `vicp/core/playback.py`; rendering: `vicp/core/render.py` (parallel segments, GPU encoder, loudness).
- Media/assets: `vicp/core/media.py`, `assets.py`, `catalog.py`, `stock_*` modules.

**Remaining (incremental)**
- Spring easing and cubic-bezier curves (fframes `Spring { mass, stiffness, damping }`) - the current easing set is cubic only.
- Richer `Duration` kinds (`FromAudio`, `FromVideo`, `Auto`) - vicp uses frames everywhere.
- Static-subtree hashing/caching across frames - not yet exploited by the renderer.

---

## Core rendering model

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 1 | Rust SVG tree per frame | Deterministic `Svgr` returned by `Video::render_frame(frame, ctx)`; runs per frame on threads, no I/O/panics | vicp compositor is frame-index based; SVG-tree intermediate enables static-subtree caching | P0 | Rust, tiny-skia/Skia |
| 2 | `svgr!` macro | SVG DSL with Rust interpolation; attributes accept `{expr}`; static subtrees (no `{}`) get compile-time `static_hash` cached across frames | vicp has no template DSL; Python `svgr`-equivalent + hashing unlocks frame caching | P0 | svgr-macro |
| 3 | `Video` trait | `FPS`, `WIDTH`, `HEIGHT`, `BACKGROUND_COLOR`, `duration()`, `audio()`, `render_frame()`, `define_scenes()` | vicp has no single video abstraction; closest is timeline JSON + renderer | P0 | core crate |
| 4 | `Duration` / `AudioTimestamp` | `Seconds`, `Frames`, `FromAudio`, `FromVideo`, `Auto` with `+`/`-`; timestamps `Second`, `Frame`, `Time`, `Eof`, `DurationOfAudio` | vicp timeline uses frames; could adopt richer duration kinds | P1 | core |
| 5 | `Frame` / `FFramesContext` | Per-frame index/seconds, media resolution (`get_image`, `get_audio`, `get_subtitles`, `get_video`, `get_lottie`), scene info, text helpers | vicp frame context implicit in renderer; exposing enables per-frame media | P1 | core |
| 6 | `Scene` trait | Split long videos into scenes on timeline; `Overlap` cross-fades; `ctx.render_scenes`, `get_scene_info`; `Duration::Auto` sums scenes | vicp tracks/clips are flat; no scene concept | P1 | core |
| 7 | `RenderOptions` / `Previewer` | Fonts/images/caches kept between frames; `frame_range` renders part with matching audio | vicp render jobs support cancel/status; range render gap | P1 | core |

## Animation & text

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 8 | `timeline!` + `frame.animate` | Keyframe animation sampled at frame time; `at start [=> end \| , duration d], animate from => to, easing`; `animate_loop` wraps time | vicp motion uses enter/idle/exit; keyframe timeline more expressive | P0 | core |
| 9 | Easings | `Linear`, `EaseIn`, `EaseOut`, `EaseInOut`, `CubicBezier`, `Spring { mass, stiffness, damping }` (spring computes settle time) | vicp motion presets; could adopt spring + cubic-bezier | P1 | core |
| 10 | `Transform` | translate/rotate/scale primitives animated as values | vicp transform JSON (x,y,scale,rotation) | P1 | core |
| 11 | Text measurement (`text_width`, `text_fit`, `text_break_lines`) | Deterministic font metrics from font files; `FontQuery`, `TextAlign`, `TextOverflow` (Ellipsis/Clip/Marker) | vicp no text layout engine; captions positioned manually | P0 | fframes-media (fonts) |
| 12 | `Color` | sRGB/linear color values usable as animatable attributes | vicp color strings | P2 | core |

## Media & assets

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 13 | `include_media_dir!` macro | Embeds a folder into binary; fonts registered by family; audio decoded to mono at compile time (`stereo` option) | vicp no asset embedding; assets on disk | P1 | media-dir-macro |
| 14 | `MediaDirectory` (runtime folder) | Runtime media folder for large/changing files (video sources); `process_media_source()` | vicp assets dir + media catalog | P1 | fframes-media |
| 15 | Image media (`ctx.get_image`) | PNG/JPG embedded or runtime images | vicp media assets | P0 | image decoders |
| 16 | Audio media (`ctx.get_audio`) | MP3/WAV/FLAC/AAC/OGG/M4A decoded to mono/stereo | vicp audio array | P0 | ffmpeg |
| 17 | Subtitles (`ctx.get_subtitles` + `get_subtitle_phrase`) | WebVTT parsing; current cue for frame | vicp `captions_export` (SRT/VTT/ASS) | P0 | webvtt-parser |
| 18 | Video sources (`get_synced_video_frame`, `Clip`, `video_frame_at`) | Synced video frames, clip ranges, speed, reverse, looping, freeze frames, per-clip decoders | vicp no video-as-source in frames; gap | P1 | ffmpeg (libav) |
| 19 | Audio visualization (`visualize_audio_frame`) | Spectrum bars for current frame (sample size, window, smoothing) | vicp no audio viz; gap | P2 | fframes-media |
| 20 | Lottie (feature `lottie`) | `.json` Lottie files as media; velato evaluates per frame and draws as `svgr!` vector graphics on every backend/editor | vicp no Lottie support | P1 | velato |
| 21 | Fonts | Measured from font files; system fonts dev-only; ship fonts in `media/` for reproducibility | vicp fonts CSS-based; deterministic metrics gap | P1 | fframes-media |

## Shaders, 3D, GPU

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 22 | SkSL/Shadertoy shaders (`fframes::Shader`) | GPU shader layers on Skia backend; `ShaderUniforms` (float/color/image); built-ins iResolution/iTime/iFrame; backdrop sampling | vicp no shader layers; gap | P1 | Skia backend |
| 23 | 3D scenes (`fframes::three_d`) | three.js-style scene graph: PBR, clearcoat, HDR env, soft shadows, reflections, transparency, glows, particles, fog, DoF, motion blur, bloom, ACES; glTF/STL; CPU rasterizer or wgpu | vicp 3D only via Blender; in-process 3D gap | P1 | fframes-three-d, wgpu |
| 24 | Custom wgpu passes (`fframes::wgpu_layer`) | Arbitrary wgpu rendering into a frame texture shared with Skia (Vulkan) | vicp no custom GPU passes | P2 | wgpu, Skia vulkan |
| 25 | GPU preview (Skia Metal/Vulkan) | Real-time native preview window draws each scene through Skia into drawable/swapchain | vicp preview dashboard-based; native GPU preview gap | P2 | fframes-native-player, Skia |
| 26 | Skia renderer (10x faster than CPU) | Walks `svgr!` tree directly, caches static subtrees as pictures; 10x faster than tiny-skia CPU backend on 1080p | vicp uses ffmpeg/pyo; performance gap | P1 | fframes-skia-renderer |
| 27 | Hardware frame export | Encoder reads Skia texture directly (VideoToolbox/Vulkan Video) with no readback when pixel_format yuv420p/nv12 | vicp GPU encoder path (NVENC/VideoToolbox) analogous | P1 | ffmpeg, Skia |

## Audio

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 28 | `AudioMap` / `AudioTrack` | Place files on timeline with gain dB, fade in/out, pan, ducking, offsets, rate, width, per-track effects | vicp audio array + audio_effects | P0 | fframes-media |
| 29 | Audio effects (highpass, peak, shelf, compress, normalize_lufs, rate, width) | Per-track DSP: Butterworth highpass, peak EQ, shelves, compressor, LUFS normalize, tape-style rate, mid/side width | vicp audio_effects (fade/duck/eq) partial; DSP gap | P1 | core |
| 30 | Ducking (`duck_under_voice`) | Lowers a track by 12 dB while any voice track plays, with attack/hold/release/merge_gap | vicp audio ducking | P0 | core |
| 31 | Master bus limiter | -1 dBFS lookahead limiter on master; resampling to mix rate via windowed sinc | vicp loudness normalization (LUFS) | P1 | core |
| 32 | Audio mix analysis (`audio analyze`/`at`) | Integrated/short-term LUFS, true peak, clipping, silent ranges, per-scene loudness, waveform PNG, tracks playing at time | vicp `quality_check` (loudness) partial | P1 | ffmpeg/analysis |
| 33 | `FromAudio`/`FromVideo` duration | Duration inferred from audio/video metadata | vicp no auto-duration from media | P2 | fframes-media |

## Preview, scrubbing, UX

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 34 | Native preview window (`fframes_native_player::play`) | Real-time GPU window with audio; blocks until closed; `preview [TIME] [--paused] [--mute]` | vicp dashboard preview; native window gap | P2 | fframes-native-player |
| 35 | Filmstrip scrubbing | Drag filmstrip to scrub; click scene marker to pause on first frame; `[`/`]` jump scenes; `,`/`.` step frame; Space play/pause; `T` hide timeline | vicp frame scrub via dashboard; UX gap | P1 | editor (ReScript/React) |
| 36 | Scene markers | Clickable scene markers on timeline; per-scene first-frame pause | vicp no scene markers; gap | P1 | core/editor |
| 37 | Editor preview (WASM) | `editor/editor-bridge` WASM bridge plugs a Video into the web editor for live preview; `just run` builds WASM + Vite dev server | vicp dashboard analog; WASM preview gap | P2 | wasm-bindgen, Vite |
| 38 | Preview buffer (4 prepared scene trees) | Default buffer holds up to 4 prepared scene trees; only frame under pointer prepared while dragging; decoders reuse pixel buffers | vicp no such caching; performance gap | P2 | core |
| 39 | `--scale`, `--renderer` global flags | Scale output; choose cpu/skia-cpu/gpu per run | vicp render options partial | P1 | cli |

## CLI & inspection

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 40 | `fframes::cli` command set | `render [RANGE]`, `frame`, `strip`, `onion`, `svg`, `timeline`, `inspect`, `audio`, `preview` | vicp has render/inspect/contact_sheet; many gaps | P1 | clap, ffmpeg |
| 41 | `render [RANGE] [--draft]` | Render whole video or range; `--draft` = half size + fastest preset | vicp `render` (parallel segments, GPU encoder) | P0 | ffmpeg |
| 42 | `frame TIME [--svg] [--crop] [--zoom] [--ids]` | PNGs of single frames; crop/zoom; `--ids` outlines/labels elements with id | vicp `inspect_frame`, `still_save` | P0 | renderer |
| 43 | `strip [RANGE\|TIMES] -n N` | Labelled contact sheet of evenly spaced frames | vicp `contact_sheet` | P0 | renderer, ffmpeg |
| 44 | `onion RANGE -n N` | Frames blended into one image showing movement path | vicp no onion-skin; gap | P2 | renderer |
| 45 | `svg TIME` | Frame as SVG after conversion | vicp no SVG export; gap | P2 | renderer |
| 46 | `timeline` | Size, fps, scenes with frame/second ranges, audio tracks | vicp `inspect_frame` partial | P1 | core |
| 47 | `inspect [RANGE] [--every] [--pops]` | Missing media/fonts/glyphs, text cut by canvas edge, NaN transforms, panics; exit code 2 on errors; `--pops` warns about one-frame pops | vicp `quality_check` (black frames, silence, loudness) | P0 | core |
| 48 | `--json` global flag | One JSON document on stdout, JSON progress events on stderr | vicp JSON outputs; could align | P1 | cli |
| 49 | `--crop`, `--zoom` frame options | Render one rectangle sharply for detail inspection | vicp no crop-zoom inspect; gap | P2 | renderer |

## Batch render & scaffolding

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 50 | Batch render example (conference-splash-screen) | One splash screen per conference talk, rendered in batch | vicp no batch template render; gap | P2 | cargo-fframes |
| 51 | `cargo fframes new` scaffolding | Scaffolds crate with lib/main/editor bridge; flags template/format/fps/title/backend/dir | vicp no scaffolding CLI; gap | P2 | cargo-fframes |
| 52 | `scripts/new-video.sh` bootstrap | curl-based bootstrap for new projects | vicp no bootstrap; gap | P2 | curl, bash |
| 53 | Nightly/release publishing | Every push to main publishes nightly crates + `@fframes/editor`; `scripts/release.sh` cuts releases | vicp no release pipeline; N/A | P2 | CI |

## Captions & subtitles

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 54 | Captions example | Showcase of `Captions` module effects and custom word highlights | vicp `captions_export` (SRT/VTT/ASS) | P0 | fframes-media |
| 55 | WebVTT parser (`webvtt-parser`) | Parse WebVTT sidecar files; current cue for frame | vicp VTT export | P0 | webvtt-parser |
| 56 | Caption rendering in SVG | Captions drawn as part of the frame (not burned post-hoc); supports word highlights | vicp burns captions at render; could adopt in-frame | P1 | core |

## Audio visualization & Lottie

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 57 | Lottie support (feature `lottie`) | Lottie `.json` as media; velato evaluates per frame and draws as `svgr!` vector graphics on every backend/editor | vicp no Lottie | P1 | velato, lottie feature |
| 58 | Audio announce example | Sound-wave audio visualization + subtitles | vicp no audio viz; gap | P2 | fframes-media |
| 59 | Podcast/teej-podcast examples | Audio visualization for podcasts, 2-speaker chapters | vicp no podcast viz; gap | P2 | fframes-media |

## Examples (ecosystem)

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 60 | Example: hello-world | Minimal template; good entry point | vicp could ship starter templates | P2 | fframes |
| 61 | Example: fframes-intro | 128s launch video, everything on beat grid of soundtrack | vicp no beat-grid example; gap | P2 | fframes |
| 62 | Example: made-of-motion | 20s promo: pixel objects, perspective carousel, thermal shaders, per-exposure vector ink | vicp no such example; gap | P2 | fframes, shaders |
| 63 | Example: arm | Animated robo arm using 3D capabilities | vicp 3D via Blender; example gap | P2 | fframes-three-d |
| 64 | Example: signal-lab | 24s motion study: product UI, data storytelling, technical explainer | vicp explainer_video prompt analog | P2 | fframes |
| 65 | Example: beta | Multi-scene example (beta announce video) | vicp no multi-scene example; gap | P2 | fframes |
| 66 | Example: marketing | Announcement video with audio visualization | vicp no marketing example; gap | P2 | fframes |
| 67 | Example: shaders / neon-triangle / shader-mode | GPU shader layers (SkSL background, Shadertoy raymarcher clipped into card; 31s shader promo with 18 GPU programs) | vicp no shader example; gap | P2 | Skia backend |
| 68 | Example: svg-in-3d | svgr UI on screen of turning 3D monitor; 4 nested levels of SVG + 3D on GPU | vicp no SVG-in-3D; gap | P2 | fframes-three-d |
| 69 | Example: captions | Caption presets and custom word highlights | vicp captions | P1 | fframes |
| 70 | Example: audio-announce / podcast / teej-podcast / tiktok | Audio viz, podcasts, TikTok-like vertical | vicp no audio-viz examples | P2 | fframes |
| 71 | Example: lottie | 18s vertical launch video; every animation is a Lottie file, music synthesized in Rust | vicp no Lottie example | P2 | lottie feature |
| 72 | Example: conference-splash-screen | One splash screen per talk, batch rendered | vicp no batch example | P2 | cargo-fframes |
| 73 | Example: low-poly-art / pixel-memory / anamorphic-video | Renderer stress tests, memorial video generator, anamorphic | vicp no stress-test examples | P2 | fframes |

## Preview UX details (from README)

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 74 | Preview timeline layout | Timeline below landscape/square videos, left of portrait videos | vicp dashboard layout; gap | P2 | editor |
| 75 | Drag filmstrip to scrub | Drag timeline to scrub; click scene marker to pause on first frame | vicp scrubbing; gap | P1 | editor |
| 76 | Keyboard shortcuts | `[`/`]` jump scenes, `,`/`.` step frame, Space play/pause, `T` hide timeline | vicp no keyboard shortcuts; gap | P2 | editor |
| 77 | VideoToolbox / software decode | macOS tries VideoToolbox for source videos, falls back to software; `--software-decode` flag | vicp uses ffmpeg; hardware decode gap | P2 | ffmpeg |
| 78 | Idle decoder release | Playback and filmstrip workers release idle source decoders; decoders reuse pixel buffers of frames no scene tree holds | vicp no decoder pooling; performance gap | P2 | fframes-media |
| 79 | GPU preview draws via Skia | GPU preview draws each scene through Skia into window drawable/swapchain; CPU backend draws into window buffer | vicp no native GPU preview | P2 | Skia |

## Replication plan for vicp (no Rust compiler available)

- **No Rust toolchain** is installed in this environment (see `/etc/opencode/AGENTS.md`: no compilers by default; ask user to add `build-essential`/Rust to `PACKAGES`). Therefore fframes cannot be built, linked, or used as a crate.
- **Replicate the contract in Python + Skia**: implement an `Svgr`-equivalent SVG tree data structure, a `timeline!`-equivalent keyframe sampler, `FontQuery`-based text measurement via Skia/Pango, a Skia (skia-python) renderer backend, and an ffmpeg-based encoder. Keep the Python API mirroring the Rust trait names (`Video`, `Scene`, `Frame`, `FFramesContext`) so a future Rust port is a drop-in.
- **Defer the Rust port**: keep the Python implementation as the reference; port to Rust only when a Rust toolchain is provisioned (user adds `rustc`/`cargo` to `PACKAGES` and rebuilds). The Skia/Metal/Vulkan GPU preview and hardware-frame export are Rust-only features and remain deferred.
- **Priority for vicp**: P0 items (SVG tree per frame, svgr macro, text measurement, timeline animation, audio map/ducking, render/strip/frame/inspect, captions/subtitles, hardware-ish render) should be replicated first; P1 next; P2 (native preview, WASM editor, custom wgpu, 3D, shaders, Lottie, batch scaffolding) deferred.

## 10-bullet summary

1. fframes renders every frame as a deterministic SVG tree (`Svgr`) returned by `Video::render_frame`, with static subtrees hashed and cached across frames via the `svgr!` macro.
2. The `svgr!` macro is an SVG DSL with Rust interpolation and compile-time static-subtree hashing, giving ~10x render speedup on the Skia backend vs the tiny-skia CPU backend.
3. Skia backend supports Metal/Vulkan (GPU) preview and hardware-frame export (VideoToolbox/Vulkan Video) with no readback when using yuv420p/nv12, and is ~30x faster than Remotion end-to-end.
4. Animation is keyframe-based via `timeline!` + `frame.animate`, with springs that compute their own settle time, and easings including cubic-bezier and spring.
5. Text layout is deterministic and measured from font files (`text_width`, `text_fit`, `text_break_lines`), so captions and typography are pixel-exact in both renderer and editor.
6. Media is first-class: images, audio (mono/stereo), WebVTT subtitles, synced video frames/clips, audio spectrum visualization, Lottie (via velato), and compile-time `include_media_dir!` embedding.
7. Audio mixing supports per-track DSP (highpass/peak/shelf/compressor/LUFS normalize/rate/width), ducking under voice, fades, pan, and a master limiter, with LUFS/true-peak analysis.
8. Shaders (SkSL/Shadertoy) and 3D (three.js-style scene graph with PBR, glTF, bloom, DoF) run on the GPU and compose with SVG, with pixel-exact CPU fallback.
9. Preview UX includes native GPU window, filmstrip scrubbing, scene markers, keyboard shortcuts, and a WASM web editor bridge; CLI provides render/frame/strip/onion/svg/timeline/inspect/audio/preview.
10. No Rust compiler is available here, so the contract (SVG tree, macro semantics, scene/audio/clip APIs, CLI surface) must be replicated in Python + Skia, deferring the Rust port and GPU-preview features. All code is MIT licensed.
