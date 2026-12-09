# Feature Matrix: openfilm/openfilm → vicp

Source: https://github.com/openfilm/openfilm (cloned at `/tmp/opencode/refs/openfilm`, shallow). License: MIT. All rows inherit license MIT unless noted.

## Legend

- **Priority**: P0 = core parity / must-have for vicp's MCP video workflow; P1 = strong value, schedule next; P2 = nice-to-have / ecosystem.
- **vicp mapping**: existing vicp capability or gap.
- **Deps**: upstream/runtime dependencies.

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

The per-row notes below are historical (written at analysis time). Current mapping of the OpenFilm feature set onto vicp:

**Implemented**
- `film.html` import/export: `vicp/core/film_html.py` (`timeline_to_film_html`, `parse_film_html`, `extract_overrides`) plus the overrides round-trip (`apply_overrides`, `set_override`, `override_for`, `remove_override`, `validate_overrides`).
- Overrides layer: `vicp/core/overrides.py` (`OverrideStore`).
- Plugin ecosystem: `vicp/core/plugin_manifest.py` (manifest schema, `discover()` of `*/plugin.json`) and `vicp/core/plugins/`.
- Vision effects: background removal via `vicp/core/enhance.py` (U2Net/rembg with Pillow fallback), beauty (`vicp/core/beauty.py`), chroma key (`vicp/core/chroma_key.py`).
- Colour grading / LUTs: `vicp/core/color_grade.py` (`apply_lut`), `color_scopes.py`, `color_match.py`.
- Captions/words: `vicp/core/subtitle_sync.py`, `caption_styles.py`, `caption_edit.py`, `subtitle_burn.py`, `transcript_edit.py`.
- Sound mixing: `vicp/core/audio_mixer.py`, `ducking.py`, `loudness.py`.
- Render: `vicp/core/render.py` (parallel segments, GPU encoder, loudness, ranges).

**Remaining (incremental)**
- Deterministic browser `frame(t)` page protocol and host clock control - vicp renders on its own Python compositor instead.
- Compound clips (a film nested as a clip) - partially covered by `precompose.py`.
- CSS-driven placement/3D pictures - vicp's transform model is data-driven rather than CSS.

---

## Core film format & rendering

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 1 | Film container (`film.html`) | HTML document: viewport stage, tracks as `<section>`, clips as `<iframe>/<video>/<img>/<audio>`, CSS for placement/look, `overrides` JSON for hand edits | vicp timeline JSON (layers) is the analog; film.html could become an import/export format | P1 | ffmpeg, browser |
| 2 | Deterministic `frame(t)` page protocol | Page exposes `window.film = { frame(t, how), duration, ready, width, height }`; host calls frame at arbitrary t/sample/preview | vicp `preview_frame`/`still_save` and compositor; could adopt page-based rendering | P1 | Chromium, ffmpeg |
| 3 | Host clock control | Host pins `performance.now`, `Date`, `Math.random`, CSS/Web Animations to frame `t`; prelude `FILM_CLOCK` | vicp frame-index determinism already; reuse concept for previews | P1 | Chromium |
| 4 | Media fragments `#t=in,out` | Trim source seconds per clip; `#track=N` for multi-track audio | vicp layer start/end frames; asset trim | P0 | ffprobe |
| 5 | Clip transforms (at, speed, reverse, volume, muted, disabled) | Placement, playback rate, reverse, gain, mute, disabled-but-timed | vicp transform/enter/exit; speed reverse gap | P1 | ffmpeg |
| 6 | CSS placement & animation | `left/top/width/height/rotate`, CSS keyframes on clip time, `--clip-length`, `--fx-*` custom props | vicp transform JSON + enter/idle/exit motions | P1 | CSS engine |
| 7 | 3D CSS pictures | `--fx-z/rx/ry/ax/ay` perspective camera for layered 3D | vicp 3D via Blender only; could add lightweight 3D | P2 | CSS 3D |
| 8 | Color grading `--of-lut` | CTF/CLF/.cube LUT chains, HDR (HLG/PQ) handling, SDR output | vicp has no color grading tool; gap | P1 | OpenColorIO-ish |
| 9 | Vision effects (cutout, beauty, chroma key) | Background removal, face retouch, chroma key with quality modes | vicp has no matting/beauty; gap | P2 | ONNX/MediaPipe models |
| 10 | Overrides (hand edits) | Person's tweaks stored in clip `overrides` (text, style, t/s/r, fade, volume points, lock, split) applied after frame | vicp timeline has no separate override layer; gap | P1 | film lib |
| 11 | WebVTT words & captions | Sidecar `.vtt` with word timestamps; caption tracks with CSS `::cue` styling and regions | vicp `captions_export` (SRT/VTT/ASS) | P0 | whisper |
| 12 | Caption tracks | `<track kind="captions">` drawn by host over tracks below | vicp captions layer | P0 | WebVTT |
| 13 | Sound mixing | Audio clips + video sound, volume automation points, fades, muted/hidden tracks | vicp audio array + audio_effects | P0 | ffmpeg/pyo |
| 14 | Compound clips | A film as a clip of another film (`<iframe src=".../film.html">`) | vicp no nested timelines; gap | P2 | film lib |
| 15 | Render (film→MP4) | Frame-by-frame render with device pixel ratio, motion-blur samples, parallel frames, resume/ranges | vicp `render` (parallel segments, GPU encoder, loudness) | P0 | ffmpeg, Chromium |
| 16 | Render resume/ranges | Render a stretch `a-b` or resume partial renders | vicp render jobs can be cancelled/status; resume gap | P1 | ffmpeg |
| 17 | Look / inspection | Contact sheet of whole film, single frame, stretch, cut checks, loudness vs target, determinism check | vicp `inspect_frame`, `contact_sheet`, `quality_check` | P0 | ffmpeg, Pillow |
| 18 | Determinism rule | Same `t`+`how` → same picture; hosts scrub/render parallel | vicp frames are pure functions of index | P0 | - |

## Editors

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 19 | Screening | Watch film full size; point/circle regions; drag stretches; scrub/zoom strip; agent sees selections | vicp dashboard preview; no pointing UI | P2 | browser |
| 20 | Edit (Cut) | Full timeline: trim, split, reorder, speed, volume, fades, crop, grade, subtitles, VO, export to NLE | vicp timeline editor + dashboard | P1 | film lib |
| 21 | Canvas | Board for planning: notes, images, clips, voices; generate via services; send to timeline | vicp has no planning board | P2 | media |
| 22 | Color | Scopes, wheels, curves, LUTs; preview=export | vicp no color grading; gap | P1 | color transforms |

## Agent integration

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 23 | MCP server (`openfilm mcp`) | Exposes plugin actions as MCP tools over stdio JSON-RPC; `_confirmed` for spend/send; tools re-listed on plugin changes | vicp is itself an MCP server (FastAPI/streamable HTTP) | P0 | MCP SDK |
| 24 | Actions framework | Declarative actions with JSON Schema input, effects read/write/spend/send, command/agent/MCP surfaces | vicp MCP tools + catalog; could adopt action descriptors | P1 | zod-like |
| 25 | Agent skills (SKILL.md) | Skills teach agents; `requires` dependency resolution; skills as plugins | vicp prompts (e.g. explainer_video) | P2 | - |
| 26 | Agent pointing/refs | Chat references carry link/kind/label/facts/image; hover/reveal/frame | vicp no chat UI; N/A | P2 | - |
| 27 | Overrides as hand edits | Studio saves user tweaks in `overrides`, not page code; agent can rewrite page safely | vicp timeline edits are direct; no separation | P1 | film lib |

## Plugin & community ecosystem

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 28 | Plugin manifest (Agent Plugin 1.0 + openfilm ns) | Manifest with requires, workbench, blocks, opens, shares, permissions, actions, services | vicp has no plugin system | P2 | - |
| 29 | Plugin workbenches | Custom elements/programs/pages as editors with blocks | vicp dashboard could host plugins | P2 | React |
| 30 | Plugin services | Media generation services with keys, models, door proxy | vicp has engines/models but no plugin services | P1 | - |
| 31 | Connectors (mcp.json) | Remote/stdio MCP servers wired into agent | vicp could expose connectors | P2 | MCP |
| 32 | Community (plugins/assets/skills/examples) | Sharing, review, install from Community | vicp no community; N/A | P2 | - |
| 33 | Version history / 3-way merge | Project folder versions, kept files, state, summary, merge handlers, restore | vicp sessions/action log; merge gap | P1 | git-like |
| 34 | Project folder model | `film.html` + assets + `.openfilm/` state; linked (not copied) media; found when moved | vicp SQLite + content-addressed blobs | P1 | fs |
| 35 | Links (`film.html#clip-id`, `#t=`, `#xywh=`) | Uniform link form for clips/moments/regions | vicp could adopt for previews | P2 | - |

## Media & assets

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 36 | Media library (`openfilm get`) | Person's media + free library (music/SFX/stickers) + connected services | vicp asset_import + catalog | P1 | services |
| 37 | Media facts (ffprobe) | Duration, dimensions, audio presence per file | vicp asset metadata | P0 | ffprobe |
| 38 | Text-to-speech / voices | Service-based TTS (ElevenLabs etc.) + local | vicp `tts` (coqui) | P0 | coqui |
| 39 | Speech-to-text | Whisper word timings | vicp `stt` (faster-whisper) | P0 | faster-whisper |
| 40 | Background removal / matting | Cutout modes, edge softness, despill, chroma key | vicp no matting; gap | P2 | vision models |
| 41 | Face beauty retouch | Beauty params (smooth, warm, slim, etc.) | vicp no beauty; gap | P2 | face models |

## Color & look

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 42 | Color transforms (.ctf/.clf/.cube) | OCIO-style LUTs applied to video at bit depth | vicp no LUT/color grading | P1 | color libs |
| 43 | Color scopes/wheels/curves | Grade editor UI | vicp no grading UI | P2 | - |

## Canvas/planning

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 44 | Canvas board | Nodes (notes, files, make nodes with versions), wires, groups; apply ops | vicp no planning board | P2 | React |
| 45 | Canvas generate | Make images/video/sound via services; versions | vicp asset generation via engines | P1 | services |

## Additional

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 46 | Overrides volume automation | Per-clip volume points with cubic easing | vicp audio gain; could adopt | P1 | ffmpeg |
| 47 | Clip fades | Fade in/out seconds on picture+sound | vicp enter/exit motions | P1 | - |
| 48 | Reverse playback | Reverse video picture+sound | vicp no reverse; gap | P2 | ffmpeg |
| 49 | Disabled clips | Keep timing but skip draw/sound | vicp layer enable/disable gap | P2 | - |
| 50 | Speed 0.1-100 | Playback rate with pitch-preserving sound | vicp no speed control; gap | P1 | ffmpeg |

## Summary

OpenFilm's most directly reusable ideas for vicp: deterministic frame(t) pages, film.html as a portable edit format, WebVTT word captions, LUT color grading, overrides separating hand edits from generated code, MCP action exposure, media facts, and look/inspection tooling.
