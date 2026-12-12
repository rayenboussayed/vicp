# vicp feature-clone TODO

Status markers: [x] done, [ ] pending, [~] partial.

## Completed (committed)

- [x] Core/server split (core logic vs MCP + config + editors); wheel ships 16 pipeline YAMLs + Docker image.
- [x] openfilm/OpenMontage/fframes clone: film↔timeline conversion, overrides, disabled clips, reverse/range, NLE export (OTIO), real pipeline handlers, approval gates, provider scoring + HTTP adapters, CLIP corpus, Backlot board, parametric easings, draft render, onion-skin, pops QC, text measurement API, Lottie (thorvg), SSRF DNS pinning, sandbox module-proxy hardening.
- [x] pySBD integration (`text_segment` MCP tool).
- [x] ffmpeg-skill clusters 1-6 (cut/concat/cropdetect/deinterlace/denoise/redact/straighten/reverse/pad/freeze; delivery presets/proxy/check; backgrounds/stills/sequences/metadata; limiter/gate/envelope/align; look/grid/waveform/sphere/stabilize/speedramp/loop/broll; doctor/review_report/sync_cameras/multicam_cut).
- [x] Compound (nested) timelines (`CompoundSource`, `expand_compound`, Service renders expanded).
- [x] Canvas/Color editor session persistence (documents table).
- [x] Backlot SSE live updates + replay scrubber.
- [x] MCP tool contract (`contract` tool + `core/contract.py`).
- [x] Motion-graphics templates (`core/graphics.py`, `graphics_template` tool, 9 templates).
- [x] Cached batch processing (`core/batch.py`, `batch_process` tool).
- [x] Plugin loader completion (entry confinement, dependency order).
- [x] Delivery-promise gate wired into shared compose path (`motion_ratio`, `_precompose_check`).
- [x] Audio-visualizer source kind (`VisualizerSource`, bars/spectrum/wave).
- [x] Screening editor: circle region + MJPEG playback.
- [x] Finish editor session-scoped endpoints; Corpus editor session index.

## Remaining documented gaps

- [ ] Audio-visualization source kind (done? verify) — verify docs status.
- [ ] Finish/Corpus editors fully session-scoped (done for reframe/silence/mix/index).
- [x] Finish editor: asset metadata (width/height) more accurate in reframe (probes the stream when meta is missing).
- [x] Finish editor: silence-cut uses ffprobe; ensure errors surface (shared probe helper, explicit errors).
- [ ] Repo-wide 100% branch coverage for optional-dep paths (skia/torch/clip/lottie) via CI.
- [x] Remove flat import shims (v0.5.0) — done
- [x] Vendor-specific provider payload flows (fal submit/poll, ElevenLabs TTS bodies) — done (v0.5.1)
- [x] OTIO `.drt` (binary Resolve) — not implementable; FCP7 XML covers Resolve (closed)
- [x] Host-clock pinning and community sharing (OpenFilm) - out of scope (closed) — no local contract yet.

## New tools to investigate and clone

- [x] Manim — MathSource layer + Service.math_render + MCP math_render via matplotlib mathtext (partial: math expressions only)
- [x] librosa — audio_analysis module (tempo/beats/onsets/chroma/mel/MFCC/pitch/spectral/HPSS/segmentation) + Service.audio_analyze + MCP audio_analyze
- [x] pixelfx — procedural pixel-art effects (fire/rain/snow/sparkles/explosion) as PixelFxSource + render_effect
- [x] video-shotcraft — 124-shot recipe catalogue (vicp/core/shot_recipes.py) + Service/MCP shot_recipe_list & shot_recipe_get (v0.5.1)
- [x] video-shotcraft — 124-shot recipe catalogue (vicp/core/shot_recipes.py) + Service/MCP shot_recipe_list & shot_recipe_get (v0.5.1)
- [x] mcp-for-blender — live Blender bridge client (vicp/core/engines/blender_socket.py) + 4 Service/MCP tools: probe/objects/execute/snapshot (v0.5.7)
- [x] react-three-rapier — investigated: web-only 3D physics for React Three Fiber; not applicable to Python headless render. Deferred.

## Process requirements

- [ ] Before spawning subagents, ask user which LLM/model to use.
- [ ] Deep investigation of each tool (README, docs, code) before implementing.
- [ ] Use opencode browse for web research when needed.
- [ ] Use all available MCPs.
- [ ] Maintain 100% line+branch coverage after each change.
- [ ] Keep ruff/mypy/vulture/deptry clean.
- [ ] Commit after each verified feature.
- [ ] Build downloadable package (wheel) at the end.

## Notes

- Last commit: see git log.
- Python 3.13, .venv with dev+stt+nle+blender+graphics+analysis+lottie extras.
- LD_LIBRARY_PATH=/tmp/opencode/glibs/root/usr/lib/x86_64-linux-gnu needed for skia/bpy imports.
- 124 MCP tools currently.
