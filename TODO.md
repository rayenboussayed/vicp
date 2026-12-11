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
- [ ] Finish editor: asset metadata (width/height) more accurate in reframe.
- [ ] Finish editor: silence-cut uses ffprobe; ensure errors surface.
- [ ] Repo-wide 100% branch coverage for optional-dep paths (skia/torch/clip/lottie) via CI.
- [ ] Remove flat import shims in v0.5.0 (breaking) after downstream migration.
- [ ] Vendor-specific provider payload flows (fal submit/poll, ElevenLabs TTS bodies).
- [ ] OTIO `.drt` (binary Resolve) — no library/format support; FCP7 XML covers import.
- [ ] Host-clock pinning and community sharing (OpenFilm) — no local contract yet.

## New tools to investigate and clone

- [ ] Manim (https://github.com/ManimCommunity/manim) — math/animation engine. Investigate: scenes, mobjects, animations, camera, LaTeX, 3D, voiceover, render. Clone as Python core module + MCP tools + editor. Need to determine what to clone (mathematical animations, diagrams) without full Manim runtime (heavy). Possibly reuse Manim as optional dep for rendering math scenes to video, or reimplement key primitives as timeline layers.
- [ ] librosa (https://github.com/librosa/librosa) — audio analysis. Investigate: beat tracking, tempo, onset detection, chroma, mel spectrograms, pitch, segmentation, feature extraction. Clone as core audio analysis module + MCP tools + visualizer integration.
- [ ] pixelfx (https://github.com/patch-gg/pixelfx) — investigate deeply.
- [ ] video-shotcraft (https://github.com/Vincentwei1021/video-shotcraft) — investigate deeply.
- [ ] mcp-for-blender (https://github.com/ahujasid/mcp-for-blender) — investigate deeply (Blender MCP integration; vicp already has bpy extra).
- [ ] react-three-rapier (https://github.com/pmndrs/react-three-rapier) — investigate deeply (3D physics; may map to Blender 3D scenes).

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
- 112 MCP tools currently.
