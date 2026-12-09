# Feature Matrix: OpenMontageInc/OpenMontage → vicp

Source: https://github.com/OpenMontageInc/OpenMontage (shallow clone attempted; analysis via README/ARCHITECTURE/AGENT_GUIDE/PROJECT_CONTEXT + GitHub API tree). License: **AGPL-3.0**. All rows inherit AGPL-3.0 unless noted. **Features only — no code copied** (AGPL). vicp is MIT/Apache-style; any reuse of OpenMontage code would require AGPL compliance — this matrix documents ideas/architecture only.

## Legend

- **Priority**: P0 = core parity / must-have for vicp's MCP video workflow; P1 = strong value, schedule next; P2 = nice-to-have / ecosystem.
- **vicp mapping**: existing vicp capability or gap.
- **Deps**: upstream/runtime dependencies.
- **License note**: AGPL-3.0 features documented as ideas; no code copied.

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

The per-row "vicp mapping" notes below were written at the start of the port and are historical. Many rows originally marked *gap* are now implemented. Current summary, grouped:

**Implemented (core module + tests, most also with FastAPI endpoints / MCP tools)**
- Pipelines 1-12: 17 YAML pipelines run by the pipeline runner (`pipeline_defs/`, `vicp/core/pipelines/`) with checkpoint data carried across stages.
- Orchestration/knowledge 14-20: YAML manifests, stage skills (`stage_skills.py`), canonical artifacts (`schemas.py`, `character.py`), checkpoint store (`checkpoint.py`), tool registry (`tool_registry.py`).
- Provider selection 21-25: 7-dim scoring (`scoring.py`), selectors + fallback chains (`selectors.py`), loose-context normalization (`loose_context.py`), agent-skill surfacing (`agent_skills.py`).
- Audit/analysis 26-28: decision log, source-media review (`source_media.py`), video analysis brief (`video_analysis_brief.py`).
- Budget 29-32: cost tracker, budget modes (`budget_modes.py`), per-action approval (`per_action_approval.py`), cost log (`cost_log.py`).
- Validation 33-36: pre-compose gate (`precompose.py`), slideshow risk (`slideshow_risk.py`), delivery promise (`delivery_promise.py`), post-render report (`render_report.py`).
- Platform output 37-38: media profiles (`media_profiles.py`), profile list (`profile_list.py`).
- Backlot 39-43: board state (`backlot_board.py`), storyboard gate (`storyboard_gate.py`), creative gates (`creative_gates.py`), replay (`replay_run.py`), library view (`library_view.py`).
- Reference-driven 44-46: paste-a-video (`paste_video.py`), analysis brief, keeps/changes/cost (`keeps_changes_cost.py`).
- Corpus/stock 47-50: corpus + clip retrieval (`corpus.py`, `clip_retrieval.py`), 17 stock sources (`stock_sources.py`), source media inspection.
- Providers 51-60: 40 adapters (video/image/TTS/music/stock), provider contracts, Atlas gateway (`atlas_gateway.py`), local GPU gating (`local_gpu.py`).
- Composition 61-65: vicp's own Python compositor (Pillow/Skia) + compose dispatcher + runtime lock (`runtime_lock.py`). The Remotion/HyperFrames *runtimes* are intentionally not ported (Node-based; vicp is Python-only), the dispatcher and fallback cover the same role.
- Style 66-68: style playbooks, compatible playbooks (`compatible_playbooks.py`), ink theater plan (`ink_theater.py`).
- Quality 69-72: approval gates, schema-validated artifacts, composition validator, visual QA.
- Testing 73-76: contract tests, QA integration (`qa_integration.py`), eval harness (`eval_harness.py`), backlot tests.
- Backlot extras 77-78: events (`events.py`), simulated run (`backlot_sim.py`).
- Character 79-83: design, rig, pose library, action timeline, QA artifacts.
- Enhancement/audio/reframe 84-91: ONNX enhancement with Pillow fallback, LUT grading, audio enhance/mixer, silence cutter, auto reframe.
- Capture 92-93: screen recorder plan (`screen_recorder.py`), capture selector (`screen_capture.py`).
- Subtitles 94-95: SRT/VTT/ASS export, word-level timings.
- Export 96-97: export bundle, platform profiles.
- Config/docs 98-103: `config.py`, `env_keys.py`, `docs/PROVIDERS.md`, `docs/ARCHITECTURE.md`, `docs/AGENT_GUIDE.md`.

**Remaining (incremental)**
- More provider adapters and deeper editor panels (Screening/Edit/Canvas beyond Color) - batches add these continuously.
- e2e/perf/memory coverage for every cloned module - being expanded.

---

### Explicitly out of scope (pure-Python constraint)

The project constraint is Python only, so Node/JS runtimes cannot be ported. Each is scoped out with a Python-side substitute:

| # | Upstream item | Why not ported | Python substitute |
|---|---|---|---|
| 61 | Remotion (React) composer | Node + React runtime | vicp's own frame compositor (`render.py`, `compose_dispatcher.py`) |
| 62 | HyperFrames (HTML/GSAP) composer | Node >= 22 + GSAP | `film_html.py` (HTML film import/export) + `precompose.py` + the Python compositor |
| 68 | Ink-theater HyperFrames runtime | HyperFrames JS runtime | `ink_theater.py` produces the stroke/mocap plan; the Python compositor renders it |

Everything else in the matrix is either implemented (see the status section above) or tracked as an incremental gap.

---

## Pipelines (12 production pipelines)

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 1 | Animated Explainer pipeline | AI-produced explainer: research → proposal → script → scene_plan → assets → edit → compose → publish | vicp `explainer_video` prompt + compositor; could adopt stage flow | P1 | LLM agent, tools |
| 2 | Animation pipeline | Motion graphics, kinetic typography | vicp media fx/transitions; gap in full pipeline | P1 | HyperFrames/Remotion analog |
| 3 | Avatar Spokesperson | Avatar-driven presenter videos | vicp has no avatar pipeline; gap | P2 | HeyGen/Kling |
| 4 | Character Animation | Local rigged cartoon chars: SVG rigs, pose libs, GSAP timelines, HyperFrames render | vicp 3D via Blender only; character rig gap | P2 | HyperFrames, GSAP |
| 5 | Cinematic | Trailer/teaser/mood edits | vicp no cinematic pipeline; gap | P2 | video gen providers |
| 6 | Clip Factory | Batch ranked short-form clips from long source | vicp no clip mining; gap | P1 | whisper, ffmpeg |
| 7 | Documentary Montage | Retrieval-first thematic montage from CLIP-indexed corpus of free stock/open archives (Pexels, Archive.org, NASA, Wikimedia, Unsplash) | vicp no real-footage corpus/retrieval; gap (high value) | P0 | CLIP, ffmpeg, stock APIs |
| 8 | Hybrid | Source footage + AI support visuals | vicp could combine assets; partial | P1 | video gen |
| 9 | Localization & Dub | Subtitle, dub, translate existing video | vicp captions_export; dub gap | P1 | TTS providers |
| 10 | Podcast Repurpose | Podcast highlights to video | vicp no podcast pipeline; gap | P2 | whisper, ffmpeg |
| 11 | Screen Demo | Software screen recordings/walkthroughs | vicp no screen-demo pipeline; gap | P1 | screen recorder |
| 12 | Talking Head | Footage-led speaker videos | vicp compositor+captions; partial | P1 | whisper, ffmpeg |
| 13 | framework-smoke | Minimal smoke test pipeline | vicp tests; N/A | P2 | - |

## Agent-first orchestration & knowledge

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 14 | No runtime orchestrator (agent is control plane) | LLM agent reads YAML manifests + Markdown skills, drives tools | vicp is MCP tool server; agent orchestration external; similar philosophy | P1 | LLM agent |
| 15 | 3-layer knowledge architecture | Layer1 tools+manifests, Layer2 OpenMontage conventions, Layer3 external tech skills | vicp has catalog + prompts; could adopt layered skills | P1 | skill files |
| 16 | Pipeline manifests (YAML) | Stage order, tools_available, produces, review_focus, success_criteria, approval gates | vicp has no manifest system; gap | P1 | YAML, jsonschema |
| 17 | Stage director skills (Markdown) | Per-stage instruction files teaching agent how to execute | vicp prompt `explainer_video`; gap for multi-stage | P1 | Markdown |
| 18 | Canonical artifacts (20 JSON schemas) | research_brief, proposal_packet, brief, script, scene_plan, asset_manifest, edit_decisions, render_report, publish_log, review, cost_log, decision_log, final_review, source_media_review, video_analysis_brief, character_design, rig_plan, pose_library, action_timeline, character_qa_report | vicp SQLite timelines/jobs; could adopt artifact schemas | P1 | jsonschema |
| 19 | Checkpoint system (resumable) | JSON checkpoints per stage: pending/in_progress/awaiting_human/completed/failed; policies guided/manual_all/auto_noncreative; archived superseded | vicp jobs have status; checkpoint gap | P1 | SQLite/JSON |
| 20 | Tool registry (auto-discovery) | BaseTool subclasses auto-discovered via pkgutil; get_by_capability, get_available, find_fallback, support_envelope | vicp catalog_get (29 effects etc.); partial | P0 | Python |

## Scored provider selection (7 dims)

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 21 | 7-dimension scoring engine | task_fit 30%, output_quality 20%, control 15%, reliability 15%, cost_efficiency 10%, latency 5%, continuity 5%; weighted score + explain() | vicp has no provider scoring; gap | P0 | Python dataclass |
| 22 | Selectors (tts/image/video) | Route by user pref then scored ranking; normalize loose brief context; surface agent_skills | vicp single engines; no multi-provider selection | P1 | registry |
| 23 | Fallback chains | Ordered fallback per tool; find_fallback | vicp no fallback chains; gap | P1 | registry |
| 24 | Loose-context normalization | Expand "Pixar-style animated short" into scorer-friendly intent/style signals | vicp N/A | P2 | - |
| 25 | Agent skills surfacing | Selector outputs chosen provider's agent_skills for Layer3 read | vicp catalog; partial | P2 | - |

## Decision audit trail

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 26 | Decision log (append-only) | Every creative/technical choice with alternatives, confidence, reasoning; persists across stages; Backlot Decisions rail | vicp SQLite action log per session (inputs/result/error/duration) — analog; could add decision rationale | P1 | SQLite |
| 27 | Source media review | Probe user footage (res/codec/audio/duration) before planning; no hallucinating from filenames | vicp asset_import; could add probe-based review | P1 | ffprobe |
| 28 | Video analysis brief | Structured analysis of reference video from video_analyzer (transcript, pacing, scenes, keyframes, style) | vicp no reference analysis; gap | P1 | video_analyzer |

## Budget governance

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 29 | CostTracker lifecycle | estimate → reserve → reconcile; total budget, reserve holdback 10%, single-action approval threshold $0.50, new-paid-tool approval | vicp has no budget governance; gap (high value) | P0 | SQLite/JSON |
| 30 | Budget modes | observe (track only), warn (log overruns), cap (hard limit) | vicp gap | P1 | config |
| 31 | Per-action approval threshold | Pause for confirmation above threshold | vicp MCP auth token only; gap | P2 | - |
| 32 | Cost log artifact | Persisted per project cost_log.json | vicp jobs store cost? gap | P1 | - |

## Pre-compose validation & slideshow risk

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 33 | Pre-compose validation gate | Blocks render if delivery promise violated, slideshow risk critical, or renderer family missing | vicp quality_check post-render; pre-compose gap | P1 | schemas |
| 34 | Slideshow risk scoring (6 dims) | repetition, decorative_visuals, weak_motion, weak_shot_intent, typography_overreliance, unsupported_cinematic_claims; verdict strong/acceptable/revise/fail | vicp quality_check has pacing but no slideshow risk; gap | P1 | Python |
| 35 | Delivery promise classifier | PromiseType enum (motion_led, source_led, data_explainer, teacher_explainer, screen_demo, avatar_presenter, hybrid, localization) with rules (min_motion_ratio, still_fallback_allowed) | vicp no delivery promise concept; gap | P1 | Python enum |
| 36 | Post-render self-review | ffprobe validation, 4-position frame extraction (black frames, broken overlays), audio levels (silence/clipping), delivery promise verification, subtitle presence | vicp quality_check covers spec/length/A-V sync/loudness/true peak/black/freeze/flashes/pacing — partial parity | P0 | ffmpeg, ffprobe |

## Platform output profiles

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 37 | Media profiles (lib/media_profiles.py) | Platform-specific render configs: resolution, aspect, codec, audio codec, CRF, pixel format, max file size, max duration, caption format; ffmpeg_output_args() | vicp render takes width/height/fps but no named platform profiles; gap | P1 | ffmpeg |
| 38 | Profile list | YouTube Landscape/4K/Shorts, IG Reels/Feed, TikTok, LinkedIn, Cinematic 21:9 | vicp gap; could add profile presets | P1 | - |

## Backlot living storyboard

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 39 | Backlot board (FastAPI + SSE) | Local board that watches projects/; stages light up, script lands as screenplay page, scene cards shimmer while assets generate, provider decisions & dollars on wall | vicp dashboard (FastAPI+daisyUI+htmx) — partial; no living storyboard | P1 | FastAPI, SSE |
| 40 | Storyboard approval gate | Asset gen pauses on scene-by-scene contact sheet (takes, prompts, per-asset cost, quality scores) for approval before render | vicp preview_frame/still_save; no approval gate UI | P1 | dashboard |
| 41 | Creative gates hold until answer | Board shows waiting + why; reply in chat | vicp job queue; partial | P2 | - |
| 42 | Replay run | Replay whole production from timestamps, scrubbable end-to-end | vicp no replay; gap | P2 | - |
| 43 | Library view | Every production on disk, live-first | vicp sessions list; partial | P2 | SQLite |

## Reference-driven creation

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 44 | Paste-a-video start | Analyze reference (transcript, pacing, scenes, keyframes, style) → 2-3 differentiated concepts + tool path + cost + sample before full production | vicp no reference analysis; gap | P1 | video_analyzer, CLIP |
| 45 | video_analysis_brief artifact | Structured analysis of reference video | vicp gap | P2 | - |
| 46 | Keeps/changes/cost/look output | What it keeps from reference, what changes, cost at target duration, what it looks like with available tools | vicp gap | P2 | - |

## Real-footage CLIP corpus (documentary montage)

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 47 | CLIP-searchable corpus builder | Build corpus from Archive.org, NASA, Wikimedia, Pexels, Unsplash; embed clips with CLIP; semantic search | vicp no corpus/CLIP retrieval; gap (high value) | P0 | CLIP, ffmpeg, stock APIs |
| 48 | Clip retrieval & ranking | corpus.py, clip_embedder.py, scoring.py | vicp gap | P1 | - |
| 49 | Stock sources (17 free archives) | Pexels, Pixabay, Archive.org, NASA, Wikimedia, Unsplash, NOAA, JAXA, ESA, Coverr, Dareful, LOC, NARA, Pond5 PD, Videvo, Mixkit, Openverse | vicp no stock sourcing; gap | P1 | HTTP APIs |
| 50 | Source media inspection | Probe every user file (res/codec/audio/duration) and build planning implications before creative decisions | vicp asset_import could add ffprobe probe | P1 | ffprobe |

## Provider integrations

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 51 | 20+ video gen providers | Kling (fal), Kling Official, Atlas Cloud, Seedance 2.0/2.5 (Ark), Gemini Omni Flash, Runway Gen-4, Veo 3.1, Grok Imagine Video, Higgsfield, MiniMax/H3, HeyGen, WAN 2.1/2.2, Hunyuan, CogVideo, LTX-Video, Pexels/Pixabay/Wikimedia stock | vicp uses coqui/faster-whisper/Blender; no multi-provider video gen; gap | P1 | API keys |
| 52 | 15+ image gen providers | FLUX, Imagen, Grok Imagine, GPT Image 2, Seedream 5.0, Nano Banana 2, Atlas, Recraft, Kling Official, Local Diffusion, Pexels/Pixabay/Unsplash, ManimCE | vicp no image gen; gap | P2 | API keys |
| 53 | 10+ TTS providers | ElevenLabs, Google TTS, Kling Official TTS, OpenAI TTS, Piper, Azure, DashScope/Doubao/Fish Audio | vicp coqui-tts + voice cloning; could add providers | P1 | API keys |
| 54 | Music/SFX providers | Suno AI (up to 8 min), ElevenLabs Music, ElevenLabs SFX | vicp pyo audio effects + 21 SFX/music beds; gap for AI music | P1 | API keys |
| 55 | Enhancement tools | Upscale (Real-ESRGAN), bg remove (rembg/U2Net), face enhance/restore (CodeFormer/GFPGAN), color grade (LUT) | vicp no enhancement tools; gap | P1 | models |
| 56 | Analysis tools | WhisperX transcription, scene detect, frame sampler, video understand (CLIP/BLIP-2), visual QA, face tracking | vicp STT (faster-whisper) + qc; partial | P1 | models |
| 57 | Avatar & lip sync | Talking Head (SadTalker/MuseTalk), Lip Sync (Wav2Lip), Kling Avatar, Kling Lip Sync | vicp no avatar; gap | P2 | models/APIs |
| 58 | Atlas Cloud gateway | Unified access to Seedance, MiniMax, Hunyuan, Kling; per-model route catalogs (atlas_image/atlas_video) | vicp no gateway abstraction; gap | P2 | API key |
| 59 | Provider contracts (JSON) | Model/pricing refresh contracts per provider (fal_models, heygen_catalog, etc.) | vicp no provider contracts; gap | P2 | - |
| 60 | Local GPU generation | WAN 2.1/2.2, Hunyuan, CogVideo, LTX-Video free local; VIDEO_GEN_LOCAL_ENABLED | vicp Blender local; could add local video gen | P2 | GPU/CUDA |

## Composition runtimes (dual composer)

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 61 | Remotion (React) | React 18 + Remotion 4 + TS 5.3; scene components (text_card, stat_card, charts, captions, TalkingHead, CinematicRenderer); spring animations; Google Fonts; audio fades | vicp compositor (Pillow/Skia) frame-based; Remotion gap | P1 | Node, npm |
| 62 | HyperFrames (HTML/GSAP) | HTML/CSS/GSAP programmatic video; kinetic type, promos, launch reels, registry blocks, website-to-video, SVG/GSAP character rigs; npx hyperframes; Node>=22 | vicp no HTML/GSAP composer; gap | P1 | Node>=22, ffmpeg |
| 63 | FFmpeg fallback | Pure concat/trim + subtitle burn-in post-hoc | vicp ffmpeg engine (core) | P0 | ffmpeg |
| 64 | video_compose dispatcher | Reads edit_decisions.render_runtime; dispatches to _render_via_hyperframes/_remotion_render/_render_via_ffmpeg; silent swaps forbidden (structured blocker) | vicp render uses one pipeline; could add runtime selector | P1 | - |
| 65 | Render runtime lock | render_runtime chosen at proposal and locked in edit_decisions; swaps are governance violation | vicp no runtime lock; gap | P2 | - |

## Style system & visual playbooks

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 66 | Style playbooks (YAML) | clean-professional, flat-motion-graphics, minimalist-diagram; typography, colors, motion, audio, quality rules | vicp has style guide in catalog; could add YAML playbooks | P1 | YAML |
| 67 | Compatible playbooks per pipeline | Pipeline declares compatible_playbooks; custom_allowed | vicp N/A | P2 | - |
| 68 | Ink-theater engine | Hand-drawn ink animation engine + Ink Puppet mocap (JS, HyperFrames runtime) | vicp no ink theater; gap | P2 | HyperFrames |

## Quality gates & validation

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 69 | Human approval gates enforced | Checkpoint writer rejects "completed" gated stage without recorded approval; superseded checkpoints archived | vicp no approval gates; gap | P1 | - |
| 70 | Schema-validated artifacts | Every stage output validated against JSON Schema before checkpoint write | vicp schemas.py (Pydantic) partial | P1 | jsonschema |
| 71 | Composition validator | tools/analysis/composition_validator.py | vicp quality_check; partial | P2 | - |
| 72 | Visual QA | tools/analysis/visual_qa.py (frame-level checks) | vicp inspect_frame/contact_sheet/quality_check | P0 | ffmpeg, Pillow |

## Testing & eval

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 73 | Contract tests | Every tool satisfies BaseTool contract (identity, schemas, deps, inheritance) | vicp has unit tests; could add contract tests | P1 | pytest |
| 74 | QA integration tests | Real tools with real APIs/binaries; output quality inspection | vicp integration tests (test_explainer) | P1 | - |
| 75 | Eval harness (golden replay) | tests/eval/replay_harness replays golden scenarios with tolerance-based comparison | vicp no eval harness; gap | P2 | - |
| 76 | Backlot tests | Board server, state derivation, UI bug-bash | vicp tests/e2e HTTP server; partial | P2 | - |

## Backlot (living storyboard) — extra

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 77 | Events system | lib/events.py for board events | vicp no events; gap | P2 | - |
| 78 | Backlot simulate run | scripts/backlot_simulate_run.py for demo runs | vicp no sim; gap | P2 | - |

## Character animation pipeline extras

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 79 | Character design artifact | Character definitions for local rigged animation | vicp gap | P2 | - |
| 80 | Rig plan artifact | Rig parts, pivots, layers, constraints, views | vicp gap | P2 | - |
| 81 | Pose library artifact | Named reusable poses, expressions, transition hints | vicp gap | P2 | - |
| 82 | Action timeline artifact | Timed character actions and poses compiled for rendering | vicp gap | P2 | - |
| 83 | Character QA report | Rig integrity, motion, render-readiness review | vicp gap | P2 | - |

## Enhancement & post-production

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 84 | Upscale (Real-ESRGAN) | Image/video upscaling | vicp no upscale; gap | P1 | models |
| 85 | Background remove (rembg/U2Net) | Background removal | vicp no bg remove; gap | P1 | models |
| 86 | Face enhance/restore | CodeFormer/GFPGAN | vicp no face enhance; gap | P2 | models |
| 87 | Color grade (LUT) | LUT-based color grading | vicp no color grade; gap | P1 | LUTs |
| 88 | Audio enhance | Noise reduction, normalization | vicp audio_effects; partial | P1 | - |
| 89 | Audio mixer | Multi-track mixing, ducking, fades | vicp audio.py + pyo; partial | P0 | ffmpeg/pyo |
| 90 | Silence cutter | Auto trim silence | vicp no silence cutter; gap | P1 | ffmpeg |
| 91 | Auto reframe | Face-following reframe to any aspect | vicp no auto-reframe; gap | P1 | face tracking |

## Capture & screen recording

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 92 | Screen recorder | Native recorder, Cap, selector | vicp no screen capture; gap | P2 | OS APIs |
| 93 | Screen capture selector | Choose capture method | vicp gap | P2 | - |

## Subtitles & captions

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 94 | Subtitle gen (SRT/VTT) | From timestamps | vicp captions_export (SRT/VTT/ASS) | P0 | whisper |
| 95 | Word-level timestamps | WhisperX word-level timing | vicp STT (faster-whisper word timings) | P0 | whisper |

## Publishing & export

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 96 | Export bundle | publishers/export_bundle.py | vicp render output MP4; partial | P1 | - |
| 97 | Platform profiles (export) | Platform-specific export presets | vicp gap | P1 | - |

## Configuration & runtime

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 98 | config.yaml (Pydantic) | LLM/budget/checkpoint/output/paths validated | vicp config.py + .env; partial | P1 | pydantic |
| 99 | .env key management | env_loader.py | vicp .env.example; partial | P2 | - |
| 100 | Makefile setup | make setup/test/demo | vicp docker compose + uv; different | P2 | - |

## Docs

| # | Feature | Description | vicp mapping | Priority | Deps |
|---|---|---|---|---|---|
| 101 | docs/PROVIDERS.md | Full provider setup guide with pricing/free tiers | vicp README; could add provider doc | P2 | - |
| 102 | docs/ARCHITECTURE.md | Technical reference | vicp README; partial | P2 | - |
| 103 | AGENT_GUIDE.md | Operating guide/agent contract | vicp README; partial | P2 | - |

## License note

OpenMontage is licensed **AGPL-3.0**. This matrix documents features/ideas only. Any reuse of OpenMontage *code* in vicp (MIT) would require AGPL compliance (source disclosure). Recommended: reimplement ideas independently or keep as separate AGPL module. No code copied in this analysis.
