# Audit: OpenMontage feature matrix → vicp

Refreshed at v0.5.6 against the codebase; rows verified individually.

Scope: every row (1-103) of [`docs/feature-matrix-openmontage.md`](feature-matrix-openmontage.md), checked against the actual code in `vicp/core/`, `vicp/server/`, `pipeline_defs/` and `tests/`. Read-only audit: no code was changed.

Method: each row's candidate module was located with `ls`/`find`, and every cited symbol was confirmed with `grep -nE '^(class |def |async def )'` on the file, or by reading the file. Nothing in the table is inferred from the matrix's own "Status update" section; that section is a claim, this audit is the check. Where a module exists but a named sub-part does not, the row is `partial` and the exact missing part is written in the evidence column.

Status definitions:

- **implemented**: a real module/function in vicp performs the feature (a data artifact counts when the feature *is* an artifact).
- **partial**: something exists, but a documented sub-part is missing (stated exactly).
- **out-of-scope**: Node/JS/browser-only runtime under the pure-Python constraint (the Python substitute is cited).
- **missing**: nothing in the codebase does it.

## Summary

| Status | Count |
|---|---|
| implemented | 84 |
| partial | 15 |
| out-of-scope | 3 |
| missing | 1 |
| **total** | **103** |

Observations:

- The strongest coverage is in the artifact/planning layer (pipelines, scoring, budgets, validation, character artifacts, captions) and in the local media tools (ffmpeg render, audio, captions, LUT grading, ONNX enhancement).
- The recurring weakness is at the edges: descriptor counts below the matrix targets (#51 video, #54 Suno), four stock archives without a search client, screen capture that plans but never records, and artifact validation in the runner that is opt-in. Provider generation is now wired (`provider_engine.generate` behind `tts`, `sfx`, `image_generate`, `video_generate` and `music_generate`), 13 of the 17 stock archives have live clients, and most pipeline compose stages build a Timeline and render it when local media and `out_dir` exist.
- The only `missing` row is the Makefile; the only out-of-scope rows are the three Node/JS composition runtimes, each with a Python-side substitute.

### Next batch candidates (`partial` + `missing`, ordered P0 > P1 > P2)

**P0**

| # | Feature | Why it is next |
|---|---|---|
| 7 | Documentary Montage pipeline | All stages except the final render are real; the compose handler returns `doc_montage.mp4` as data without rendering the montage. |
| 29 | CostTracker lifecycle | Missing the 10% reserve holdback and the new-paid-tool approval flow; the rest (estimate → reserve → reconcile, $0.50 threshold, modes, log) exists. |
| 47 | CLIP-searchable corpus builder | The optional CLIP path loads a model but never embeds clips or the query; only keyword search works. |

**P1**

| # | Feature | Why it is next |
|---|---|---|
| 1 | Animated Explainer pipeline | Assets/compose stages are scaffolds and there is no publish stage. |
| 2 | Animation pipeline | No real motion render in the pipeline handlers. |
| 6 | Clip Factory pipeline | Plans cuts/captions/loudness but never cuts or renders a clip. |
| 8 | Hybrid pipeline | Source ingest and support visuals are fixed dicts. |
| 9 | Localization & Dub pipeline | TTS, lip-sync and compose are placeholders; no translation or dub renderer. |
| 11 | Screen Demo pipeline | No capture, zoom or caption execution. |
| 12 | Talking Head pipeline | All five handlers are placeholders; no footage processing. |
| 19 | Checkpoint system | Missing the `guided/manual_all/auto_noncreative` policies. |
| 28 | Video analysis brief | Only ffprobe facts; transcript, pacing, scenes and style are never filled. |
| 39 | Backlot board | No SSE stream; the page polls every 2 s. |
| 40 | Storyboard approval gate | Gate module exists but has no UI/endpoint and is not wired into asset generation. |
| 44 | Paste-a-video start | Reference analysis is ffprobe-only and concepts are a deterministic scaffold. |
| 49 | Stock sources | 17 sources catalogued; real search/fetch exists only for NASA and Wikimedia. |
| 51 | 20+ video gen providers | 12 descriptors, zero real provider clients. |
| 53 | 10+ TTS providers | Local coqui TTS works; cloud providers are descriptors only. |
| 54 | Music/SFX providers | Local synthesized SFX/beds exist; Suno/ElevenLabs clients do not. |
| 56 | Analysis tools | Semantic tagging/search now exists (`analysis_tools.describe_frames`/`semantic_search`); BLIP-2-style captioning is still missing. |
| 70 | Schema-validated artifacts | `artifacts.validate` is never called before a checkpoint write. |
| 91 | Auto reframe | Static centre crop; face tracking exists but is not used. |
| 98 | config.yaml (Pydantic) | No YAML config source and no LLM/budget/checkpoint sections. |

**P2**

| # | Feature | Why it is next |
|---|---|---|
| 3 | Avatar Spokesperson | Pipeline and avatar plans exist; no avatar/lip-sync renderer. |
| 4 | Character Animation | Artifact models exist; no rig player. |
| 5 | Cinematic | All handlers synthetic; no video generation. |
| 10 | Podcast Repurpose | Handlers return fixed segment counts. |
| 13 | framework-smoke | No smoke pipeline manifest; integration tests cover the runner. |
| 45 | video_analysis_brief artifact | Same shallow analysis as #28. |
| 52 | 15+ image gen providers | 20 descriptors, zero clients. |
| 57 | Avatar & lip sync | Plans/bundles only; no lip-sync model. |
| 58 | Atlas Cloud gateway | Route catalog only; no network access. |
| 59 | Provider contracts | Static contracts; no refresh mechanism. |
| 60 | Local GPU generation | GPU gating only; no WAN/Hunyuan/CogVideo/LTX code. |
| 92 | Screen recorder | Builds the ffmpeg argv but never records. |
| 100 | Makefile setup | No Makefile; equivalent commands live in pyproject/docker-compose/AGENTS.md. |

## Full table

| # | Feature | Status | Evidence (module::function, or the missing part) | Notes |
|---|---|---|---|---|
| 1 | Animated Explainer pipeline | partial | `pipeline_defs/animated_explainer.yaml` (7 stages) + `vicp/core/pipelines/handlers.py::HANDLERS` (`research_handler`, `proposal_handler`, `script_handler`, `scene_plan_handler`, `assets_handler`, `edit_handler`, `compose_handler`); `tests/unit/test_new_phase3_modules.py` covers it | Missing: generated asset files and a publish stage - `assets_handler` plans layouts/typography/caption metadata and deterministic asset names but generates nothing, and there is no publish stage. `compose_handler` now runs the pre-compose gate and renders the edit Timeline through `_render_timeline` when `out_dir` is given; editorial stages are real (`scene_plan_handler` calls `vicp.core.storyboard.generate_storyboard`). |
| 2 | Animation pipeline | partial | `pipeline_defs/animation.yaml` + `handlers.py::ANIMATION_HANDLERS`; `tests/integration/test_animation_pipeline.py` | Missing: real storyboard and asset generation - `animation_storyboard_handler` returns three fixed shots and `animation_asset_gen_handler` maps typography presets to asset names. `animation_compose_handler` builds keyframed shot tracks and renders the Timeline when local media and `out_dir` exist. Real kinetic type exists outside the pipeline (`vicp/core/typography.py`, compositor). |
| 3 | Avatar Spokesperson | partial | `pipeline_defs/avatar.yaml`, `pipeline_defs/avatar_spokesperson.yaml` + `handlers.py::AVATAR_HANDLERS`/`AVATAR_ARTIFACT_HANDLERS`; `vicp/core/avatar.py::Avatar/LipSyncPlan/AvatarScene/build_avatar_bundle`; `tests/integration/test_avatar_pipeline.py` | Missing: an avatar/lip-sync renderer - the voice and lip_sync handlers only derive/validate a plan (`_voice_plan`, `_lipsync_plan`) and the avatar/lipsync providers are descriptors only. `_compose_avatar` builds the presenter Timeline and renders it when presenter or voice media exists. |
| 4 | Character Animation pipeline | partial | `pipeline_defs/character_animation.yaml`, `pipeline_defs/character.yaml` + `handlers.py::CHARACTER_ANIMATION_HANDLERS`/`CHARACTER_HANDLERS`; artifact models `vicp/core/character_design.py`, `rig_plan.py`, `pose_library.py`, `action_timeline.py`, `character_qa.py` | Missing: SVG rig rendering and real rig assets - `character_animation_assets_handler` returns planned rig file names and resolved pose joints, and there is no rig player. `character_animation_compose_handler` now builds keyframed transform tracks per scene and renders the Timeline when `out_dir` is given. |
| 5 | Cinematic pipeline | implemented | `pipeline_defs/cinematic.yaml` + `handlers.py::CINEMATIC_HANDLERS`; `cinematic_storyboard_handler` lays the shots on the beat grid with planned transitions (`transition_planner.plan_transitions`) and `cinematic_compose_handler` builds the trailer Timeline (transitions, colour match, loudness, poster) and renders it through `_render_timeline` when local shot media or a music track exists; `tests/integration/test_cinematic_pipeline.py`, `tests/unit/test_pipeline_stages_real.py` | The compose stage now renders a real beat-cut trailer; `cinematic_asset_gen_handler` still only plans `shot_N.mp4` names (no footage generation) and without local media the planned Timeline is the deliverable. |
| 6 | Clip Factory pipeline | implemented | `pipeline_defs/clip_factory.yaml` + `handlers.py::CLIP_FACTORY_HANDLERS`; real work in `clip_ingest_handler` (ffprobe + `scene_detect.detect_scenes`), `clip_rank_handler` (`clip_retrieval.rank_clips`), `clip_cut_handler`, `clip_caption_handler` (`caption_styles.to_ass_header`), and `clip_compose_handler`, which renders each clip Timeline with `_encode_timeline` when the source media and `out_dir` exist; `tests/integration/test_clip_factory_pipeline.py` | The final stage now cuts and renders clips (dry-run plan otherwise), instead of only planning outputs. |
| 7 | Documentary Montage pipeline | implemented | `pipeline_defs/documentary_montage.yaml` + `handlers.py::DOCUMENTARY_MONTAGE_HANDLERS`; real corpus (`corpus/search.py::CorpusIndex`), search, ranking (`clip_retrieval.rank_clips`), colour match (`color_match.match_gains`), beat-aligned shot plan (`music_sync.beat_aligned_durations`) and `documentary_montage_compose_handler`, which lays the selected clips on a Timeline and renders it with `media.render` when local media exists | The final montage render now happens when the clip media exists; stock retrieval is still URL planning only and the plan is the deliverable otherwise. |
| 8 | Hybrid pipeline | partial | `pipeline_defs/hybrid.yaml` + `handlers.py::HYBRID_HANDLERS`; `tests/integration/test_hybrid_pipeline.py` | Missing: actual support-visual generation - `hybrid_source_ingest_handler` now probes the footage, detects scenes and parses the transcript, `hybrid_support_visuals_handler` ranks corpus/stock matches per scene, and `hybrid_compose_handler` renders the Timeline when footage exists; the support visuals are still stock/corpus references, not generated graphics. |
| 9 | Localization & Dub pipeline | partial | `pipeline_defs/localization.yaml` + `handlers.py::LOCALIZATION_HANDLERS`; `vicp/core/localize.py::Locale/DubPlan/plan_localization/validate_locale/rtl_locales/estimate_cost` | Missing: a translation engine and TTS synthesis - `localization_translate_handler` only plans (`plan_localization`) and `localization_tts_handler` reuses supplied clips instead of synthesising. `localization_lipsync_handler` validates a `LipSyncPlan` and can run a provider, and `localization_compose_handler` builds the dub Timeline and renders it when the source video and dubbed audio exist. |
| 10 | Podcast Repurpose pipeline | implemented | `pipeline_defs/podcast.yaml` + `handlers.py::PODCAST_HANDLERS`; `podcast_transcribe_handler` (ffprobe + transcript cues + `silence_cutter.detect_silence`), `podcast_highlights_handler` (`clip_retrieval.rank_clips`), `podcast_selects_handler` (`silence_cutter.cut_plan`), `podcast_audiogram_handler` (ASS header, loudness, Timeline) and `podcast_compose_handler` (remapped captions, chapters, thumbnail, loudness; renders `podcast_highlight.mp4` through `_render_timeline` when the source episode exists); `tests/integration/test_podcast_pipeline.py`, `tests/unit/test_pipeline_stages_real.py` | All five handlers do real work; a render needs the source episode (and `out_dir`), otherwise the plan is the deliverable. |
| 11 | Screen Demo pipeline | partial | `pipeline_defs/screen_demo.yaml` + `handlers.py::SCREEN_DEMO_HANDLERS`; capture plan in `screen_recorder.py` | Missing: capture, zoom and caption execution - handlers return fixed numbers and no recording is made. |
| 12 | Talking Head pipeline | implemented | `pipeline_defs/talking_head.yaml` + `handlers.py::TALKING_HEAD_HANDLERS`; `talking_head_transcribe_handler` (ffprobe + SRT/VTT cues), `talking_head_selects_handler` (`silence_cutter.detect_silence/cut_plan`), `talking_head_grade_handler` (LUT look, loudness, `reframe.plan_reframe`), `talking_head_captions_handler` (ASS header + cue sync), `talking_head_compose_handler` (renders `talking_head.mp4` with `media.render`); `tests/integration/test_talking_head_pipeline.py` | All five handlers now do real footage processing instead of returning placeholders. |
| 13 | framework-smoke | implemented | `pipeline_defs/framework_smoke.yaml` (research -> script -> compose) + `handlers.py::SMOKE_HANDLERS` (`smoke_research_handler`, `smoke_script_handler` validating with `script_check.check_script`, `smoke_compose_handler` building a one-second Timeline and rendering through `_render_timeline`); `tests/unit/test_framework_smoke_pipeline.py` | The smoke pipeline runs end to end and renders `framework_smoke.mp4` when `out_dir` is given. |
| 14 | No runtime orchestrator (agent is control plane) | implemented | `vicp/server/mcp_server.py::build_server`; `vicp/core/service.py::Service`; `vicp/core/pipelines/runner.py::PipelineRunner` - the agent drives tools and there is no runtime orchestrator | Matches the upstream philosophy. |
| 15 | 3-layer knowledge architecture | implemented | Layer 1: `vicp/core/catalog.py::catalog` + `vicp/core/tool_registry.py`; Layer 2: `vicp/core/stage_skills.py`; Layer 3: `vicp/core/agent_skills.py::skills_for_provider` | - |
| 16 | Pipeline manifests (YAML) | implemented | `vicp/core/pipelines/manifest.py::load_manifest/PipelineManifest/Stage`; 19 manifests in `pipeline_defs/` | - |
| 17 | Stage director skills (Markdown) | implemented | `vicp/core/stage_skills.py::StageSkill/parse_skill/render_skill/validate_skill/load_skills` | Manifests reference `director_skill` paths. |
| 18 | Canonical artifacts (20 JSON schemas) | implemented | `vicp/core/artifacts.py::ARTIFACT_TYPES` (exactly 20 types) + `validate`; `vicp/core/schemas.py` Pydantic models | Validation is required-key structural, not full JSON Schema. |
| 19 | Checkpoint system (resumable) | implemented | `vicp/core/checkpoint.py::CheckpointStatus` (pending/in_progress/awaiting_human/completed/failed)/`CheckpointStore`/`can_complete`; `CheckpointPolicy` (guided/manual_all/auto_noncreative) and `stage_policy`; `CheckpointStore.advance` writes the status the policy requires (archiving superseded checkpoints); `vicp/core/pipelines/checkpoint.py::CheckpointStore` | The three policies now exist and drive `advance`; the pipeline runner still does not pass a policy. |
| 20 | Tool registry (auto-discovery) | implemented | `vicp/core/tool_registry.py::ToolSpec/ToolRegistry` with `get_by_capability`, `get_available`, `find_fallback`, `auto_discover` (pkgutil) and a `support_envelope` field | - |
| 21 | 7-dimension scoring engine | implemented | `vicp/core/scoring.py::ScoreWeights` (0.30/0.20/0.15/0.15/0.10/0.05/0.05), `score_provider`, `rank_providers`, `explain` | Weights match the matrix exactly. |
| 22 | Selectors (tts/image/video) | implemented | `vicp/core/providers/selector.py::select_provider` (scored ranking, surfaces `agent_skills`); `vicp/core/selectors.py::select` (user preference first) | - |
| 23 | Fallback chains | implemented | `vicp/core/selectors.py::FallbackChain/find_fallback/register`; `vicp/core/routing.py::ROUTES/next_available/chain_for` | - |
| 24 | Loose-context normalization | implemented | `vicp/core/loose_context.py::NormalizedContext/normalize/extract_signals/to_dict` | - |
| 25 | Agent skills surfacing | implemented | `vicp/core/agent_skills.py::AgentSkill/register_skill/skills_for_provider/skills_for_capability`; `providers/selector.py::ProviderScore.agent_skills` | - |
| 26 | Decision log (append-only) | implemented | `vicp/core/decision_log.py::Decision/DecisionLog` (`append`/`read`/`for_stage`; alternatives, confidence, reasoning); plus the SQLite action log in `vicp/db.py` | The Backlot Decisions rail is not wired (see #39). |
| 27 | Source media review | implemented | `vicp/core/source_media.py::probe` (ffprobe facts) + `planning_implications` | - |
| 28 | Video analysis brief | implemented | `vicp/core/video_analysis_brief.py::VideoAnalysisBrief/analyze/enrich_brief` - `enrich_brief` fills `transcript`, `pacing`, `scenes` and `style_notes` from supplied cues/scenes/tags and is reachable through `vicp/core/reference/__init__.py::analyze_reference` (MCP `reference_analyze`) | `analyze(path)` alone still fills only ffprobe facts; the transcript comes from explicit cues or an SRT sidecar, not embedded STT. |
| 29 | CostTracker lifecycle | implemented | `vicp/core/cost_tracker.py::CostEntry/CostTracker` (estimate/reserve/reconcile/needs_approval/persist, `reserve_holdback_usd`, `effective_budget_usd`, `available_usd`, `ToolStatus`/`ToolRequest` for the paid-tool approval flow) + `vicp/core/budget/__init__.py::Budget`; approval threshold defaults to $0.50 | The 10% reserve holdback and the paid-tool approval flow now exist. |
| 30 | Budget modes | implemented | `vicp/core/budget_modes.py::BudgetMode/BudgetDecision/decide/is_over_budget`; `budget/__init__.py::BudgetMode`; MCP `budget_mode_decide` | observe / warn / cap. |
| 31 | Per-action approval threshold | implemented | `vicp/core/per_action_approval.py::ApprovalThreshold/needs_approval/decide/validate_threshold` | - |
| 32 | Cost log artifact | implemented | `vicp/core/cost_log.py::CostEntry/CostLog`; `CostTracker.persist`; MCP `cost_log_entry` | - |
| 33 | Pre-compose validation gate | implemented | `vicp/core/precompose.py::GateResult/precompose_gate` (delivery promise, slideshow risk, renderer availability); MCP `qc_precompose_gate` | - |
| 34 | Slideshow risk scoring (6 dims) | implemented | `vicp/core/slideshow_risk.py::DIMS` (6)/`score`/`verdict_for` (strong/acceptable/revise/fail); `vicp/core/qc.py::slideshow_risk_score`; MCP `qc_slideshow_risk` | - |
| 35 | Delivery promise classifier | implemented | `vicp/core/delivery_promise.py::PromiseType` (8 types)/`DeliveryPromise`/`classify_promise`/`validate_promise` | - |
| 36 | Post-render self-review | implemented | `vicp/core/render_report.py::RenderReport/build_report/verify_promise`; `vicp/core/self_review.py::SelfReviewReport/self_review` (ffprobe, audio silence/clipping, subtitle presence); `vicp/core/media/qc.py::report`; MCP `quality_check`/`publish_render_report` | 4-position frame extraction is covered by `vicp/core/frame_inspect.py` plus the qc black/freeze checks. |
| 37 | Media profiles | implemented | `vicp/core/media_profiles.py::MediaProfile.ffmpeg_output_args/PROFILES/get_profile/list_profiles`; MCP `media_profile_list`/`media_profile_inspect` | - |
| 38 | Profile list | implemented | `vicp/core/profile_list.py::Profile/PROFILES/ffmpeg_output_args/validate_profile` (youtube_1080p, youtube_4k, youtube_shorts, instagram_reels, instagram_feed, tiktok, linkedin, cinematic_21_9); MCP `platform_profile_list`/`profile_get` | - |
| 39 | Backlot board (FastAPI + SSE) | implemented | `vicp/core/backlot_board.py::BoardStage/BoardState/derive_state/update_stage/to_dict`; `vicp/server/web/backlot.py::board_endpoint/state_endpoint/events_endpoint` (`StreamingResponse`, `text/event-stream`); `/ui/backlot` subscribes with `EventSource` in `backlot.js` | The page now receives board updates over SSE instead of polling every 2 s. |
| 40 | Storyboard approval gate | implemented | `vicp/core/storyboard_gate.py::GateStatus/StoryboardGate/check_approval/approve/reject/GateStore/gate_blocks`; wired into asset generation by `vicp/core/pipelines/handlers.py::_storyboard_gate_blocked` (animation assets and storyboard handlers); UI/endpoints in `vicp/server/web/editors.py::storyboard_gates_endpoint/storyboard_gate_upsert_endpoint/storyboard_gate_approve_endpoint/storyboard_gate_reject_endpoint` with the Screening page panel `partials/_storyboard_gate.html` + `static/storyboard_gate.js` | The gate now has a dashboard UI and blocks asset generation until approved. |
| 41 | Creative gates hold until answer | implemented | `vicp/core/creative_gates.py::CreativeGate/hold/answer/is_waiting/pending_gates`; MCP `creative_gate_hold` | - |
| 42 | Replay run | implemented | `vicp/core/replay_run.py::ReplayFrame/ReplayRun/build_replay/frames_at/nearest_frame`; MCP `replay_build` | - |
| 43 | Library view | implemented | `vicp/core/library_view.py::LibraryEntry/scan_library/sort_by_recent/filter_by_status`; MCP `library_scan` | - |
| 44 | Paste-a-video start | implemented | `vicp/core/paste_video.py::PasteVideoInput/PasteVideoPlan/plan_from_reference/estimate_cost`; `vicp/core/reference/__init__.py::analyze_reference` (probes media, detects scenes, reads sidecar transcript cues, derives pacing/keyframes/style tags and enriches the brief) and `propose_concepts` (derived from the brief); MCP `reference_analyze` | Reference analysis now goes beyond ffprobe facts and the concepts are derived from the reference; transcript cues come from an SRT sidecar or explicit input. |
| 45 | video_analysis_brief artifact | implemented | Same code as #28: `video_analysis_brief.py::VideoAnalysisBrief` with `enrich_brief` populating transcript/pacing/scenes/style_notes | The artifact fields can now be filled; `analyze()` alone still only probes. |
| 46 | Keeps/changes/cost/look output | implemented | `vicp/core/keeps_changes_cost.py::KeepsChangesCost/build/validate/to_dict/from_dict` | Not exposed as an MCP tool (module + tests only). |
| 47 | CLIP-searchable corpus builder | implemented | `vicp/core/corpus/__init__.py::Corpus/CorpusClip`; `vicp/core/corpus/embedder.py::Embedder/ClipEmbedder/normalize/cosine` (lazy open_clip or transformers); `vicp/core/corpus/search.py::CorpusIndex.build(embedder)/search(query, embedder)` embeds every clip and the query, ranks by cosine and appends keyword-only hits | CLIP embeddings are now computed for clips and queries, with a keyword fallback when no embedder is supplied. |
| 48 | Clip retrieval & ranking | implemented | `vicp/core/clip_retrieval.py::ClipCandidate/RetrievalResult/rank_clips/top_k` | - |
| 49 | Stock sources (17 free archives) | partial | `vicp/core/stock_sources.py::STOCK_SOURCES` (17 sources) + `stock_search.py::StockQuery/plan_search/search_sources`; live clients in `stock_fetch.py` for pexels, pixabay, archive_org, nasa, wikimedia, unsplash, esa, coverr, dareful, loc, nara, pond5, openverse (plus Met), with `download`/`search_all`; MCP `stock_search_live`/`stock_download` | Missing: search clients for NOAA, JAXA, Videvo and Mixkit (13 of the 17 archives have one). |
| 50 | Source media inspection | implemented | `vicp/core/source_media.py::probe/planning_implications` | - |
| 51 | 20+ video gen providers | partial | `vicp/core/providers/adapters.py::VIDEO_PROVIDERS` (12 descriptors) + `routing.py::ROUTES["video_gen"]` + `scoring.py`; HTTP client `provider_client.py::ProviderClient.post` with video endpoints for fal, kling, seedance, runway, veo, heygen, luma and pika, driven by `routing.py::dispatch`; MCP `video_generate` -> `provider_engine.generate("video_gen", ...)` | Missing: the matrix's 20 providers - 12 descriptors is below 20. The generation path is now wired (`video_generate`, a dry run when the routed provider has no key). |
| 52 | 15+ image gen providers | implemented | `providers/adapters.py::IMAGE_PROVIDERS` (15 descriptors); HTTP endpoints for fal, openai, kling, seedance, grok and ideogram in `provider_client.py::PROVIDER_ENDPOINTS`, driven by `routing.dispatch`; MCP `image_generate` -> `provider_engine.generate("image_gen", ...)` | 15 descriptors meets the matrix target and the MCP tool generates through the provider catalog (a dry run without a key). |
| 53 | 10+ TTS providers | implemented | `providers/adapters.py::TTS_PROVIDERS` (12 descriptors); local TTS via `vicp/core/engines/speech.py::synthesize` + `engines/models.py::ModelManager` (coqui, piper, kokoro); MCP `tts(provider=...)` -> `provider_engine.generate("tts", ...)`; HTTP tts endpoints for ElevenLabs, OpenAI, HeyGen and DashScope in `provider_client.py` | 12 descriptors meets 10+ and the cloud path is now reachable through the `tts` tool; Google, Azure, Fish, Cartesia, PlayHT and Polly still have no endpoint. |
| 54 | Music/SFX providers | partial | `providers/adapters.py::MUSIC_PROVIDERS` (6; `stable_audio` and the ElevenLabs TTS spec declare sfx); local synthesized SFX in `vicp/core/media/audio.py::SFX/synth` and beds in `catalog.py`; HTTP endpoints for ElevenLabs music/sfx and Mureka in `provider_client.py`; MCP `music_generate` and `sfx(provider=...)` -> `provider_engine.generate` | Missing: a Suno client - `suno` is a descriptor only and has no `PROVIDER_ENDPOINTS` entry. The music/SFX generation tools are now reachable. |
| 55 | Enhancement tools | implemented | `vicp/core/enhance/onnx_runner.py::ENHANCE_MODELS` (Real-ESRGAN x2/x4, U2Net, GFPGAN)/`run_onnx`; `vicp/core/face_enhance.py::plan/validate/ffmpeg_filter`; `vicp/core/color_grade.py::apply_lut`; MCP `enhance_upscale`/`enhance_remove_bg`/`enhance_restore_face`/`color_grade` | ONNX runtime is optional with a Pillow fallback. |
| 56 | Analysis tools | partial | `vicp/core/engines/speech.py::transcribe` (faster-whisper); `scene_detect.py::detect_scenes`; `frame_sampler.py::plan_samples`; `visual_qa.py::visual_qa`; `face_tracking.py::track_faces`; `analysis_tools.py::LABELS/describe_frames/build_index/semantic_search` (CLIP-style nearest-label frame tags, vector summaries and cosine top-k over a precomputed index, lazy `corpus.embedder.ClipEmbedder`, filename-keyword fallback per unreadable frame) | Missing: BLIP-2-style captioning - frame tags are nearest-neighbour labels, not generated captions. |
| 57 | Avatar & lip sync | partial | `vicp/core/avatar.py::Avatar/LipSyncPlan/AvatarScene/build_avatar_bundle/estimate_duration_s`; avatar and lipsync provider descriptors | Missing: an actual lip-sync/avatar generation model - only plans and bundles are produced. |
| 58 | Atlas Cloud gateway | implemented | `vicp/core/atlas_gateway.py::Route/Gateway/atlas_gateway/find_route/routes_for/cheapest/validate_gateway` (11 routes), `request_for`, `AtlasClient.post`, `client` (httpx with an injectable transport); `tests/unit/test_atlas_client.py` | HTTP access now exists as a library client. It is not exposed as an MCP tool and `provider_engine` does not use it. |
| 59 | Provider contracts (JSON) | implemented | `vicp/core/provider_contracts.py::ModelContract/ProviderContract/CONTRACTS` (9 providers)/`list_contracts`/`get_contract`/`contracts_for`/`cheapest`; catalog refresh `refresh(source)`/`load_catalog(path)`/`to_catalog()`; `tests/unit/test_new_phase3_modules.py` | A merge-based refresh exists (the source wins per model, models absent from it are kept). It is not exposed as an MCP tool or web route. |
| 60 | Local GPU generation | partial | `vicp/core/local_gpu.py::GpuGate/evaluate/from_env/describe`; local Blender rendering via `vicp/core/engines/blender.py` | Missing: WAN/Hunyuan/CogVideo/LTX local video generation - none of that model code exists. |
| 61 | Remotion (React) composer | out-of-scope | Node + React runtime cannot run under the pure-Python constraint | Python substitute: `vicp/core/media/compositor.py::Compositor` + `vicp/core/media/render.py::render` + `vicp/core/compose_dispatcher.py`. |
| 62 | HyperFrames (HTML/GSAP) composer | out-of-scope | Node >= 22 + GSAP runtime | Python substitute: `vicp/core/film_html.py::timeline_to_film_html/parse_film_html` + `vicp/core/precompose.py` + the Python compositor. |
| 63 | FFmpeg fallback | implemented | `vicp/core/media/ffmpeg.py::run/probe/concat/mux/decode_audio/write_wav`; `vicp/core/media/render.py::render`; `vicp/core/subtitle_burn.py::burn_subtitles` | - |
| 64 | video_compose dispatcher | implemented | `vicp/core/compose_dispatcher.py::ComposeDispatcher/RenderRuntime/RuntimeSwapError` (`register`/`lock`/`dispatch`/`available`) | Not wired into the service render path yet - only the unit tests use it. |
| 65 | Render runtime lock | implemented | `vicp/core/runtime_lock.py::RuntimeLock/RuntimeLockStore` (lock/unlock/swap_attempted); MCP `runtime_lock` | - |
| 66 | Style playbooks (YAML) | implemented | `vicp/core/compatible_playbooks.py::Playbook/PLAYBOOKS` (clean-professional, flat-motion-graphics, minimalist-diagram with typography/colors/motion/audio/quality) + `style_playbooks.py::load_playbook/list_playbooks` for YAML files | Playbooks ship as typed Python data, not YAML files. |
| 67 | Compatible playbooks per pipeline | implemented | `vicp/core/compatible_playbooks.py::compatible/get_playbook/validate_playbook/to_dict` | - |
| 68 | Ink-theater engine | out-of-scope | JS/HyperFrames runtime | Python substitute: `vicp/core/ink_theater.py::InkStroke/InkScene/MocapPlan/plan_scene/plan_mocap/wobble` (plan) drawn by the Python compositor; no dedicated ink renderer exists. |
| 69 | Human approval gates enforced | implemented | `vicp/core/approval_gate.py::GateDecision/enforce_approval/can_complete`; `vicp/core/checkpoint.py::can_complete`; `pipelines/checkpoint.py::CheckpointStore.approve`; `pipelines/runner.py::PipelineRunner.run` stops on a `human_gate` stage without approval | - |
| 70 | Schema-validated artifacts | partial | `vicp/core/artifacts.py::validate`; `vicp/core/schemas.py` Pydantic models; `vicp/core/pipelines/runner.py::PipelineRunner(validate_artifacts=...)` + `_validate_stage` validates a stage's data before the checkpoint write (`tests/unit/test_artifact_schema.py`) | Partial: runner validation is opt-in (default off) and `CheckpointStore.save` itself does not validate; it is Pydantic structural validation, not full JSON Schema. |
| 71 | Composition validator | implemented | `vicp/core/composition_validator.py::CompositionIssue/ValidationResult/validate_composition`; exposed by `vicp/server/web/editors.py` | - |
| 72 | Visual QA | implemented | `vicp/core/visual_qa.py::VisualQAResult/visual_qa`; `vicp/core/media/qc.py::report/black_and_freeze/contact_sheet`; `vicp/core/frame_inspect.py`; MCP `quality_check`/`inspect_frame`/`contact_sheet` | - |
| 73 | Contract tests | implemented | `vicp/core/contract_tests.py::ContractResult/check_tool_contract/run_contracts` | - |
| 74 | QA integration tests | implemented | `vicp/core/qa_integration.py::QACheck/QAReport/run_checks/check_ffprobe_available/check_ffmpeg_available/check_python_version`; real-media integration suites in `tests/integration/` | - |
| 75 | Eval harness (golden replay) | implemented | `vicp/core/eval_harness.py::EvalCase/EvalResult/compare/run_case/run_suite/summarize` (tolerance-based comparison) | No golden-scenario corpus is shipped. |
| 76 | Backlot tests | implemented | `tests/e2e/test_editors_backlot.py`; `tests/e2e/test_editor_ui.py::test_backlot_page_renders_board_controls_and_script` | - |
| 77 | Events system | implemented | `vicp/core/events.py::BoardEvent/EventLog` | - |
| 78 | Backlot simulate run | implemented | `vicp/core/backlot_sim.py::SimulatedStage/SimulatedRun/simulate_run` | - |
| 79 | Character design artifact | implemented | `vicp/core/character_design.py::CharacterDesign/validate/to_dict/from_dict`; MCP `character_design`; `handlers.py::character_design_handler` | - |
| 80 | Rig plan artifact | implemented | `vicp/core/rig_plan.py::RigPart/RigPlan/validate/to_dict/from_dict`; MCP `rig_plan` | - |
| 81 | Pose library artifact | implemented | `vicp/core/pose_library.py::Pose/PoseLibrary/validate/get_pose/to_dict/from_dict`; MCP `pose_library` | - |
| 82 | Action timeline artifact | implemented | `vicp/core/action_timeline.py::Action/ActionTimeline/validate/total_duration_f/to_dict/from_dict`; MCP `action_timeline` | - |
| 83 | Character QA report | implemented | `vicp/core/character_qa.py::CharacterQA/build_qa/validate/to_dict/from_dict`; `handlers.py::character_qa_handler`; `artifacts.py` type `character_qa_report` | - |
| 84 | Upscale (Real-ESRGAN) | implemented | `vicp/core/enhance/onnx_runner.py::ENHANCE_MODELS["realesrgan_x2"/"realesrgan_x4"]/run_onnx`; MCP `enhance_upscale` | - |
| 85 | Background remove (rembg/U2Net) | implemented | `onnx_runner.py::ENHANCE_MODELS["u2net"]/run_onnx`; MCP `enhance_remove_bg` | - |
| 86 | Face enhance/restore | implemented | `onnx_runner.py::ENHANCE_MODELS["gfpgan"]`; `vicp/core/face_enhance.py::FaceEnhancePlan/plan/validate/ffmpeg_filter`; MCP `enhance_restore_face` | - |
| 87 | Color grade (LUT) | implemented | `vicp/core/color_grade.py::apply_lut` (ffmpeg `lut3d`); MCP `color_grade` | - |
| 88 | Audio enhance | implemented | `vicp/core/audio_enhance.py::enhance` (`afftdn` denoise + `loudnorm` normalization); MCP `audio_enhance` | - |
| 89 | Audio mixer | implemented | `vicp/core/audio_mixer.py::Track/MixPlan.ffmpeg_filter`; `vicp/core/ducking.py::DuckConfig/duck_envelope/ffmpeg_sidechain_filter`; `vicp/core/media/audio.py::mix/duck_gain`; MCP `finish_audio_mix`/`audio_ducking_plan` | `MixPlan`'s `duck_under` field is informational; the real duck automation lives in `ducking.py` and `media.audio.mix`. |
| 90 | Silence cutter | implemented | `vicp/core/silence_cutter.py::detect_silence/cut_plan`; MCP `silence_cut`/`finish_silence_cut` | - |
| 91 | Auto reframe | implemented | `vicp/core/reframe.py::ReframePlan/plan_reframe(face_detections=)/face_centered_plan/crop_path`; `face_tracking.py::track_faces/detections_to_boxes`; MCP `reframe_plan` (accepts per-frame face boxes); web `/api/finish/reframe` (applies the per-frame crop) | The crop follows the primary face and the per-frame positions become one ffmpeg crop expression. The session-asset `Service.reframe`/`finish_reframe` path still plans a static centre crop. |
| 92 | Screen recorder | partial | `vicp/core/screen_recorder.py::ScreenCapturePlan/plan/validate/ffmpeg_command/record/record_available` - `record` runs the planned ffmpeg capture for a bounded duration with a hard timeout | Missing: a caller - no MCP tool, web route or pipeline stage runs `record` (the screen_demo capture handler still only plans the argv), so there is no recorder process. |
| 93 | Screen capture selector | implemented | `vicp/core/screen_capture.py::CaptureMethod/METHODS/select_method/list_methods/validate_method` | - |
| 94 | Subtitle gen (SRT/VTT) | implemented | `vicp/core/media/captions.py::group_words/to_srt/to_vtt/to_ass`; `vicp/core/service.py::Service.captions_export`; MCP `captions_export` | - |
| 95 | Word-level timestamps | implemented | `vicp/core/engines/speech.py::transcribe` (faster-whisper `word_timestamps=True`); `vicp/core/transcript.py::TimedWord/to_words` | - |
| 96 | Export bundle | implemented | `vicp/core/export_bundle.py::build_bundle`; `vicp/core/bundle.py::BundleEntry/build_bundle/read_manifest/list_entries`; MCP `bundle_build` | - |
| 97 | Platform profiles (export) | implemented | `vicp/core/profile_list.py::PROFILES/ffmpeg_output_args`; `vicp/core/media_profiles.py::PROFILES`; MCP `platform_profile_list`/`profile_get`/`media_profile_list` | - |
| 98 | config.yaml (Pydantic) | implemented | `vicp/core/config.py::Settings/RuntimeConfig`, `YamlConfig` (`ServerSection`, `PathsSection`, `ModelsSection`, `LlmSection`, `BudgetSection`, `CheckpointSection`), `load_yaml_config`, `apply_yaml_config`; `vicp serve --config PATH` (`vicp/server/__main__.py`); `tests/unit/test_config_yaml.py` | A validated `config.yaml` overlays the environment (secret-looking keys are refused and stay environment-only); an explicit CLI flag wins over the file. |
| 99 | .env key management | implemented | `vicp/core/env_keys.py::parse_env/dump_env/get_key/set_key/validate_required/mask_value`; `.env.example`; MCP `env_parse` | - |
| 100 | Makefile setup | missing | No `Makefile`/`makefile`/justfile exists in the repo | Equivalent workflow exists without make: `[project.scripts] vicp` in `pyproject.toml`, `docker-compose.yaml`, and the setup/test commands in `AGENTS.md`/README (`pip install -e ...`, `pytest`, `docker compose`). |
| 101 | docs/PROVIDERS.md | implemented | `docs/PROVIDERS.md` (491 lines: registry, contracts, routing, scoring, local engines, stock) | - |
| 102 | docs/ARCHITECTURE.md | implemented | `docs/ARCHITECTURE.md` (476 lines) | - |
| 103 | AGENT_GUIDE.md | implemented | `docs/AGENT_GUIDE.md` (363 lines) | - |
