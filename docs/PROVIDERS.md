# Providers

How vicp talks to media engines and model providers: what ships in the box, what is
optional, what is local and free, how provider selection works, and how to configure each
piece.

This page documents what the code actually contains. In vicp a *provider* is a typed
descriptor (`ProviderSpec`) used for ranking and routing a capability; the media work
itself runs in `vicp/core/engines/` and `vicp/core/media/`. Cloud adapters are descriptors
only - no cloud provider SDK is imported by this tree - so a "provider" here never implies
a network call already exists.

- Registry: `vicp/core/providers/adapters.py`
- HTTP client: `vicp/core/provider_client.py`
- Contracts and pricing: `vicp/core/provider_contracts.py`
- Routing chains: `vicp/core/routing.py`
- Scoring and selection: `vicp/core/providers/selector.py`, `vicp/core/scoring.py`,
  `vicp/core/selectors.py`
- Local engines: `vicp/core/engines/` (`speech.py`, `models.py`, `blender.py`, `pyo_worker.py`)
- Stock archives: `vicp/core/stock_sources.py`, `vicp/core/stock_search.py`,
  `vicp/core/stock_fetch.py`
- Configuration: `vicp/core/config.py`

## 1. Configuration model

### 1.1 Process settings (`VICP_*` environment variables)

`Settings` is a pydantic-settings model with `env_prefix="VICP_"` and support for a `.env`
file (`vicp/core/config.py`). These are the only settings vicp reads as process
configuration:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VICP_DATA_DIR` | `~/.vicp` | Database, blobs, models, fonts, work files |
| `VICP_HOST` / `VICP_PORT` | `127.0.0.1` / `8765` | HTTP binding |
| `VICP_TOKEN` | unset | Bearer token for `/mcp` and `/api`; required off localhost |
| `VICP_ALLOWED_HOSTS` | `[]` (JSON list) | Extra `Host` headers accepted by the server |
| `VICP_IMPORT_ROOTS` | `[]` (JSON list) | Server folders `asset_import(path=...)` may read |
| `VICP_FFMPEG` / `VICP_FFPROBE` | from `PATH` | Media binaries |
| `VICP_BLENDER` | unset | Blender binary; unset uses the `bpy` module |
| `VICP_MAX_UPLOAD_MB` | `4096` | Upload cap for streamed assets |
| `VICP_INLINE_UPLOAD_MB` | `3` | Base64 imports (MCP caps bodies at 4 MiB) |

### 1.2 Runtime settings (SQLite, edited in the dashboard)

`RuntimeConfig` is live configuration stored in SQLite and shared by every process using
the same data directory (`vicp/core/config.py`). The provider-relevant fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `stt_model` | `small` | faster-whisper checkpoint used by `stt` |
| `tts_model` | `tts_models/en/ljspeech/vits` | coqui-tts model used by `tts` |
| `device` | `auto` | `auto`, `cpu` or `cuda` for model-backed work |
| `auto_install_models` | `true` | Download a model on first use |
| `coqui_tos_agreed` | `false` | License switch required to install XTTS (non-commercial) |
| `loudness_lufs` | `-14.0` | Render loudness target |
| `eval_enabled` | `true` | Allow sandboxed custom functions |
| `concurrency` | 1 per pool (2 for `audio`) | Jobs admitted per queue (`render`, `tts`, `stt`, `audio`, `blender`, `eval`, `install`) |

### 1.3 Provider credentials

`config.py` defines **no per-provider API-key fields**. `ProviderContract.requires_key`
and `Route.require_key` are planning metadata: they say whether a capability can complete
without credentials, not where a key is read from. Local providers need no key. If a
deployment wires a cloud engine later, that engine owns its key handling; vicp's settings
layer does not.

### 1.4 Other environment variables read outside `Settings`

| Variable | Read by | Effect |
| --- | --- | --- |
| `VICP_GRAPHICS_BACKEND` | `config.py`, `media/compositor.py` | `pillow` (default) or `skia` |
| `VICP_LOG_FILE` | `server/__main__.py` | Opt-in file logging |
| `VICP_ENHANCE_AUTO_DOWNLOAD` | `core/enhance/onnx_runner.py` | `1` allows downloading enhance models |
| `VICP_STOCK_LIVE` | `core/stock_fetch.py` | `1/true/yes/on` allows real stock-archive HTTP (search and download); off by default |
| `NARA_API_KEY` | `core/stock_fetch.py` | National Archives Catalog API key (sent as `x-api-key`); NARA search returns nothing when unset |
| `COVERR_API_KEY` | `core/stock_fetch.py` | Coverr Free Videos API key (sent as `x-api-key`); Coverr search returns nothing when unset |
| `POND5_API_KEY` | `core/stock_fetch.py` | Pond5 partner API key (sent as `Authorization: Bearer`); Pond5 search returns nothing when unset |
| `PEXELS_API_KEY` | `core/stock_fetch.py` | Pexels API key (sent as the `Authorization` header); Pexels search returns nothing when unset |
| `PIXABAY_API_KEY` | `core/stock_fetch.py` | Pixabay API key (sent as the documented `key` query parameter); Pixabay search returns nothing when unset |
| `UNSPLASH_ACCESS_KEY` | `core/stock_fetch.py` | Unsplash access key (sent as `Authorization: Client-ID`); Unsplash search returns nothing when unset |
| `VIDEO_GEN_LOCAL_ENABLED` | `core/local_gpu.py` | `1/true/yes/on` enables local GPU generation |
| `VICP_GPU_DEVICE` | `core/local_gpu.py` | GPU device name for the local-generation gate |
| `VICP_GPU_VRAM_GB` | `core/local_gpu.py` | VRAM in GB; unknown or too low blocks generation |

Internal variables set by vicp itself (not user configuration): `TTS_HOME` and
`COQUI_TOS_AGREED` (coqui model cache and license switch) and `PYO_GUI_WX`.

## 2. Provider families

Every provider below is a `ProviderSpec` with the same fields: `name`, `capabilities`,
`quality`, `control`, `reliability` (both default `0.5`), `cost_per_unit`, `latency_ms`,
`continuity` and `agent_skills`. Scores are 0-1; cost is a normalized USD figure per
billing unit; latency is milliseconds per call.

### 2.1 Video generation (`VIDEO_PROVIDERS`)

21 descriptors: fal, atlas, kling, heygen, runway, ark, veo, seedance, grok, minimax,
higgsfield, luma, pika, sora, vidu, hunyuan, cogvideo, ltx, mochi, wan and local_wan.

| Provider | Capabilities | Quality | Cost/unit | Latency (ms) | Continuity |
| --- | --- | --- | --- | --- | --- |
| `fal` | video_gen, image_gen | 0.85 | 0.05 | 30000 | 0.7 |
| `atlas` | video_gen, image_gen | 0.82 | 0.04 | 25000 | 0.7 |
| `kling` | video_gen, image_gen, tts, avatar, lipsync | 0.88 | 0.06 | 40000 | 0.8 |
| `heygen` | video_gen, avatar, tts, translate | 0.80 | 0.07 | 35000 | 0.75 |
| `runway` | video_gen | 0.90 | 0.10 | 45000 | 0.85 |
| `ark` | video_gen | 0.86 | 0.05 | 30000 | 0.75 |
| `veo` | video_gen | 0.91 | 0.12 | 60000 | 0.85 |
| `seedance` | video_gen, image_gen | 0.89 | 0.06 | 45000 | 0.82 |
| `grok` | video_gen, image_gen | 0.83 | 0.05 | 30000 | 0.72 |
| `minimax` | video_gen, tts | 0.87 | 0.05 | 35000 | 0.78 |
| `higgsfield` | video_gen | 0.88 | 0.07 | 40000 | 0.8 |
| `luma` | video_gen | 0.88 | 0.08 | 40000 | 0.8 |
| `pika` | video_gen | 0.86 | 0.06 | 45000 | 0.78 |
| `sora` | video_gen | 0.92 | 0.12 | 60000 | 0.86 |
| `vidu` | video_gen | 0.85 | 0.05 | 45000 | 0.76 |
| `hunyuan` | video_gen | 0.86 | 0.04 | 60000 | 0.78 |
| `cogvideo` | video_gen | 0.80 | 0.03 | 60000 | 0.7 |
| `ltx` | video_gen | 0.84 | 0.04 | 50000 | 0.72 |
| `mochi` | video_gen | 0.82 | 0.05 | 60000 | 0.75 |
| `wan` | video_gen | 0.84 | 0.03 | 60000 | 0.76 |
| `local_wan` | video_gen | 0.78 | 0.0 | 120000 | 0.7 |

### 2.2 Image generation (`IMAGE_PROVIDERS`)

| Provider | Capabilities | Quality | Cost/unit | Latency (ms) | Continuity |
| --- | --- | --- | --- | --- | --- |
| `fal_flux` | image_gen | 0.85 | 0.02 | 10000 | 0.6 |
| `atlas_seedream` | image_gen | 0.83 | 0.015 | 8000 | 0.6 |
| `openai_gpt_image` | image_gen | 0.90 | 0.04 | 15000 | 0.7 |
| `google_imagen` | image_gen | 0.87 | 0.03 | 12000 | 0.7 |
| `fal_flux_pro` | image_gen | 0.88 | 0.04 | 12000 | 0.7 |
| `recraft` | image_gen | 0.86 | 0.03 | 10000 | 0.65 |
| `local_diffusion` | image_gen | 0.80 | 0.0 | 20000 | 0.6 |
| `bfl_flux` | image_gen | 0.89 | 0.04 | 9000 | 0.68 |
| `grok_imagine` | image_gen | 0.84 | 0.03 | 9000 | 0.65 |
| `nano_banana` | image_gen | 0.91 | 0.04 | 11000 | 0.78 |
| `ideogram_v3` | image_gen | 0.87 | 0.03 | 10000 | 0.66 |
| `qwen_image` | image_gen | 0.85 | 0.02 | 9000 | 0.65 |
| `luma_photon` | image_gen | 0.84 | 0.025 | 8000 | 0.64 |
| `stability_sd3` | image_gen | 0.82 | 0.02 | 9000 | 0.6 |
| `hidream_i1` | image_gen | 0.86 | 0.025 | 12000 | 0.66 |

### 2.3 Text to speech (`TTS_PROVIDERS`)

| Provider | Capabilities | Quality | Cost/unit | Latency (ms) | Continuity |
| --- | --- | --- | --- | --- | --- |
| `coqui` | tts | 0.75 | 0.0 | 5000 | 0.5 |
| `elevenlabs` | tts, sfx, music | 0.92 | 0.03 | 3000 | 0.8 |
| `openai_tts` | tts | 0.85 | 0.02 | 4000 | 0.7 |
| `google_tts` | tts | 0.80 | 0.01 | 4000 | 0.7 |
| `piper` | tts | 0.70 | 0.0 | 2000 | 0.5 |
| `azure_tts` | tts | 0.84 | 0.01 | 4000 | 0.7 |
| `fish_audio` | tts | 0.86 | 0.02 | 5000 | 0.72 |
| `dashscope_tts` | tts | 0.82 | 0.01 | 4000 | 0.7 |
| `cartesia` | tts | 0.90 | 0.03 | 2000 | 0.78 |
| `playht` | tts | 0.85 | 0.02 | 2500 | 0.72 |
| `amazon_polly` | tts | 0.82 | 0.01 | 3000 | 0.7 |
| `kokoro` | tts | 0.78 | 0.0 | 1500 | 0.6 |

### 2.4 Music (`MUSIC_PROVIDERS`)

| Provider | Capabilities | Quality | Cost/unit | Latency (ms) | Continuity |
| --- | --- | --- | --- | --- | --- |
| `suno` | music | 0.90 | 0.05 | 60000 | 0.8 |
| `elevenlabs_music` | music | 0.88 | 0.04 | 30000 | 0.75 |
| `mureka` | music | 0.84 | 0.03 | 45000 | 0.7 |
| `local_musicgen` | music | 0.75 | 0.0 | 60000 | 0.6 |
| `stable_audio` | music, sfx | 0.86 | 0.03 | 25000 | 0.7 |
| `lyria` | music | 0.89 | 0.04 | 20000 | 0.72 |

### 2.5 Stock footage and images (`STOCK_PROVIDERS`)

| Provider | Capabilities | Quality | Cost/unit | Latency (ms) | Continuity |
| --- | --- | --- | --- | --- | --- |
| `pexels` | stock | 0.70 | 0.0 | 2000 | 0.5 |
| `pixabay` | stock | 0.68 | 0.0 | 2000 | 0.5 |
| `unsplash` | stock | 0.72 | 0.0 | 2000 | 0.5 |
| `archive_org` | stock | 0.60 | 0.0 | 3000 | 0.4 |
| `nasa` | stock | 0.75 | 0.0 | 3000 | 0.5 |
| `wikimedia` | stock | 0.65 | 0.0 | 3000 | 0.4 |
| `openverse` | stock | 0.64 | 0.0 | 3000 | 0.4 |
| `mixkit` | stock | 0.66 | 0.0 | 3000 | 0.45 |
| `coverr` | stock | 0.67 | 0.0 | 3000 | 0.45 |

### 2.6 Capability to providers

This table is derived from every `ProviderSpec.capabilities` entry, including capabilities
that are declared but not routed (avatar, lipsync, translate, sfx).

| Capability | Providers |
| --- | --- |
| `video_gen` | fal, atlas, kling, heygen, runway, ark, veo, seedance, grok, minimax, higgsfield, luma, pika, sora, vidu, hunyuan, cogvideo, ltx, mochi, wan, local_wan |
| `image_gen` | fal, atlas, kling, seedance, grok, fal_flux, atlas_seedream, openai_gpt_image, google_imagen, fal_flux_pro, recraft, local_diffusion, bfl_flux, grok_imagine, nano_banana, ideogram_v3, qwen_image, luma_photon, stability_sd3, hidream_i1 |
| `tts` | kling, heygen, minimax, coqui, elevenlabs, openai_tts, google_tts, piper, azure_tts, fish_audio, dashscope_tts, cartesia, playht, amazon_polly, kokoro |
| `music` | elevenlabs, suno, elevenlabs_music, mureka, local_musicgen, stable_audio, lyria |
| `stock` | pexels, pixabay, unsplash, archive_org, nasa, wikimedia, openverse, mixkit, coverr |
| `avatar` | kling, heygen |
| `lipsync` | kling |
| `translate` | heygen |
| `sfx` | elevenlabs, stable_audio |

### 2.7 HTTP client support

`vicp/core/provider_client.py` is the transport behind the catalog. For one
provider/capability pair it builds a JSON POST (base URL + endpoint path + auth
header), sends it, and normalises the response to
`{asset_url | audio_url | text, meta}`. An unknown provider raises `ValueError`, and so
does a capability the provider has no endpoint for. Keys travel only in headers and are
redacted from error bodies.

| Provider | Base URL | Auth header | Client capabilities |
| --- | --- | --- | --- |
| `fal` | `https://fal.run` | `Authorization: Key <key>` | video_gen, image_gen |
| `elevenlabs` | `https://api.elevenlabs.io` | `xi-api-key: <key>` | tts, music, sfx |
| `openai` | `https://api.openai.com` | `Authorization: Bearer <key>` | tts, image_gen |
| `kling` | `https://api.klingai.com` | `Authorization: Bearer <jwt>` | video_gen, image_gen |
| `seedance` | `https://ark.cn-beijing.volces.com` | `Authorization: Bearer <key>` | video_gen, image_gen |
| `runway` | `https://api.dev.runwayml.com` | `Authorization: Bearer <key>` (+ `X-Runway-Version: 2024-11-06`) | video_gen |
| `veo` | `https://generativelanguage.googleapis.com` | `x-goog-api-key: <key>` | video_gen |
| `grok` | `https://api.x.ai` | `Authorization: Bearer <key>` | image_gen, video_gen |
| `heygen` | `https://api.heygen.com` | `X-Api-Key: <key>` | video_gen, tts |
| `mureka` | `https://api.mureka.ai` | `Authorization: Bearer <key>` | music |
| `luma` | `https://api.lumalabs.ai` | `Authorization: Bearer <key>` | video_gen |
| `pika` | `https://api.dev.pika.art` | `X-API-Key: <key>` | video_gen |
| `ideogram` | `https://api.ideogram.ai` | `Api-Key: <key>` | image_gen |
| `dashscope` | `https://dashscope.aliyuncs.com` | `Authorization: Bearer <key>` | tts |
| `assemblyai` | `https://api.assemblyai.com` | `Authorization: <key>` | stt |
| `sora` | `https://api.openai.com` | `Authorization: Bearer <key>` | video_gen |
| `vidu` | `https://api.vidu.com` | `Authorization: Token <key>` | video_gen |
| `cogvideo` | `https://open.bigmodel.cn` | `Authorization: Bearer <key>` | video_gen |
| `wan` | `https://dashscope.aliyuncs.com` | `Authorization: Bearer <key>` (+ `X-DashScope-Async: enable`) | video_gen |
| `hunyuan` | `https://tokenhub-intl.tencentcloudmaas.com` | `Authorization: Bearer <key>` | video_gen |
| `higgsfield` | `https://api.higgsfield.ai` | `Authorization: Key <key id>:<secret>` | video_gen |
| `ltx` | `https://api.ltx.io` | `Authorization: Bearer <key>` | video_gen |

The base URLs are exported as `FAL_BASE_URL`, `ELEVENLABS_BASE_URL`,
`OPENAI_BASE_URL`, `KLING_BASE_URL`, `ARK_BASE_URL` (Seedance), `RUNWAY_BASE_URL`,
`GEMINI_BASE_URL` (Veo), `XAI_BASE_URL` (Grok), `HEYGEN_BASE_URL`,
`MUREKA_BASE_URL`, `LUMA_BASE_URL`, `PIKA_BASE_URL`, `IDEOGRAM_BASE_URL`,
`DASHSCOPE_BASE_URL`, `ASSEMBLYAI_BASE_URL`, `VIDU_BASE_URL`,
`BIGMODEL_BASE_URL` (CogVideo), `HUNYUAN_BASE_URL` (Tencent Cloud TokenHub),
`HIGGSFIELD_BASE_URL` and `LTX_BASE_URL`; Sora reuses `OPENAI_BASE_URL` and hosted Wan
reuses `DASHSCOPE_BASE_URL`. `ProviderClient(base_urls=...)` overrides them per
run. The endpoint pairs live in `PROVIDER_ENDPOINTS` and the key environment
variables in `routing.PROVIDER_ENV_KEYS` (`FAL_KEY`, `ELEVENLABS_API_KEY`,
`OPENAI_API_KEY`, `KLING_API_KEY`, `ARK_API_KEY`, `RUNWAY_API_KEY`,
`GEMINI_API_KEY`, `XAI_API_KEY`, `HEYGEN_API_KEY`, `MUREKA_API_KEY`,
`LUMA_API_KEY`, `PIKA_API_KEY`, `IDEOGRAM_API_KEY`, `DASHSCOPE_API_KEY`,
`ASSEMBLYAI_API_KEY`, `VIDU_API_KEY`, `ZHIPU_API_KEY`, `HUNYUAN_API_KEY`,
`LTX_API_KEY`, `HF_API_KEY`; Sora reads `OPENAI_API_KEY` and hosted Wan reads
`DASHSCOPE_API_KEY`). `HF_API_KEY` holds Higgsfield's two parts joined as
`<key id>:<secret>`, because the API takes them as one `Authorization: Key` credential.

Two video descriptors stay descriptor-only because their API is not public or not
HTTP: `mochi` - Genmo publishes Mochi only as open weights (Hugging Face, GitHub) and
documents no hosted public API, so it runs through third-party hosts or a local
install; and `local_wan` - the local GPU path (`local_gpu.py`, `local_video_gen.py`),
which has no HTTP API by design. Three more descriptors have a documented API but are
not wired into this client: `ark` is the same Volcengine Ark platform as `seedance`
(whose endpoint already covers it), `atlas` is served by the dedicated Atlas gateway
(`atlas_gateway.py`, `AtlasClient`), and `minimax` documents
`POST https://api.minimax.io/v1/video_generation` (Bearer) but is not wired yet.
Routing still scores them; `route_provider` reports `path: null` for them.

Several of the wired APIs are asynchronous: the POST only opens a job. Grok's
`video.url`, Hunyuan's `videos[].url`, LTX's `result.video_url` and Higgsfield's
`video.url` come from the status endpoint. Sora is a two-step API:
`POST /v1/videos` creates a job (id and status, no URL), and the file is fetched from
`/v1/videos/{id}/content` afterwards, so its response parses to metadata only. The
parse paths accept both the submit and the status envelopes, so a submit response
yields `{meta}` with the job id rather than an error.

The client covers the pairs in the table above, which can be fewer than an adapter
declares: a provider that returns inline audio bytes rather than a URL (for example
Cartesia, PlayHT, Stable Audio or Lyria) cannot be normalised into the URL shape, so
those capabilities raise `ValueError` until a fitting endpoint exists. Responses are
parsed with explicit per-provider paths first (Kling's `data.task_result.videos[].url`,
Ark's `content.video_url`, Runway's `output[]`, Veo's
`response.generatedVideos[].video.uri`, Luma's `assets.video`, Pika's
`output.video.url`, Ideogram's `data[].url`, DashScope's `output.audio.url`, Vidu's
`creations[].url`, CogVideo's `video_result[].url`, hosted Wan's `output.video_url`,
Grok's `video.url`, Hunyuan's `videos[].url`, LTX's `result.video_url`, Higgsfield's
`video.url`, and so on) and then with generic `video`/`audio`/`url` keys, so a missing
field yields `{meta}` instead of an error. Speech-to-text responses carry no media URL, so `stt`
normalises to `text` (AssemblyAI's `text`; its input `audio_url` is never returned as
an output).

## 3. Provider contracts (models and pricing)

`vicp/core/provider_contracts.py` holds nine typed `ProviderContract`s: display name,
whether a key is required, capability tags, optional base URL and a tuple of
`ModelContract`s (model id, capability, cost per unit, unit, max duration, max
resolution, notes). Contracts are data - they never import a provider SDK.

| Provider | Display name | Requires key | Capabilities | Base URL |
| --- | --- | --- | --- | --- |
| `fal` | fal.ai | yes | video_gen, image_gen | `https://fal.run` |
| `atlas` | Atlas Cloud | yes | video_gen, image_gen | `https://api.atlascloud.ai` |
| `kling` | Kling | yes | video_gen, image_gen, tts, avatar, lipsync | - |
| `heygen` | HeyGen | yes | avatar, tts, translate, video_gen | - |
| `elevenlabs` | ElevenLabs | yes | tts, sfx, music | - |
| `piper` | Piper (local) | no | tts | - |
| `pexels` | Pexels | no | stock | - |
| `nasa` | NASA | no | stock | - |
| `local_wan` | WAN (local GPU) | no | video_gen | - |

Models and unit prices as declared:

| Provider | Model | Capability | Cost/unit | Unit | Max duration (s) | Max resolution | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fal | `fal-ai/kling-video` | video_gen | 0.05 | second | 10 | 1080p | |
| fal | `fal-ai/flux/schnell` | image_gen | 0.003 | image | - | 1024 | |
| atlas | `seedance-2.0` | video_gen | 0.04 | second | 12 | 1080p | |
| atlas | `seedream-5.0` | image_gen | 0.02 | image | - | 2k | |
| kling | `kling-v2` | video_gen | 0.06 | second | 10 | 1080p | |
| kling | `kling-avatar` | avatar | 0.10 | second | 60 | 1080p | |
| heygen | `avatar-v` | avatar | 0.10 | second | 300 | 1080p | |
| heygen | `starfish-tts` | tts | 0.01 | 1k_tokens | - | - | |
| elevenlabs | `eleven_multilingual_v2` | tts | 0.03 | 1k_tokens | - | - | |
| elevenlabs | `sound-effects-v2` | sfx | 0.01 | call | - | - | |
| piper | `piper-en` | tts | 0.0 | 1k_tokens | - | - | offline |
| pexels | `pexels-video` | stock | 0.0 | call | - | - | free license |
| nasa | `nasa-image` | stock | 0.0 | call | - | - | public domain |
| local_wan | `wan-2.2` | video_gen | 0.0 | second | 5 | 720p | local GPU |

Helper functions: `list_contracts()`, `get_contract(name)`, `contracts_for(capability)`,
`cheapest(capability)` and `to_dict(contract)`. The table is data, not code: `refresh(source)`
merges a catalog document (`{"providers": {name: {"models": {model_id: {"unit_price_usd":
1.0, "capabilities": ["video_gen"]}}}}}`, read from disk with `load_catalog(path)`) into it
and returns a report of `providers`, `models_added`, `models_updated` and `errors`. The
source wins per model (price and primary capability), models absent from the source are
kept, prices must be finite and `>= 0`, and capabilities must be one of the known strings;
invalid entries are reported and skipped. `to_catalog()` serialises the current contracts
back into the same shape, so `refresh(to_catalog())` is a no-op.

## 4. Routing (fallback chains)

`vicp/core/routing.py` declares one `Route` per routed capability: an ordered,
best-first chain of provider names plus `require_key` and an optional USD
`budget_per_unit` ceiling. `require_key` is true only when every provider in the chain
needs a key; keyless local providers close most chains so a route can complete offline.

| Capability | Chain (best first) | `require_key` | `budget_per_unit` |
| --- | --- | --- | --- |
| `video_gen` | atlas, fal, seedance, kling, local_wan | no | 0.06 |
| `image_gen` | openai_gpt_image, fal_flux_pro, google_imagen, recraft, fal_flux, atlas_seedream, local_diffusion | no | 0.04 |
| `tts` | elevenlabs, fish_audio, openai_tts, azure_tts, dashscope_tts, google_tts, coqui, piper | no | 0.03 |
| `music` | suno, elevenlabs_music, mureka, local_musicgen | no | 0.05 |
| `stock` | pexels, pixabay, unsplash, nasa, wikimedia, archive_org, openverse, mixkit, coverr | no | 0.0 |
| `avatar` | heygen, kling | yes | 0.10 |

Resolution is pure and has no I/O:

```python
from vicp.core.routing import chain_for, next_available, validate_routes

next_available("tts", {"elevenlabs"})   # 'fish_audio'
chain_for("video_gen", {"atlas"})        # ['fal', 'seedance', 'kling', 'local_wan']
validate_routes()                       # [] when the table is well formed
```

### Generation path

`vicp/core/provider_engine.py` joins routing and the HTTP client into one call:
`generate(capability, payload, transport=..., api_key=..., user_pref=...)` routes the
capability, dispatches the request and normalises the outcome into a
`GenerationResult` (`provider`, `capability`, `ok`, `asset_url`, `audio_url`, `text`,
`meta`, `dry_run`, `error`). It never raises for a provider failure: errors come back
with `ok=False` and the key redacted. Without a transport or a configured key nothing
touches the network - the result is a dry run carrying the request template.
`engine_status()` reports which providers have a key configured (the variable name and
a boolean, never the key) and which local engines are available.

The MCP `tts` tool takes an optional `provider` name and runs
`Service.provider_generate` (a job whose result is the `GenerationResult`) instead of
the local coqui engine; without it the local path is unchanged.

## 5. Scoring and selection

There are three scoring layers, all pure arithmetic:

1. **`select_provider`** (`vicp/core/providers/selector.py`) - picks the best
   `ProviderSpec` for a task from the candidates that declare every required
   capability. Seven weighted dimensions, weights summing to 1.0:

   | Dimension | Weight |
   | --- | --- |
   | task fit | 0.30 |
   | output quality | 0.20 |
   | control | 0.15 |
   | reliability | 0.15 |
   | cost efficiency | 0.10 |
   | latency | 0.05 |
   | continuity | 0.05 |

   Task fit is `1.0` when the task is one of the provider's capabilities (or the task is
   `any`), else `0.5`. Cost and latency are normalized against the most expensive and
   slowest *eligible* candidate, so they are relative, not absolute. An optional
   `budget_cap_usd` drops candidates above the cap. Returns `None` when nothing fits.

2. **`score_provider`** (`vicp/core/scoring.py`) - scores one provider from explicit
   per-dimension values in `[0, 1]` (unknown names or out-of-range values raise
   `ValueError`). `rank_providers` sorts by total descending, name ascending on ties, and
   `explain` prints the weighted breakdown. `ScoreWeights` carries the same default
   weights as above.

3. **`select`** (`vicp/core/selectors.py`) - a simpler fallback-chain selector:
   a user preference wins if available, otherwise the first provider in the capability's
   chain that is available. `find_fallback` walks forward from the current provider and
   `register` replaces a chain.

## 6. Local engines

The capabilities vicp itself performs run locally through these engines:

| Engine | Capability | Install | Models and configuration |
| --- | --- | --- | --- |
| faster-whisper (CTranslate2) | STT with word timings | `[stt]` extra | `RuntimeConfig.stt_model` (default `small`); checkpoints under `VICP_DATA_DIR/models/whisper/`; audio decoded by ffmpeg to 16 kHz mono |
| coqui-tts (`TTS`) | TTS, voice cloning with XTTS | `[tts]` extra (+ `six` pin) | `RuntimeConfig.tts_model` (default `tts_models/en/ljspeech/vits`); models under `VICP_DATA_DIR/models/coqui/tts/`; `coqui_tos_agreed` required for XTTS (CPML, non-commercial) |
| Blender (`bpy` or binary) | 3D renders | `[blender]` extra or `VICP_BLENDER` | `bpy==5.3.0` for CPython 3.13; elsewhere point `VICP_BLENDER` at a Blender binary |
| pyo | Audio synthesis and effects | Core dependency | Runs in its own process (`pyo_worker.py`); server is a process singleton |
| Pillow (default) or Skia | 2D frame rasterization | `[graphics]` extra for Skia | `VICP_GRAPHICS_BACKEND=skia` opts in; falls back to Pillow when Skia cannot import |
| transformers/torch | Local AI helpers | `[ai]` extra | `local_ai.py` picks a model tier from device strength; fully offline; returns a structured "unavailable" result when the extra is missing |

faster-whisper checkpoints in the model catalog (`WHISPER` in
`vicp/core/engines/models.py`, approximate MiB): `tiny` 75, `base` 145, `small` 484,
`medium` 1530, `large-v3` 3090, `large-v3-turbo` 1620, `distil-large-v3` 1510,
`distil-large-v3.5` 1510, plus the `.en` variants `tiny.en` 75, `base.en` 145,
`small.en` 484. All are MIT licensed.

Models are installed, sized and deleted from the dashboard or by the model manager on
first use (`auto_install_models`). Loaded models are reused across jobs; concurrency per
pool decides how many run at once.

Installation examples:

```bash
pip install -e ".[dev,stt]"
pip install -e ".[tts]"      # after installing torch for your hardware
pip install -e ".[blender]"
pip install -e ".[graphics]"
pip install -e ".[ai]"
```

## 7. Stock sources

`STOCK_SOURCES` lists 17 free archives with URL, license, key requirement and media
types:

| Source | URL | License | Key | Media types |
| --- | --- | --- | --- | --- |
| pexels | https://www.pexels.com | Pexels License | no | video, image |
| pixabay | https://pixabay.com | Pixabay License | no | video, image, audio |
| archive_org | https://archive.org | Various (PD/CC) | no | video, audio, image |
| nasa | https://images.nasa.gov | Public Domain | no | video, image |
| wikimedia | https://commons.wikimedia.org | Various (CC/PD) | no | video, image, audio |
| unsplash | https://unsplash.com | Unsplash License | no | image |
| noaa | https://www.noaa.gov | Public Domain | no | video, image |
| jaxa | https://www.jaxa.jp | JAXA terms | no | video, image |
| esa | https://www.esa.int | ESA terms | no | video, image |
| coverr | https://coverr.co | Coverr License | no | video |
| dareful | https://dareful.com | CC0 | no | video |
| loc | https://www.loc.gov | Public Domain | no | video, image, audio |
| nara | https://www.archives.gov | Public Domain | no | video, image |
| pond5_pd | https://www.pond5.com | Public Domain | no | video |
| videvo | https://www.videvo.net | Videvo License | no | video |
| mixkit | https://mixkit.co | Mixkit License | no | video, audio |
| openverse | https://openverse.org | Various (CC) | no | video, image, audio |

All 17 are keyless in the catalog metadata (`requires_key=False`); the live APIs
are another matter: the NARA Catalog API, Coverr's Free Videos API and Pond5's
partner API all ask for an API key (`NARA_API_KEY`, `COVERR_API_KEY`,
`POND5_API_KEY`, see below), and so do the Pexels, Pixabay and Unsplash APIs
(`PEXELS_API_KEY`, `PIXABAY_API_KEY`, `UNSPLASH_ACCESS_KEY`).

Three layers use them:

- **Search planning** (`stock_search.plan_search`) builds canonical search URLs per
  source with no network and no keys - deterministic and testable.
- **Live search** (`stock_fetch.nasa_search`, `wikimedia_search`, `openverse_search`,
  `archive_org_search`, `loc_search`, `met_search`, `esa_search`, `noaa_search`,
  `dareful_search`, `coverr_search`, `pond5_search`, `nara_search`, `pexels_search`,
  `pixabay_search`, `unsplash_search`, aggregated by `search_all`) calls public
  APIs over httpx with a User-Agent and timeout and returns `StockHit`s (title, URL, thumb,
  license). Openverse covers images
  and audio (its API has no video); Internet Archive searches `advancedsearch.php` and
  resolves real files through the metadata API (`archive_org_files`, `archive_org_fetch`).
  The Library of Congress uses its JSON API (`fo=json`): `/photos/` for images and
  `/film-and-videos/` for video, `/search/` for other media types, and item files resolve
  through `loc_item_files` / `loc_fetch`. The Met Museum's open-access API is searched by
  `met_search` (the v1.1 search endpoint returns object ids, so each hit costs one object
  lookup) and its images download through `met_fetch`; the Met is an extra live client
  beyond the 17-source plan catalog. ESA's own multimedia search endpoint
  (`esa.int/api/search`, JSON, no key) is read by `esa_search`, which selects the
  images / videos / audios hit group and keeps the download CTA as the hit URL. Dareful runs
  on WordPress, so `dareful_search` queries its public REST media collection (no key) and
  `dareful_fetch` downloads an attachment by media id under the same size cap. NARA's
  National Archives Catalog API (`catalog.archives.gov/api/v2/records/search`) requires a
  key: `nara_search` reads `NARA_API_KEY` from the environment, sends it as the `x-api-key`
  header (never in the URL) and returns nothing when it is unset. Coverr's Free Videos API
  (`api.coverr.co`, documented: `GET /videos?query=…` and `/audios` for music) also needs a
  key: `coverr_search` reads `COVERR_API_KEY`, sends it as `x-api-key` and returns nothing
  when it is unset (video hits request `urls=true` so each carries its mp4 links). Pond5's
  API is only issued to partners: `pond5_search` reads `POND5_API_KEY`, sends it as
  `Authorization: Bearer`, returns nothing when it is unset, and keeps the item id, page URL
  and metadata under `extra`. Pexels (`api.pexels.com/v1/search` for photos,
  `/v1/videos/search` for videos), Pixabay (`pixabay.com/api/`, `/api/videos/` for videos)
  and Unsplash (`api.unsplash.com/search/photos`) are keyed too: `pexels_search` and
  `unsplash_search` send `PEXELS_API_KEY` / `UNSPLASH_ACCESS_KEY` in the `Authorization`
  header (Unsplash prefixed `Client-ID`), while `pixabay_search` passes `PIXABAY_API_KEY`
  as the documented `key` query parameter (Pixabay has no header auth). All three return
  nothing when their key is unset. Failures return an empty list, never raise.

NOAA and JAXA were re-verified on 2026-12-09. NOAA's Digital Photo Library
(`noaa.gov/digital-collections`) is behind an AWS WAF captcha and answers scripted
requests with 403, so it has no usable keyless API; `noaa_search` instead reads the
public WordPress media API of NOAA Ocean Exploration
(`oceanexplorer.noaa.gov/wp-json/wp/v2/media`, no key, JSON) and filters by
`media_type` (`image`, `video`, `audio`). The NESDIS site exposes no JSON media API
either (its `/jsonapi` is not enabled). JAXA has no usable keyless search API: the
JAXA Digital Archives (`jda.jaxa.jp`) is an HTML-only gallery with no documented API,
and G-Portal's CSW endpoint (`csw.gportal.jaxa.jp/csw`) returns keyless GeoJSON but
its GET interface has no free-text parameter (only structured filters such as `sat`,
`sen`, `id`, `datasetId`, `bbox` and time), while the filter-capable CSW POST is
refused with 403. `jaxa_search` is therefore not implemented; JAXA stays catalog
metadata in `STOCK_SOURCES`.
- **Download** (`stock_fetch.download`) streams an `http(s)` URL to disk with a hard size
  cap (default 200 MiB). Non-http(s) schemes and size overruns are rejected and a partial
  file is removed.

Network access is opt-in: set `VICP_STOCK_LIVE=1`. With it unset, searches return an
empty list and downloads return a structured error, so tests and offline runs never
touch the network.

MCP tools: `stock_search_plan`, `stock_search_live`, `stock_download`.

## 8. Free, local and optional at a glance

| Provider or engine | Kind | Cost |
| --- | --- | --- |
| `local_wan`, `local_diffusion`, `local_musicgen` | Local model descriptors | free (0.0/unit) |
| `coqui`, `piper`, `kokoro` | Local TTS descriptors | free (0.0/unit) |
| all 9 stock providers | Keyless archive descriptors | free (0.0/unit) |
| faster-whisper STT | Local engine, `[stt]` extra | free |
| coqui-tts TTS | Local engine, `[tts]` extra | free; XTTS is non-commercial |
| Blender / bpy | Local engine, `[blender]` extra or binary | free |
| Skia graphics | Optional backend, `[graphics]` extra | free |
| transformers/torch helpers | Optional, `[ai]` extra | free, offline |
| Cloud adapters (`fal`, `atlas`, `kling`, `heygen`, `elevenlabs`, ...) | Descriptors with contracts; no SDK wired in this tree | priced per contract |
