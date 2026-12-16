# vicp

A battery-included MCP server that lets any AI agent make videos: animated explainers, kinetic titles, voice-overs,
captions, sound design and 3D, rendered to delivery-ready MP4. Built on ffmpeg (direct pipes, no MoviePy), Pillow,
Blender (bpy), coqui-tts, faster-whisper and pyo, with a FastAPI + daisyUI + htmx dashboard for the operator.

```
agent ──MCP──▶ tools ──▶ Service ──▶ job queues (render, tts, stt, audio, blender, eval, install)
                              │            └─▶ engines: compositor, ffmpeg, pyo, Blender, coqui-tts, faster-whisper, sandbox
                              └─▶ SQLite (sessions, action log, timelines, jobs, functions, settings)
                                  + content-addressed blobs (SHA-256)
operator ──browser──▶ dashboard (health, queues, models, MCP on/off, settings, sessions, editors:
                      screening, edit, canvas, color, backlot, shot, finish, corpus, pipeline, render, scene)
```

## Quick start

```bash
# Docker (recommended): copy .env.example to .env and set a token
docker compose run --rm --no-deps vicp token        # prints one
docker compose up -d --build                          # CPU
docker compose -f docker-compose.yaml -f compose.gpu.yaml up -d --build   # NVIDIA GPU
# dashboard: http://localhost:8765   MCP endpoint: http://localhost:8765/mcp (Authorization: Bearer <token>)
```

```bash
# Local (Python 3.13 for Blender's bpy wheel; 3.12+ otherwise)
uv venv --python 3.13 && uv pip install --torch-backend=auto torch torchaudio torchcodec
uv pip install -e ".[dev,stt,tts,blender,graphics]"
vicp serve                 # dashboard + MCP over streamable HTTP on 127.0.0.1:8765
vicp stdio                 # MCP over stdio, for clients that launch servers themselves
```

System packages for a local install: `ffmpeg`, `espeak-ng` (coqui VITS voices), and fonts that cover your
scripts (`fonts-noto-core` covers Arabic).

## Graphics backend

Frame rasterisation defaults to **Pillow**. An optional **Skia** backend (anti-aliased vector paths,
harfbuzz text shaping, image filters, SVG/PDF export) is available via the `graphics` extra:

```bash
uv pip install -e ".[graphics]"          # skia-python 144.1 (manylinux wheel)
VICP_GRAPHICS_BACKEND=skia vicp serve    # opt in; falls back to Pillow if skia cannot import
```

Skia needs the system `libegl1` (and `libgl1`) packages. They are already in the Docker image; for a
local install add them to your OS package manager (`apt install libegl1 libgl1`). The backend is
selected at process start from `VICP_GRAPHICS_BACKEND` and is reported by `server_status`.

GPU acceleration is attempted automatically when `VICP_GRAPHICS_BACKEND=skia`. Any GPU failure
(missing driver, context creation error, readback failure) falls back to the CPU raster surface,
and any Skia failure falls back to Pillow, so a render never crashes because of the graphics backend.

Claude Desktop or any stdio client:

```json
{"mcpServers": {"vicp": {"command": "vicp", "args": ["stdio"]}}}
```

With Docker: `"command": "docker", "args": ["run", "-i", "--rm", "-v", "vicp_data:/data", "vicp:cpu", "stdio"]`.
Both transports share the same data directory, so the dashboard sees stdio sessions too.

## How an agent works with it

Every call carries the `session_id` from `session_create`; everything (assets, timelines, jobs, every tool call with
its inputs, result, error and duration) is stored per session in SQLite.

| Area | Tools |
| --- | --- |
| Sessions and assets | `session_create`, `session_info`, `session_list`, `asset_import` (base64 up to 3 MiB or a path under `VICP_IMPORT_ROOTS`), `asset_list`; big files: `PUT /api/sessions/{id}/assets/{name}` streamed |
| Discovery | `catalog_get`: 29 video effects, 23 audio effects (incl. limiter, gate, gain envelope), 21 sound effects and music beds (all with JSON-schema parameters), 10 transitions, 15 enter/exit motions, 8 idle motions, 23 eases, 11 sources, custom function kinds, a style guide; `text_segment` (pySBD sentence splitting, 23 languages) |
| Timeline | `timeline_save` (validated, returns style warnings), `timeline_get`, `preview_frame` (one frame as an image, no encoding), `still_save` |
| Film interchange | `film_parse`, `film_convert` (film.html → Timeline), `film_export` (Timeline → film.html), `nle_export` (Timeline → FCP7 XML for Premiere/DaVinci, or OTIO JSON `.otio` when the output ends in `.otio`; needs the `nle` extra) |
| Stock | `stock_search`, `stock_download` (SSRF-checked download straight into a session asset) |
| Render | `render` (parallel segments, GPU encoder when one really works, two-pass loudness to -14 LUFS; `draft=True` for half-size previews), `job_status`, `job_cancel` |
| Audio | `tts` (coqui-tts, voice cloning with XTTS), `stt` (faster-whisper word timings), `sfx`, `audio_effects`, `audio_align` (cross-correlation sync offset), `captions_export` (SRT, VTT, ASS) |
| 3D | `blender_render`: primitives, 3D text, glTF/OBJ/STL models, PBR materials, lights, keyframed look-at camera, HDRI; stills or animations |
| ffmpeg file ops | `ffmpeg_cut`, `ffmpeg_concat` (normalize + crossfade), `ffmpeg_cropdetect`, `ffmpeg_deinterlace`, `ffmpeg_denoise`, `ffmpeg_redact`, `ffmpeg_straighten`, `ffmpeg_reverse`, `ffmpeg_pad`, `ffmpeg_freeze`, `ffmpeg_export` (delivery presets), `ffmpeg_proxy`, `delivery_check` (platform spec gates), `background_clip`, `still_clip`, `sequence_clip`, `metadata_write` |
| Colour | `tone_map` (HDR10/HLG → SDR BT.709), `legalize` (BT.709 / EBU R103), `measure_levels`, `apply_grade` (exposure/contrast/saturation/gamma/brightness + optional `.cube` LUT) |
| Checking | `inspect_frame`, `contact_sheet` (frame numbers burned in), `quality_check` (spec, length, A/V sync, loudness, true peak, black/freeze, flashes, pacing) |
| Custom code | `function_create`, `function_list`, `function_get`, `function_delete`, `function_run` |
| Server | `server_status`; prompt `explainer_video` |

Heavy tools submit a job and wait up to `wait_s` seconds with progress notifications; a longer job returns its id
for `job_status`.

A timeline is integer frames at a fixed fps; positions and sizes are fractions of the frame, so one layout serves
16:9 and 9:16, and every frame is a pure function of its index (reproducible, verifiable frame by frame):

```json
{"fps": 30, "width": 1080, "height": 1920, "duration_f": 120,
 "layers": [
  {"id": "bg", "start_f": 0, "end_f": 120, "source": {"kind": "gradient", "colors": ["#1b1464", "#0f9b8e"], "speed": 25}},
  {"id": "w1", "start_f": 0, "end_f": 120, "source": {"kind": "text", "text": "Three hearts?", "size": 0.08, "stroke": 0.1, "glow": "#55aaff"},
   "transform": {"y": 0.25}, "enter": {"type": "pop", "frames": 6}, "idle": {"type": "float"}},
  {"id": "head", "start_f": 30, "end_f": 90, "source": {"kind": "image", "asset": "me.png"}, "transform": {"y": 0.7, "height": 0.25},
   "enter": {"type": "pop"}, "exit": {"type": "pop", "frames": 4}, "idle": {"type": "audio", "audio": "voice.wav"},
   "effects": [{"name": "sticker"}]}],
 "transitions": [{"at_f": 60, "type": "light_streak"}],
 "audio": [{"asset": "voice.wav", "role": "voice"}, {"asset": "pad.wav", "role": "music", "loop": true}],
 "captions": {"words": "words.json"}}
```

## Queues and models

Each pool admits N jobs at a time (1 for every model-backed pool by default, so TTS and STT run sequentially) and
the rest wait in order. Raise N from the dashboard while jobs are queued. Loaded models are kept and handed to the
next job instead of being loaded again; at most N instances exist per model. A render also splits its frames
across `render_workers` processes. Models are installed, sized and deleted from the dashboard; coqui models list
their licenses (XTTS is non-commercial and needs the license switch in Settings). Piper offline voices
(`piper:` models, ONNX downloads) are catalogued alongside them.

## Custom functions and security

Agents can register Python functions (`frame`, `audio`, `image`, `data` kinds) for edge cases. They are checked
before storage (allow-listed imports, no dunder access, no file, process or eval-style names) and run in a separate
`python -I` process with restricted builtins, a guarded import, rlimits on memory, CPU and file size, a timeout,
an empty working directory and, where user namespaces are allowed, no network. Python cannot be sandboxed
perfectly; on a shared host turn `eval_enabled` off.

HTTP: bound to localhost by default and `vicp serve` refuses a public address without `VICP_TOKEN`. The token
is a bearer header for `/mcp` and `/api` and an HttpOnly SameSite=Strict cookie for the dashboard; a Host
allowlist blocks DNS rebinding; dashboard POSTs require htmx's header (CSRF); CDN assets are pinned with SRI.

## Configuration

Process settings come from `VICP_*` variables (or `.env`); live settings are edited in the dashboard and shared
by every process using the same data directory.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VICP_DATA_DIR` | `~/.vicp` | database, blobs, models, work files |
| `VICP_HOST`, `VICP_PORT` | `127.0.0.1`, `8765` | HTTP binding |
| `VICP_TOKEN` | unset | bearer token (required off localhost) |
| `VICP_ALLOWED_HOSTS` | `[]` | extra Host names, JSON list |
| `VICP_IMPORT_ROOTS` | `[]` | server folders `asset_import(path=...)` may read |
| `VICP_BLENDER` | unset | Blender binary; unset uses the bpy module |
| `VICP_FFMPEG`, `VICP_FFPROBE` | from PATH | binaries |
| `VICP_MAX_UPLOAD_MB` | 4096 | upload cap |

## Docker

One `python:3.13-slim` base serves CPU and GPU: GPU PyTorch wheels bring cuBLAS and cuDNN (also used by
faster-whisper), and NVENC and Cycles CUDA only need the host driver, injected by the NVIDIA container toolkit. No
CUDA base image is needed. Build arguments: `TORCH_BACKEND` (`cpu`, `cu126`, `cu128`, `none`) and `EXTRAS`
(`stt tts blender`). Layers: runtime libraries, then dependencies (cached until `pyproject.toml` changes, with
BuildKit cache mounts for apt and uv), then the package.

Compose runs it read-only as uid 10001 with every capability dropped, `no-new-privileges`, a PID and memory limit,
a tmpfs `/tmp`, log rotation, a health check, and named volumes: `data` (database, blobs, work files),
`uploads`, `fonts` and `logs` (operator-managed, mounted under `/data`), `models` (weights, survive data resets)
and `hf-cache`. `./import` is mounted read-only at `/import`. The compose file is `docker-compose.yaml`
(`compose.yaml` remains as a symlink for back-compat); the GPU overlay is `compose.gpu.yaml`. The port is
published on 127.0.0.1 unless `VICP_BIND` says otherwise; put TLS in front before exposing it. Behind a
TLS-intercepting proxy, pass its CA as a build secret: `docker build --secret id=ca_bundle,src=ca.crt ...`.
Prebuilt images are published to GHCR on version tags (`v*`) by `.github/workflows/docker.yml` — until the
first tag is pushed the Packages page stays empty:

```bash
docker pull ghcr.io/<owner>/vicp:cpu   # or :gpu on NVIDIA hosts
docker tag ghcr.io/<owner>/vicp:cpu vicp:cpu
docker compose up -d --no-build        # run the prebuilt image instead of building
```

Inside Docker's default seccomp profile the sandbox has no network namespace; it falls back to the other limits.

## Development

```bash
pytest                         # unit, integration, e2e (real HTTP server), perf, memory, real-model round trip
pytest -m "not models"         # skip the ~215 MB model download
pytest --cov                   # 100% line and branch coverage, child processes included
ruff check vicp tests && ruff format --check vicp tests && mypy vicp tests   # strict
```

## Compatibility notes (found while building this)

- No MoviePy: frame decode/encode use direct ffmpeg pipes (`VideoFrameReader`/`RawVideoWriter`), which lifts
  MoviePy's old `pillow<12` cap - Pillow 13 is used (the code avoids APIs Pillow 13 removed, e.g.
  `Image.fromarray(..., mode)` and `Image.getdata()`).
- coqui-tts 0.28.0 imports `six` without declaring it; the `tts` extra adds it. PyTorch is installed separately.
- faster-whisper 1.2.1 passes an argument PyAV 19 removed; audio is decoded with ffmpeg instead.
- pyo 1.1.0's `Harmonizer` outputs NaN; pitch shifting uses its phase vocoder. pyo's server is a process
  singleton, so pyo work runs in its own process.
- With the bpy 5.3 wheel, `bmesh`/`mathutils` import only after `bpy`; `Material.use_nodes` is deprecated.
- Without a GPU, EEVEE took 57 s per frame against 0.27 s for Cycles here, so `engine: auto` means Cycles.
- ffmpeg lists `h264_nvenc` on machines without a GPU; encoders are chosen by a real test encode.
- MCP Python SDK v2 renamed `FastMCP` to `MCPServer`.
