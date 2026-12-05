# syntax=docker/dockerfile:1.12
#
# vicp image. One base serves CPU and NVIDIA GPU hosts: GPU PyTorch wheels bring cuBLAS and cuDNN as pip
# packages (also used by faster-whisper's CTranslate2), and NVENC / Cycles CUDA only need the host driver, which
# the NVIDIA container toolkit injects. No CUDA base image, so the GPU image is gigabytes smaller.
#
#   docker build -t vicp:cpu .
#   docker build -t vicp:gpu --build-arg TORCH_BACKEND=cu128 .
#   docker build -t vicp:lite --build-arg TORCH_BACKEND=none --build-arg EXTRAS="stt blender" .  # no TTS
#
# Behind a TLS-intercepting proxy, pass its CA as a BuildKit secret (never stored in a layer):
#   docker build --secret id=ca_bundle,src=/path/ca.crt --build-arg https_proxy=http://proxy:3128 .

ARG PYTHON_IMAGE=python:3.13-slim-trixie
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.13

FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------------------------------------- base: runtime libs
FROM ${PYTHON_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# ffmpeg (encode/decode, NVENC when a GPU is present), espeak-ng (coqui VITS phonemes), fonts with Arabic coverage,
# fribidi/raqm (right-to-left shaping in Pillow), GL/X libs bpy links against even headless, tini (PID 1).
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    --mount=type=secret,id=ca_bundle,required=false,mode=0444 \
    set -eu; \
    rm -f /etc/apt/apt.conf.d/docker-clean; \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
    ca=""; if [ -s /run/secrets/ca_bundle ]; then ca="-o Acquire::https::CaInfo=/run/secrets/ca_bundle"; fi; \
    apt-get $ca update; \
    apt-get $ca install -y --no-install-recommends \
        ffmpeg espeak-ng fontconfig fonts-dejavu-core fonts-noto-core libfribidi0 libraqm0 \
        libgl1 libegl1 libopengl0 libglx0 libx11-6 libxext6 libxfixes3 libxi6 libxrender1 libxkbcommon0 \
        libsm6 libice6 libxt6 libxxf86vm1 tini; \
    fc-cache -f

# ---------------------------------------------------------------------------------------------- builder: the venv
FROM base AS builder
COPY --from=uv /uv /bin/uv
# cpu | cu126 | cu128 | none (no PyTorch: leave tts out of EXTRAS)
ARG TORCH_BACKEND=cpu
# `graphics` pulls skia-python (needs libegl1, already installed in base above).
ARG EXTRAS="stt tts blender graphics"
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PYTHON=/opt/venv/bin/python
RUN uv venv --python "$(command -v python3.13)" /opt/venv
WORKDIR /src
COPY pyproject.toml README.md ./
# Dependencies only: this layer is reused until pyproject.toml changes; the uv cache survives across builds.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=ca_bundle,required=false \
    set -eu; \
    if [ -s /run/secrets/ca_bundle ]; then export SSL_CERT_FILE=/run/secrets/ca_bundle; fi; \
    if [ "$TORCH_BACKEND" != none ]; then \
        uv pip install --torch-backend "$TORCH_BACKEND" torch torchaudio torchcodec; \
    fi; \
    extras=""; for e in $EXTRAS; do extras="$extras --extra $e"; done; \
    uv pip install -r pyproject.toml $extras
COPY vicp ./vicp
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps .
# faster-whisper (CTranslate2) finds cuBLAS/cuDNN from the nvidia-* wheels that GPU PyTorch installed.
RUN find /opt/venv/lib/python3.13/site-packages/nvidia -maxdepth 2 -name lib -type d 2>/dev/null \
        > /opt/venv/nvidia-libs.conf || true

# ---------------------------------------------------------------------------------------------- runtime
FROM base AS runtime
LABEL org.opencontainers.image.title="vicp" \
      org.opencontainers.image.description="Battery-included MCP server for AI video editing, animation, voice and rendering" \
      org.opencontainers.image.licenses="MIT"
RUN groupadd --system --gid 10001 vicp \
 && useradd --system --uid 10001 --gid vicp --home-dir /data --no-create-home --shell /usr/sbin/nologin vicp
COPY --from=builder /opt/venv /opt/venv
RUN cp /opt/venv/nvidia-libs.conf /etc/ld.so.conf.d/zz-nvidia-wheels.conf && ldconfig \
 && mkdir -p /data/models /data/cache /data/uploads /data/fonts /data/logs /import \
 && chown -R vicp:vicp /data /import
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/data \
    VICP_DATA_DIR=/data \
    VICP_HOST=0.0.0.0 \
    VICP_PORT=8765 \
    HF_HOME=/data/cache/huggingface \
    TORCH_HOME=/data/cache/torch \
    XDG_CACHE_HOME=/tmp/cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics
USER vicp
WORKDIR /data
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ['VICP_PORT']}/healthz\", timeout=4)"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["tini", "-g", "--", "vicp"]
CMD ["serve"]
