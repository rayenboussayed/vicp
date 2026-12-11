"""Shared fixtures. Media fixtures are real files made by ffmpeg and Pillow, never mocks."""

from __future__ import annotations

import base64
import subprocess
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vicp.core.config import Settings
from vicp.core.service import Service

FF = Settings(data_dir=Path("/tmp")).ffmpeg
FP = Settings(data_dir=Path("/tmp")).ffprobe


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True, scope="session")
def _allow_networked_sandbox_in_ci() -> None:
    """Test containers lack unshare -rn; opt in unless a test overrides it."""
    import os

    os.environ.setdefault("VICP_ALLOW_NETWORKED_SANDBOX", "1")


def ffmpeg(*args: str) -> None:
    subprocess.run([FF, "-y", "-v", "error", *args], check=True)


@pytest.fixture(scope="session")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Small real media files: video with and without sound, a tone, an alpha image, a font, word timings."""
    d = tmp_path_factory.mktemp("media")
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x90:rate=30:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(d / "clip.mp4"),
    )
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x90:rate=30:duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(d / "silent.mp4"),
    )
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=330:duration=1", "-ar", "48000", str(d / "tone.wav"))
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1", str(d / "silence.wav"))
    img = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((4, 4, 60, 44), fill=(255, 60, 60, 255))
    img.save(d / "head.png")
    (d / "words.json").write_text(
        '{"words": [{"w": "Guess", "start": 0.0, "end": 0.3}, {"w": "what", "start": 0.3, "end": 0.6},'
        ' {"w": "now", "start": 1.2, "end": 1.5}]}',
        encoding="utf-8",
    )
    return {p.stem: p for p in d.iterdir()} | {"dir": d}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", import_roots=[tmp_path], allowed_hosts=["testserver"])


@pytest.fixture
async def svc(settings: Settings) -> AsyncIterator[Service]:
    service = Service(settings)
    await service.start()
    await service.update_runtime({"render_workers": 2})
    yield service
    await service.stop()


@pytest.fixture
def sync_svc(settings: Settings) -> Iterator[Service]:
    """A service for tests that never touch the job queues."""
    service = Service(settings)
    yield service
    service.store.close()


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def rgba(h: int = 24, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (h, w, 4), dtype=np.uint8)
    arr[..., 3] = 255
    return arr
