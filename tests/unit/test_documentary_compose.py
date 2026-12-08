"""Documentary montage compose: a dry-run plan without media, a real render when the media exists."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.handlers import documentary_montage_compose_handler

FFMPEG = shutil.which("ffmpeg")

COMPOSE_KEYS = {"output", "qc", "rendered", "timeline", "duration_s"}


def make_clip(path: Path) -> Path:
    """A 1 s colour clip, generated with ffmpeg (real media, never a mock)."""
    assert FFMPEG is not None
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x90:r=30:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_compose_dry_run_when_media_missing() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "topic": "salt",
            "select": [
                {"id": "0", "source": "nasa", "url": "https://example.test/0.mp4"},
                {"id": "1", "source": "pexels", "url": "https://example.test/1.mp4"},
            ],
        },
    )
    res = documentary_montage_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose.keys() >= COMPOSE_KEYS
    assert compose["rendered"] is False
    assert compose["qc"] == "passed"
    assert [layer["source"]["kind"] for layer in compose["timeline"]["layers"]] == ["video", "video"]
    assert compose["timeline"]["duration_f"] == 2 * round(3.0 * 30)  # default clip length at the default fps
    assert compose["duration_s"] == pytest.approx(6.0)


def test_compose_plans_from_search_matches_when_no_selects() -> None:
    cp = Checkpoint(
        stage="compose",
        data={"search": {"matches": [{"source": "nasa", "url": "https://example.test/a.mp4", "tags": ["salt"]}]}},
    )
    res = documentary_montage_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    assert len(cp.data["compose"]["timeline"]["layers"]) == 1


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is required to generate media")
def test_compose_renders_when_media_exists(tmp_path: Path) -> None:
    clip = make_clip(tmp_path / "clip.mp4")
    cp = Checkpoint(
        stage="compose",
        data={
            "select": [{"id": "0", "source": "local", "path": str(clip)}],
            "out_dir": str(tmp_path / "out"),
            "width": 160,
            "height": 90,
        },
    )
    res = documentary_montage_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose.keys() >= COMPOSE_KEYS
    assert compose["rendered"] is True
    out = Path(cp.data["out_dir"]) / "doc_montage.mp4"
    assert out.is_file() and out.stat().st_size > 0
    assert compose["duration_s"] == pytest.approx(1.0, abs=0.2)
    assert compose["timeline"]["layers"][0]["source"]["kind"] == "video"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is required to generate media")
def test_compose_does_not_render_when_one_clip_is_missing(tmp_path: Path) -> None:
    clip = make_clip(tmp_path / "clip.mp4")
    cp = Checkpoint(
        stage="compose",
        data={
            "select": [
                {"id": "0", "path": str(clip)},
                {"id": "1", "url": "https://example.test/missing.mp4"},
            ],
            "out_dir": str(tmp_path / "out"),
        },
    )
    res = documentary_montage_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    assert cp.data["compose"]["rendered"] is False
    assert not (tmp_path / "out" / "doc_montage.mp4").exists()


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"select": {"id": 1}, "search": "nope", "width": 0, "height": -5, "fps": "fast", "duration_s": "long"},
    ],
    ids=["empty", "garbage"],
)
def test_compose_keys_always_present(data: dict[str, Any]) -> None:
    cp = Checkpoint(stage="compose", data=dict(data))
    res = documentary_montage_compose_handler(cp)
    assert res.ok
    assert cp.data["compose"].keys() >= COMPOSE_KEYS
    assert cp.data["compose"]["rendered"] is False
