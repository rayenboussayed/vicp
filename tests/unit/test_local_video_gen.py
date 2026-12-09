"""Tests for the local text-to-video planning layer (no models, no downloads)."""

from __future__ import annotations

import importlib.util
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vicp.core.local_video_gen import (
    FRAME_PATTERN,
    MODELS,
    LocalGenPlan,
    available,
    encode_args,
    generate,
    plan,
)


def _frames(count: int, size: tuple[int, int] = (8, 6)) -> list[Image.Image]:
    """A list of ``count`` distinct in-memory PIL frames."""
    return [Image.new("RGB", size, (index * 40 % 255, 20, 30)) for index in range(count)]


def test_models_are_documented_hf_ids() -> None:
    assert MODELS["ltx-video"] == "Lightricks/LTX-Video"
    assert MODELS["cogvideo"] == "THUDM/CogVideoX-2b"
    assert MODELS["wan"] == "Wan-AI/Wan2.1-T2V-1.3B"
    assert all("/" in model_id for model_id in MODELS.values())


def test_plan_defaults() -> None:
    result = plan("a red fox running through snow")
    assert result == LocalGenPlan(
        prompt="a red fox running through snow",
        negative="",
        width=704,
        height=480,
        frames=49,
        fps=8,
        model="ltx-video",
        seed=0,
    )


def test_plan_keeps_overrides() -> None:
    result = plan("a city at night", negative="blur", width=512, height=256, frames=9, fps=24, model="wan", seed=7)
    assert result.negative == "blur"
    assert (result.width, result.height, result.frames, result.fps, result.model, result.seed) == (
        512,
        256,
        9,
        24,
        "wan",
        7,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"width": 7}, "width"),
        ({"width": 0}, "width"),
        ({"height": 481}, "height"),
        ({"height": -2}, "height"),
        ({"frames": 0}, "frames"),
        ({"frames": -1}, "frames"),
        ({"fps": 0}, "fps"),
        ({"fps": 61}, "fps"),
        ({"model": "sora-local"}, "unknown model"),
    ],
)
def test_plan_rejects_invalid_input(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        plan("anything", **kwargs)


def test_available_reports_missing_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec

    def fake(name: str, package: str | None = None) -> object | None:
        return None if name in {"torch", "diffusers"} else real(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake)
    ok, hint = available()
    assert ok is False
    assert "torch" in hint
    assert "diffusers" in hint


def test_available_when_stack_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, package=None: object())
    assert available() == (True, "")


def test_generate_dry_run_without_pipeline(tmp_path: Path) -> None:
    request = plan("a lighthouse in a storm")
    result = generate(request, str(tmp_path))
    assert result == {
        "ok": True,
        "dry_run": True,
        "plan": asdict(request),
        "reason": "no local diffusion pipeline available",
    }
    assert list(tmp_path.iterdir()) == []


def test_generate_saves_injected_pipeline_frames(tmp_path: Path) -> None:
    request = plan("a paper boat", width=8, height=6, frames=3)
    seen: list[LocalGenPlan] = []

    def pipeline(got: LocalGenPlan) -> list[Any]:
        seen.append(got)
        return _frames(3)

    result = generate(request, str(tmp_path / "out"), pipeline=pipeline)
    assert seen == [request]
    assert result["ok"] is True
    assert result["dry_run"] is False
    assert result["plan"] == asdict(request)
    files = sorted((tmp_path / "out").glob("frame_*.png"))
    assert [path.name for path in files] == ["frame_0001.png", "frame_0002.png", "frame_0003.png"]
    assert result["frames"] == [str(path) for path in files]
    with Image.open(files[0]) as image:
        assert image.format == "PNG"
        assert image.size == (8, 6)


def test_generate_rejects_wrong_frame_count(tmp_path: Path) -> None:
    request = plan("a kite", width=8, height=6, frames=3)
    with pytest.raises(ValueError, match="expected 3"):
        generate(request, str(tmp_path / "out"), pipeline=lambda _: _frames(2))
    assert not (tmp_path / "out").exists()


def test_encode_args(tmp_path: Path) -> None:
    args = encode_args(str(tmp_path), "clip.mp4", 24)
    assert args[0] == "-y"
    assert args[args.index("-framerate") + 1] == "24"
    assert args[args.index("-start_number") + 1] == "1"
    assert args[args.index("-i") + 1] == str(tmp_path / FRAME_PATTERN)
    assert args[args.index("-c:v") + 1] == "libx264"
    assert args[-1] == "clip.mp4"


def test_encode_args_rejects_bad_fps(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fps"):
        encode_args(str(tmp_path), "clip.mp4", 0)
