"""Scene detection: PySceneDetect path (when installed) and the ffmpeg fallback."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tests.conftest import FF
from vicp.core import scene_detect
from vicp.core.scene_detect import Scene, SceneDetection, detect_scenes

HAS_SCENEDETECT = importlib.util.find_spec("scenedetect") is not None
needs_scenedetect = pytest.mark.skipif(not HAS_SCENEDETECT, reason="needs scenedetect-headless (vicp[analysis])")


def _hard_cut_clip(path: Path) -> Path:
    """Two 1s solid-colour segments (red -> blue): one hard cut at 1.0s.

    Segments are 1s (not 0.5s) so the first scene clears ContentDetector's
    default min_scene_len of 15 frames with margin at 30fps.
    """
    subprocess.run(
        [
            FF,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x90:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x90:r=30:d=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def _assert_shape(result: SceneDetection, threshold: float = 0.3) -> None:
    assert isinstance(result, SceneDetection)
    assert result.threshold == threshold
    assert result.count == len(result.scenes)
    assert all(isinstance(s, Scene) and s.end_s >= s.start_s for s in result.scenes)


def test_scenedetect_available_probe_matches_find_spec() -> None:
    assert scene_detect._scenedetect_available() == HAS_SCENEDETECT


def test_scene_detect_missing_file(tmp_path: Path) -> None:
    result = detect_scenes(tmp_path / "nonexistent.mp4")
    assert result.count == 0
    assert result.threshold == 0.3


@needs_scenedetect
def test_scenedetect_detects_hard_cut(tmp_path: Path) -> None:
    result = detect_scenes(_hard_cut_clip(tmp_path / "cut.mp4"))
    _assert_shape(result)
    assert result.scenes
    assert result.scenes[0].start_s == pytest.approx(0.0, abs=0.1)
    assert any(abs(s.start_s - 1.0) <= 0.2 or abs(s.end_s - 1.0) <= 0.2 for s in result.scenes)


def test_ffmpeg_fallback_when_scenedetect_unavailable(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: False)
    _assert_shape(detect_scenes(media["clip"]))


def test_ffmpeg_fallback_when_scenedetect_raises(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(path: Path, threshold: float) -> SceneDetection:
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: True)
    monkeypatch.setattr(scene_detect, "_detect_with_scenedetect", boom)
    _assert_shape(detect_scenes(media["clip"]))


class _FakeTimecode:
    """0.7-style timecode: seconds as a plain attribute."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def __repr__(self) -> str:
        return f"_FakeTimecode({self.seconds})"


class _LegacyTimecode:
    """Pre-0.7-style timecode: only get_seconds()."""

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds

    def get_seconds(self) -> float:
        return self._seconds


def test_scenedetect_threshold_mapping_and_timecodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, float] = {}
    seen_paths: list[str] = []

    class FakeContentDetector:
        def __init__(self, threshold: float = 27.0) -> None:
            captured["threshold"] = threshold

    def fake_detect(path: str, detector: object) -> list[tuple[object, object]]:
        seen_paths.append(path)
        return [(_FakeTimecode(0.0), _LegacyTimecode(0.5)), (_FakeTimecode(0.5), _FakeTimecode(1.0))]

    fake = types.ModuleType("scenedetect")
    fake.ContentDetector = FakeContentDetector
    fake.detect = fake_detect
    monkeypatch.setitem(sys.modules, "scenedetect", fake)
    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: True)

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")

    result = detect_scenes(clip)
    # vicp's default 0.3 (ffmpeg units) anchors on ContentDetector's default 27.0.
    assert captured["threshold"] == pytest.approx(27.0)
    assert [(s.start_s, s.end_s) for s in result.scenes] == [(0.0, 0.5), (0.5, 1.0)]
    assert result.threshold == 0.3

    result = detect_scenes(clip, threshold=0.1)
    assert captured["threshold"] == pytest.approx(9.0)
    assert result.threshold == 0.1

    # Values > 1.0 cannot be ffmpeg scores: passed through as native units.
    result = detect_scenes(clip, threshold=54.0)
    assert captured["threshold"] == pytest.approx(54.0)
    assert result.threshold == 54.0
    assert seen_paths == [str(clip)] * 3
