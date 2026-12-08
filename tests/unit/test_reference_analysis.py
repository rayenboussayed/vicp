"""Reference analysis: probe, scenes, cues, pacing, style tags and concepts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vicp.core.reference import _seconds, _style_tags, analyze_reference, propose_concepts

FFMPEG = shutil.which("ffmpeg")
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not installed")

SRT = "1\n00:00:00,000 --> 00:00:02,500\nHello there\n\n2\n00:00:02,500 --> 00:00:05,000\nworld\n"


def _make_cut_clip(path: Path) -> None:
    """One-second red shot followed by one-second blue: a detectable hard cut."""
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
            "color=c=red:size=160x90:rate=25:duration=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=160x90:rate=25:duration=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


@requires_ffmpeg
def test_analyze_reference_probes_real_clip(media: dict[str, Path]) -> None:
    brief = analyze_reference(str(media["clip"]))
    assert brief["probed"] is True
    assert brief["facts"]["format"]["duration"]
    assert brief["duration_s"] == pytest.approx(1.0, abs=0.1)
    assert brief["summary"].startswith("1.0 s video")


@requires_ffmpeg
def test_analyze_reference_detects_scenes_and_keyframes(tmp_path: Path) -> None:
    clip = tmp_path / "ref.mp4"
    _make_cut_clip(clip)
    brief = analyze_reference(str(clip))
    assert brief["probed"] is True
    assert brief["pacing"]["scene_count"] >= 1
    # One scene of about a second: 60 cuts/min -> fast-cut.
    assert "fast-cut" in brief["style_tags"]
    assert brief["keyframes"]
    assert brief["keyframe_times_s"]
    assert brief["keyframes"] == [f"{time:.3f}" for time in brief["keyframe_times_s"]]


def test_analyze_reference_cues_only() -> None:
    brief = analyze_reference(
        "/nonexistent/ref.mp4",
        transcript_cues=[(0.0, 2.0, "hello world"), (2.0, 4.0, "again")],
    )
    assert brief["probed"] is False
    assert brief["facts"] == {}
    assert brief["duration_s"] == pytest.approx(4.0)
    assert brief["transcript"] == "hello world again"
    assert brief["word_count"] == 3
    assert brief["scenes"] == []
    assert brief["keyframes"] == []
    assert brief["keyframe_times_s"] == []
    assert brief["style_tags"] == []


def test_analyze_reference_missing_file_never_raises() -> None:
    brief = analyze_reference("/nonexistent/ref.mp4")
    assert brief["probed"] is False
    assert brief["word_count"] == 0
    assert brief["style_tags"] == []
    assert brief["summary"].startswith("Unprobed source")
    assert analyze_reference("")["probed"] is False


def test_analyze_reference_reads_srt_sidecar(tmp_path: Path) -> None:
    (tmp_path / "ref.srt").write_text(SRT, encoding="utf-8")
    brief = analyze_reference(str(tmp_path / "ref.mp4"))
    assert brief["probed"] is False
    assert brief["transcript"] == "Hello there world"
    assert brief["duration_s"] == pytest.approx(5.0)


def test_analyze_reference_explicit_cues_win_over_sidecar(tmp_path: Path) -> None:
    (tmp_path / "ref.srt").write_text(SRT, encoding="utf-8")
    brief = analyze_reference(str(tmp_path / "ref.mp4"), transcript_cues=[(0.0, 1.0, "explicit")])
    assert brief["transcript"] == "explicit"
    assert brief["duration_s"] == pytest.approx(1.0)


def test_style_tags_pacing_heuristics() -> None:
    fast = _style_tags(cuts_per_minute=90.0, mean_shot_s=0.7, word_count=10, words_per_minute=30.0, has_scenes=True)
    assert "fast-cut" in fast
    assert "slow-burn" not in fast

    slow = _style_tags(cuts_per_minute=5.0, mean_shot_s=12.0, word_count=0, words_per_minute=0.0, has_scenes=True)
    assert "slow-burn" in slow
    assert "long-take" in slow
    assert "visual-only" in slow

    talky = _style_tags(cuts_per_minute=20.0, mean_shot_s=3.0, word_count=200, words_per_minute=150.0, has_scenes=True)
    assert "dialogue-heavy" in talky
    assert "fast-cut" not in talky and "slow-burn" not in talky


def test_seconds_coercion() -> None:
    assert _seconds(True) == 0.0
    assert _seconds(2.5) == 2.5
    assert _seconds("3.5") == 3.5
    assert _seconds("nope") == 0.0
    assert _seconds(None) == 0.0


def _brief(**overrides: Any) -> dict[str, Any]:
    brief: dict[str, Any] = {
        "duration_s": 30.0,
        "word_count": 60,
        "speaking_rate_wpm": 150.0,
        "style_tags": ["talking-head"],
        "pacing": {
            "scene_count": 10,
            "total_scene_duration_s": 30.0,
            "cuts_per_minute": 20.0,
            "mean_shot_length_s": 3.0,
        },
    }
    brief.update(overrides)
    return brief


def test_propose_concepts_differentiated_and_stable() -> None:
    brief = _brief()
    first = propose_concepts(brief, 3)
    reordered = dict(reversed(list(brief.items())))
    assert propose_concepts(reordered, 3) == first
    assert len(first) == 3
    assert len({concept["name"] for concept in first}) == 3
    assert len({concept["angle"] for concept in first}) == 3
    assert all(set(concept) == {"name", "angle", "why"} for concept in first)
    assert all(value for concept in first for value in concept.values())


def test_propose_concepts_follow_pacing() -> None:
    fast = propose_concepts(_brief(pacing={"scene_count": 15, "cuts_per_minute": 90.0, "mean_shot_length_s": 0.7}), 3)
    slow = propose_concepts(_brief(pacing={"scene_count": 2, "cuts_per_minute": 4.0, "mean_shot_length_s": 15.0}), 3)
    assert fast[0]["name"] == "ride-the-cuts"
    assert slow[0]["name"] == "let-it-breathe"
    assert fast != slow


def test_propose_concepts_empty_brief() -> None:
    assert propose_concepts({}, 0) == []
    concepts = propose_concepts({}, 3)
    assert len(concepts) == 3
    assert len({concept["name"] for concept in concepts}) == 3
    assert len(propose_concepts({}, 6)) == 6
    assert propose_concepts({"duration_s": 150.0}, 3)[2]["name"] == "chapter-it"
    assert propose_concepts({"duration_s": 75.0}, 3)[2]["name"] == "keep-the-arc"
