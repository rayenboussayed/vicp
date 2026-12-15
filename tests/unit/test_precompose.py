"""Pre-compose gate, slideshow-risk thresholds, media probe and reference analysis."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vicp.core.delivery_promise import PROMISES, DeliveryPromise, PromiseType, classify_promise
from vicp.core.precompose import GateResult, expand_compound, motion_ratio, precompose_gate
from vicp.core.qc.probe import inspect_media
from vicp.core.qc.slideshow import slideshow_risk_score
from vicp.core.reference.analysis import ReferenceAnalysis, analyze_reference, propose_concepts
from vicp.core.schemas import AudioTrack, Timeline


def _motion_ok() -> DeliveryPromise:
    return PROMISES[PromiseType.MOTION_LED]


# --- precompose_gate: happy path and promise blockers -----------------------------------


def test_gate_ok_when_promise_satisfied() -> None:
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.9)
    assert result.ok is True
    assert result.blockers == []
    assert result.warnings == []


def test_gate_ok_at_exact_min_motion_ratio() -> None:
    # validate_promise uses `<`, so sitting exactly on the minimum passes.
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.7)
    assert result.ok is True
    assert result.blockers == []


def test_gate_blocks_below_min_motion_ratio() -> None:
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.1)
    assert result.ok is False
    assert result.blockers == ["motion_ratio 0.10 < min 0.70"]


def test_gate_blocks_missing_source_media() -> None:
    result = precompose_gate(promise=PROMISES[PromiseType.SOURCE_LED], motion_ratio=0.9, has_source=False)
    assert result.ok is False
    assert result.blockers == ["source media required but missing"]


def test_gate_blocks_missing_avatar() -> None:
    result = precompose_gate(promise=PROMISES[PromiseType.AVATAR_PRESENTER], motion_ratio=0.9, has_avatar=False)
    assert result.ok is False
    assert result.blockers == ["avatar required but missing"]


def test_gate_blocks_missing_screen_capture() -> None:
    result = precompose_gate(promise=PROMISES[PromiseType.SCREEN_DEMO], motion_ratio=0.9, has_screen=False)
    assert result.ok is False
    assert result.blockers == ["screen capture required but missing"]


def test_gate_passes_when_all_required_inputs_present() -> None:
    promise = DeliveryPromise(
        PromiseType.HYBRID,
        min_motion_ratio=0.5,
        requires_source_media=True,
        requires_avatar=True,
        requires_screen_capture=True,
    )
    result = precompose_gate(promise=promise, motion_ratio=0.5, has_source=True, has_avatar=True, has_screen=True)
    assert result.ok is True
    assert result.blockers == []


def test_gate_accumulates_multiple_promise_blockers() -> None:
    promise = DeliveryPromise(
        PromiseType.HYBRID,
        min_motion_ratio=0.5,
        requires_source_media=True,
        requires_avatar=True,
    )
    result = precompose_gate(promise=promise, motion_ratio=0.0)
    assert result.ok is False
    assert result.blockers == [
        "motion_ratio 0.00 < min 0.50",
        "source media required but missing",
        "avatar required but missing",
    ]


# --- precompose_gate: renderer and slideshow --------------------------------------------


def test_gate_blocks_when_renderer_family_missing() -> None:
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.9, renderer_available=False)
    assert result.ok is False
    assert result.blockers == ["renderer family missing"]
    assert result.warnings == []


def test_gate_blocks_on_critical_slideshow_risk() -> None:
    risk = {"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 1.0, "typography_overreliance": 0.75}
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.9, slideshow_risk=risk)
    assert result.ok is False
    assert result.blockers == ["slideshow risk critical (0.75)"]
    assert result.warnings == []


def test_gate_warns_only_on_high_slideshow_risk() -> None:
    risk = {"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 0.5}
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.9, slideshow_risk=risk)
    assert result.ok is True
    assert result.blockers == []
    assert result.warnings == ["slideshow risk high (0.5)"]


def test_gate_ignores_medium_and_low_slideshow_risk() -> None:
    medium = {"repetition": 1.0, "decorative_visuals": 0.25}
    low = {"repetition": 0.2}
    for risk in (medium, low):
        result = precompose_gate(promise=_motion_ok(), motion_ratio=0.9, slideshow_risk=risk)
        assert result.ok is True
        assert result.blockers == []
        assert result.warnings == []


def test_gate_without_slideshow_risk_adds_nothing() -> None:
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.9, slideshow_risk=None)
    assert result.ok is True
    assert result.blockers == [] and result.warnings == []


def test_gate_blocker_order_promise_then_slideshow_then_renderer() -> None:
    risk = {"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 1.0, "typography_overreliance": 0.75}
    result = precompose_gate(promise=_motion_ok(), motion_ratio=0.0, slideshow_risk=risk, renderer_available=False)
    assert result.ok is False
    assert result.blockers == [
        "motion_ratio 0.00 < min 0.70",
        "slideshow risk critical (0.75)",
        "renderer family missing",
    ]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"has_screen_capture": True, "has_avatar": True}, PromiseType.SCREEN_DEMO),
        ({"has_avatar": True, "data_heavy": True}, PromiseType.AVATAR_PRESENTER),
        ({"data_heavy": True, "teacher_led": True}, PromiseType.DATA_EXPLAINER),
        ({"teacher_led": True, "has_source_media": True}, PromiseType.TEACHER_EXPLAINER),
        ({"has_source_media": True}, PromiseType.SOURCE_LED),
        ({}, PromiseType.MOTION_LED),
    ],
)
def test_classify_promise_priority_order(kwargs: dict[str, bool], expected: PromiseType) -> None:
    assert classify_promise(**kwargs).promise_type is expected


def test_gate_result_defaults_are_independent_lists() -> None:
    first = GateResult(ok=True)
    second = GateResult(ok=False)
    assert first.blockers == [] and first.warnings == []
    first.blockers.append("x")
    first.warnings.append("y")
    assert second.blockers == [] and second.warnings == []


# --- slideshow_risk_score thresholds ------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected_score", "expected_level"),
    [
        ({}, 0.0, "low"),
        ({"repetition": 1.0, "decorative_visuals": 0.2}, 0.24, "low"),  # just below medium
        ({"repetition": 1.0, "decorative_visuals": 0.25}, 0.25, "medium"),  # medium boundary
        ({"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 0.45}, 0.49, "medium"),  # below high
        ({"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 0.5}, 0.5, "high"),  # high boundary
        (
            {"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 1.0, "typography_overreliance": 0.745},
            0.749,
            "high",
        ),  # just below critical
        (
            {"repetition": 1.0, "decorative_visuals": 1.0, "weak_motion": 1.0, "typography_overreliance": 0.75},
            0.75,
            "critical",
        ),  # critical boundary
        (
            {
                "repetition": 1.0,
                "decorative_visuals": 1.0,
                "weak_motion": 1.0,
                "typography_overreliance": 1.0,
                "unsupported_cinematic_claims": 1.0,
            },
            1.0,
            "critical",
        ),
    ],
)
def test_slideshow_level_thresholds(kwargs: dict[str, float], expected_score: float, expected_level: str) -> None:
    risk = slideshow_risk_score(**kwargs)
    assert risk.score == expected_score
    assert risk.level == expected_level


def test_slideshow_shot_intent_reduces_risk() -> None:
    # without shot_intent this set scores 1.0 (critical); -0.3*1.0 drops it to high.
    worst = {
        "repetition": 1.0,
        "decorative_visuals": 1.0,
        "weak_motion": 1.0,
        "typography_overreliance": 1.0,
        "unsupported_cinematic_claims": 1.0,
    }
    with_intent = slideshow_risk_score(**worst, shot_intent=1.0)  # type: ignore[arg-type]
    assert with_intent.score == 0.7
    assert with_intent.level == "high"
    assert with_intent.dimensions["shot_intent"] == 1.0


def test_slideshow_risk_clamped_at_zero_and_one() -> None:
    assert slideshow_risk_score(shot_intent=1.0).score == 0.0
    over = slideshow_risk_score(
        repetition=2.0,
        decorative_visuals=2.0,
        weak_motion=2.0,
        typography_overreliance=2.0,
        unsupported_cinematic_claims=2.0,
    )
    assert over.score == 1.0
    assert over.level == "critical"


def test_slideshow_dimensions_record_all_six_inputs() -> None:
    risk = slideshow_risk_score(repetition=0.1, shot_intent=0.2)
    assert risk.dimensions == {
        "repetition": 0.1,
        "decorative_visuals": 0.0,
        "weak_motion": 0.0,
        "shot_intent": 0.2,
        "typography_overreliance": 0.0,
        "unsupported_cinematic_claims": 0.0,
    }


# --- inspect_media (qc/probe) --------------------------------------------------------------


def test_inspect_media_happy_path_real_clip(media: dict[str, Path]) -> None:
    facts = inspect_media(media["clip"])
    assert {s["codec_type"] for s in facts["streams"]} == {"video", "audio"}
    assert facts["format"]["format_name"]


def test_inspect_media_missing_file_returns_empty_dict(tmp_path: Path) -> None:
    # Real ffprobe exits non-zero for a nonexistent input.
    assert inspect_media(tmp_path / "does-not-exist.mp4") == {}


def test_inspect_media_accepts_string_path(media: dict[str, Path]) -> None:
    assert inspect_media(str(media["clip"]))["streams"]


def test_inspect_media_no_ffprobe_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert inspect_media("anything.mp4") == {}


def _fake_run_returning(stdout: str, returncode: int = 0) -> Any:
    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["ffprobe"], returncode=returncode, stdout=stdout, stderr="")

    return fake_run


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ('{"format": {"duration": "1.0"}}', 0, {"format": {"duration": "1.0"}}),
        ("", 0, {}),  # empty stdout is parsed as "{}"
        ("[1, 2]", 0, {}),  # valid JSON but not an object
        ('"just a string"', 0, {}),
        ("not json {", 0, {}),  # JSONDecodeError branch
        ('{"format": {}}', 1, {}),  # non-zero exit wins over stdout
    ],
)
def test_inspect_media_mocked_ffprobe_outcomes(
    monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int, expected: dict[str, Any]
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(subprocess, "run", _fake_run_returning(stdout, returncode))
    assert inspect_media("clip.mp4") == expected


def test_inspect_media_oserror_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("exec failed")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(subprocess, "run", boom)
    assert inspect_media("clip.mp4") == {}


def test_inspect_media_timeout_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=30)

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(subprocess, "run", hang)
    assert inspect_media("clip.mp4") == {}


# --- analyze_reference ---------------------------------------------------------------------


def test_analyze_reference_on_real_clip(media: dict[str, Path]) -> None:
    analysis = analyze_reference(media["clip"])
    assert isinstance(analysis, ReferenceAnalysis)
    assert analysis.path == str(media["clip"])
    assert {s["codec_type"] for s in analysis.facts["streams"]} == {"video", "audio"}
    assert analysis.concepts == []
    assert analysis.estimated_cost_usd == 0.0


def test_analyze_reference_on_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mp4"
    analysis = analyze_reference(missing)
    assert analysis.path == str(missing)
    assert analysis.facts == {}


def test_propose_concepts_scaffold() -> None:
    concepts = propose_concepts(ReferenceAnalysis(path="x.mp4"), "Cats")
    assert [c["id"] for c in concepts] == ["keep_pacing", "new_angle", "budget"]
    assert concepts[0]["title"] == "Cats: keep pacing, change topic"
    assert json.loads(json.dumps(concepts)) == concepts


def _two_shot_clip(tmp_path: Path) -> Path:
    """Red-then-blue 2 s clip: one hard cut the detector must find."""
    path = tmp_path / "ref.mp4"
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    subprocess.run(
        [
            ffmpeg,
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


def test_analyze_reference_measures_scenes_keyframes_and_speech(tmp_path: Path) -> None:
    words = [{"start": 0.0, "end": 0.5}, {"start": 0.5, "end": 1.0}, "junk", {"start": 2.0}]
    analysis = analyze_reference(_two_shot_clip(tmp_path), words=words)
    scenes = analysis.facts["scenes"]
    assert scenes["count"] >= 1 and scenes["avg_shot_s"] is not None and scenes["cuts_s"]
    assert analysis.facts["transcript"] == {"words": 2, "wpm": 120.0, "span_s": 1.0}
    keyframes = analysis.facts["keyframes"]
    assert len(keyframes) == 3 and all(kf["palette"] and "mean_luma" in kf for kf in keyframes)
    assert analysis.facts["palette"] and all(c.startswith("#") for c in analysis.facts["palette"])
    concepts = propose_concepts(analysis, "Cats")
    assert concepts[0]["avg_shot_s"] == scenes["avg_shot_s"]
    assert concepts[0]["palette"] == analysis.facts["palette"]


def test_propose_concepts_with_llm_and_fallbacks() -> None:
    from vicp.core.reference.analysis import propose_concepts as propose

    analysis = ReferenceAnalysis(path="x.mp4", facts={"palette": ["#112233"], "scenes": {"avg_shot_s": 2.5}})
    seen: dict[str, str] = {}

    def good_llm(prompt: str) -> str:
        seen["prompt"] = prompt
        return '[{"id": "a", "title": "A", "changes": ["topic", 5], "keeps": ["pacing"]}]'

    concepts = propose(analysis, "Cats", llm=good_llm)
    assert concepts == [{"id": "a", "title": "A", "changes": ["topic"], "keeps": ["pacing"]}]
    assert "Cats" in seen["prompt"] and "#112233" in seen["prompt"]  # grounded in measured facts

    scaffold_ids = [c["id"] for c in propose(analysis, "Cats")]
    for bad in (
        "not json",
        None,
        "{}",
        "[]",
        "[1]",
        '[{"id": "a"}]',
        '[{"title": "X"}]',
        '[{"id": " ", "title": "X"}]',
    ):
        assert [c["id"] for c in propose(analysis, "Cats", llm=lambda _p, bad=bad: bad)] == scaffold_ids

    def boom(_prompt: str) -> str:
        raise RuntimeError("endpoint down")

    assert [c["id"] for c in propose(analysis, "Cats", llm=boom)] == scaffold_ids


def test_env_llm_builds_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.providers import http_adapters
    from vicp.core.reference.analysis import env_llm

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert env_llm() is None

    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("VICP_LLM_MODEL", "test-model")
    seen: dict[str, Any] = {}

    def fake_chat(_adapter: Any, prompt: str, *, model: str) -> dict[str, Any]:
        seen.update(prompt=prompt, model=model)
        return {"choices": [{"message": {"content": '[{"id": "x", "title": "X"}]'}}]}

    monkeypatch.setattr(http_adapters, "openai_chat", fake_chat)
    llm = env_llm()
    assert llm is not None and llm("hello") == '[{"id": "x", "title": "X"}]'
    assert seen["model"] == "test-model"

    monkeypatch.setattr(http_adapters, "openai_chat", lambda *_a, **_k: {"choices": []})
    empty_llm = env_llm()  # env_llm binds openai_chat at creation; rebuild after re-patching
    assert empty_llm is not None and empty_llm("hello") is None


def test_analyze_reference_bad_duration_facts(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.reference import analysis as ref_mod

    monkeypatch.setattr(ref_mod, "inspect_media", lambda _p: {"format": {"duration": "abc"}, "streams": []})
    analysis = analyze_reference(media["clip"])
    assert analysis.facts["scenes"]["avg_shot_s"] is None  # unparseable duration reads as 0
    assert analysis.facts["keyframes"] == [] and analysis.facts["palette"] == []


def test_analyze_reference_empty_words_and_missing_tools(
    media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis = analyze_reference(media["clip"], words=[])
    assert analysis.facts["transcript"] == {"words": 0, "wpm": None, "span_s": None}

    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "ffmpeg" else real_which(name))
    no_frames = analyze_reference(media["clip"])
    assert no_frames.facts["keyframes"] == [] and no_frames.facts["palette"] == []


def test_analyze_reference_frame_extraction_failure_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run
    ffmpeg_path = shutil.which("ffmpeg")

    def fake_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if ffmpeg_path is not None and cmd[0] == ffmpeg_path:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        return real_run(cmd, *args, **kwargs)

    clip = _two_shot_clip(tmp_path)  # build before patching subprocess.run
    monkeypatch.setattr(subprocess, "run", fake_run)
    analysis = analyze_reference(clip)
    assert analysis.facts["keyframes"] == [] and analysis.facts["palette"] == []
    assert analysis.facts["scenes"]["count"] >= 1  # probing/scene detection still used the real tools


# ---------------------------------------------------------------------- expand_compound (compound clips)


def _timeline(width: int, height: int, layers: list[dict[str, Any]], duration: int = 300) -> Timeline:
    return Timeline.model_validate({"width": width, "height": height, "duration_f": duration, "layers": layers})


def _text(layer_id: str, start: int, end: int, **extra: Any) -> dict[str, Any]:
    return {"id": layer_id, "start_f": start, "end_f": end, "source": {"kind": "text", "text": layer_id}, **extra}


def _compound(layer_id: str, name: str, start: int, end: int, **extra: Any) -> dict[str, Any]:
    return {"id": layer_id, "start_f": start, "end_f": end, "source": {"kind": "compound", "timeline": name}, **extra}


def test_expand_compound_no_compound_returns_same_object() -> None:
    simple = _timeline(320, 180, [_text("a", 0, 60)], duration=120)
    assert expand_compound(simple, lambda name: simple) is simple


def test_expand_compound_inlines_with_offset_and_z() -> None:
    inner = _timeline(320, 180, [_text("a", 0, 60), _text("b", 60, 120)], duration=120)
    outer = _timeline(320, 180, [_text("bg", 0, 300), _compound("c", "inner", 30, 150, z=2)], duration=300)
    expanded = expand_compound(outer, lambda name: inner)
    by_id = {layer.id: layer for layer in expanded.layers}
    assert set(by_id) == {"bg", "c/a", "c/b"}
    assert (by_id["c/a"].start_f, by_id["c/a"].end_f) == (30, 90)
    assert (by_id["c/b"].start_f, by_id["c/b"].end_f) == (90, 150)
    assert by_id["c/a"].z == 2  # stacked above the compound layer's own z
    assert expanded.duration_f == 300


def test_expand_compound_parent_transform_composes() -> None:
    inner = _timeline(
        100,
        100,
        [
            _text(
                "a",
                0,
                60,
                transform={"x": 0.75, "y": 0.5, "scale": 1.0, "opacity": 0.8},
                keyframes=[{"f": 5, "x": 0.75, "scale": 2.0}, {"f": 10, "opacity": 0.4}],
            )
        ],
        duration=60,
    )
    outer = _timeline(
        100,
        100,
        [_compound("c", "inner", 0, 60, transform={"x": 0.5, "y": 0.5, "scale": 2.0, "opacity": 0.5})],
        duration=60,
    )
    child = expand_compound(outer, lambda name: inner).layers[0]
    assert child.transform.x == pytest.approx(1.0)  # (75-50)*2 + 50, in fractions
    assert child.transform.y == pytest.approx(0.5)
    assert child.transform.scale == pytest.approx(2.0) and child.transform.opacity == pytest.approx(0.4)
    by_frame = {k.f: k for k in child.keyframes}
    assert by_frame[5].x == pytest.approx(1.0) and by_frame[5].y == pytest.approx(0.5)  # missing y uses base
    assert by_frame[5].scale == pytest.approx(4.0)
    assert by_frame[10].opacity == pytest.approx(0.2) and by_frame[10].x == pytest.approx(1.0)

    # Rotation composes in pixel space (compositor convention): +90deg moves +x to -y.
    outer_rot = _timeline(
        100,
        100,
        [_compound("c", "inner", 0, 60, transform={"x": 0.5, "y": 0.5, "rotation": 90})],
        duration=60,
    )
    rotated = expand_compound(outer_rot, lambda name: inner).layers[0]
    assert rotated.transform.x == pytest.approx(0.5) and rotated.transform.y == pytest.approx(0.25)
    assert rotated.transform.rotation == pytest.approx(90.0)

    # A position-only parent transform is the identity: children pass through unchanged.
    outer_pos = _timeline(
        100,
        100,
        [_compound("c", "inner", 0, 60, transform={"x": 0.9, "y": 0.9})],
        duration=60,
    )
    plain = expand_compound(outer_pos, lambda name: inner).layers[0]
    assert plain.transform.x == pytest.approx(0.75) and plain.keyframes[0].x == pytest.approx(0.75)


def test_expand_compound_parent_transform_with_overlap_fade() -> None:
    inner = _timeline(100, 100, [_text("a", 0, 60)], duration=60)
    outer = _timeline(
        100,
        100,
        [
            {
                "id": "c",
                "start_f": 30,
                "end_f": 90,
                "source": {"kind": "compound", "timeline": "inner", "overlap_f": 5},
                "transform": {"scale": 2.0, "opacity": 0.5},
            }
        ],
        duration=120,
    )
    child = expand_compound(outer, lambda name: inner).layers[0]
    assert child.transform.scale == pytest.approx(2.0) and child.transform.opacity == pytest.approx(0.0)
    fade = [k for k in child.keyframes if k.opacity is not None]
    assert fade and fade[0].opacity == pytest.approx(0.5)  # composed opacity is the fade target


def test_expand_compound_parent_effects_propagate() -> None:
    inner = _timeline(
        100,
        100,
        [_text("a", 0, 60, effects=[{"name": "brightness", "params": {"amount": 1.2}}])],
        duration=60,
    )
    outer = _timeline(
        100,
        100,
        [
            _compound(
                "c",
                "inner",
                0,
                60,
                effects=[
                    {"name": "perspective", "params": {"rotate_y": 45, "frame_vp": True}},
                    {"name": "grayscale", "params": {}},
                ],
            )
        ],
        duration=60,
    )
    child = expand_compound(outer, lambda name: inner).layers[0]
    assert [e.name for e in child.effects] == ["brightness", "perspective", "grayscale"]
    assert child.effects[1].params["frame_vp"] is True

    plain_outer = _timeline(100, 100, [_compound("c", "inner", 0, 60)], duration=60)
    plain = expand_compound(plain_outer, lambda name: inner).layers[0]
    assert [e.name for e in plain.effects] == ["brightness"]  # no parent effects: child chain unchanged


def test_expand_compound_parent_animation_bakes_into_children() -> None:
    inner = _timeline(100, 100, [_text("a", 0, 30)], duration=30)
    faded = _timeline(
        100,
        100,
        [_compound("c", "inner", 10, 40, animation={"kind": "fade_in"})],
        duration=60,
    )
    child = expand_compound(faded, lambda name: inner).layers[0]
    assert child.keyframes[0].opacity == pytest.approx(0.0)
    assert child.keyframes[-1].opacity == pytest.approx(1.0)

    shifted = _timeline(
        100,
        100,
        [_compound("c", "inner", 10, 40, animation={"kind": "shift", "path": [[0, 0], [0.2, 0]]})],
        duration=60,
    )
    moved = expand_compound(shifted, lambda name: inner).layers[0]
    assert moved.keyframes[-1].x == pytest.approx(0.5 + 0.2)  # base x plus the baked dx

    revealing = _timeline(
        100,
        100,
        [_compound("c", "inner", 10, 40, animation={"kind": "write"})],
        duration=60,
    )
    with pytest.raises(ValueError, match="reveal/flash"):
        expand_compound(revealing, lambda name: inner)


def test_expand_compound_parent_animation_skips_keyframed_children() -> None:
    inner = _timeline(100, 100, [_text("a", 0, 30, keyframes=[{"f": 0, "x": 0.6}])], duration=30)
    outer = _timeline(
        100,
        100,
        [_compound("c", "inner", 10, 40, animation={"kind": "fade_in"})],
        duration=60,
    )
    child = expand_compound(outer, lambda name: inner).layers[0]
    assert len(child.keyframes) == 1 and child.keyframes[0].x == pytest.approx(0.6)  # untouched, no bake

    overlapped = _timeline(
        100,
        100,
        [
            {
                "id": "c",
                "start_f": 30,
                "end_f": 90,
                "source": {"kind": "compound", "timeline": "inner", "overlap_f": 5},
                "animation": {"kind": "fade_in"},
            }
        ],
        duration=120,
    )
    plain_inner = _timeline(100, 100, [_text("a", 0, 60)], duration=60)
    faded_child = expand_compound(overlapped, lambda name: plain_inner).layers[0]
    # Overlap fade owns the keyframes; the parent animation is not baked on top.
    assert [k.f for k in faded_child.keyframes] == [5]


def test_expand_compound_frame_vp_parent_stamps_group_center() -> None:
    inner = _timeline(100, 100, [_text("a", 0, 60), _text("b", 0, 60)], duration=60)
    outer = _timeline(
        100,
        100,
        [
            _compound(
                "c",
                "inner",
                0,
                60,
                transform={"x": 0.4, "y": 0.6},
                effects=[{"name": "perspective", "params": {"rotate_y": 30, "frame_vp": True}}],
            )
        ],
        duration=60,
    )
    children = expand_compound(outer, lambda name: inner).layers
    assert children and all(child.group_center == (0.4, 0.6) for child in children)

    local_outer = _timeline(
        100,
        100,
        [_compound("c", "inner", 0, 60, effects=[{"name": "perspective", "params": {"rotate_y": 30}}])],
        duration=60,
    )
    local_children = expand_compound(local_outer, lambda name: inner).layers
    assert local_children and all(child.group_center is None for child in local_children)


def test_expand_compound_nested_group_stack() -> None:
    leaf = _timeline(100, 100, [_text("leaf", 0, 30)], duration=30)
    middle = _timeline(
        100,
        100,
        [
            _compound(
                "m",
                "leaf",
                0,
                30,
                transform={"x": 0.4, "y": 0.6},
                effects=[{"name": "perspective", "params": {"frame_vp": True, "rotate_x": 20}}],
            )
        ],
        duration=30,
    )
    outer = _timeline(
        100,
        100,
        [
            _compound(
                "o",
                "middle",
                0,
                30,
                transform={"x": 0.3, "y": 0.3},
                effects=[{"name": "perspective", "params": {"frame_vp": True, "rotate_y": 30}}],
            )
        ],
        duration=30,
    )
    catalogs = {"leaf": leaf, "middle": middle}
    expanded = expand_compound(outer, lambda name: catalogs[name])
    child = expanded.layers[0]
    assert child.group_stack == [(0.4, 0.6), (0.3, 0.3)]  # innermost first
    assert child.group_center == (0.4, 0.6)


def test_expand_compound_clips_to_window_and_timeline_end() -> None:
    inner = _timeline(320, 180, [_text("long", 0, 200)], duration=200)
    # Child overflows the compound layer's window: clipped to it.
    outer = _timeline(320, 180, [_compound("c", "inner", 10, 50)], duration=60)
    by_id = {layer.id: layer for layer in expand_compound(outer, lambda name: inner).layers}
    assert (by_id["c/long"].start_f, by_id["c/long"].end_f) == (10, 50)
    # Child overflows the timeline: clipped to the timeline end.
    outer_short = _timeline(320, 180, [_compound("c", "inner", 40, 100)], duration=60)
    by_id = {layer.id: layer for layer in expand_compound(outer_short, lambda name: inner).layers}
    assert by_id["c/long"].end_f == 60
    # Child starts entirely after the timeline's content: dropped.
    inner_late = _timeline(320, 180, [_text("late", 50, 90)], duration=90)
    dropped = expand_compound(_timeline(320, 180, [_compound("c", "late", 40, 100)], duration=60), lambda n: inner_late)
    assert dropped.layers == []


def test_expand_compound_recursive_and_enabled_and() -> None:
    deepest = _timeline(320, 180, [_text("leaf", 0, 30)], duration=30)
    middle = _timeline(320, 180, [_compound("m", "deepest", 10, 40)], duration=40)
    outer = _timeline(320, 180, [_compound("c", "middle", 100, 160, enabled=False)], duration=300)
    catalogs = {"middle": middle, "deepest": deepest}
    by_id = {layer.id: layer for layer in expand_compound(outer, lambda n: catalogs[n]).layers}
    assert by_id["c/m/leaf"].start_f == 110
    assert by_id["c/m/leaf"].enabled is False  # outer disabled ANDs down


def test_expand_compound_errors() -> None:
    inner = _timeline(320, 180, [_text("a", 0, 30)], duration=30)
    with pytest.raises(ValueError, match="sizes must match"):
        expand_compound(_timeline(640, 360, [_compound("c", "inner", 0, 30)]), lambda name: inner)
    cyclic = _timeline(320, 180, [_compound("d", "self", 0, 30)])
    with pytest.raises(ValueError, match="compound cycle"):
        expand_compound(_timeline(320, 180, [_compound("c", "self", 0, 30)]), lambda name: cyclic)

    def chain(name: str) -> Timeline:
        return _timeline(320, 180, [_compound("x", f"{name}+1", 0, 30)])

    with pytest.raises(ValueError, match="deeper than"):
        expand_compound(_timeline(320, 180, [_compound("c", "n0", 0, 30)]), chain, max_depth=2)


def test_motion_ratio_counts_moving_layer_frames() -> None:
    assert motion_ratio(_timeline(320, 180, [], duration=10)) == 0.0  # nothing to move
    assert motion_ratio(_timeline(320, 180, [_text("a", 0, 10)])) == 0.0  # static text
    keyed = _timeline(
        320,
        180,
        [
            {
                "id": "k",
                "start_f": 0,
                "end_f": 10,
                "source": {"kind": "text", "text": "k"},
                "keyframes": [{"f": 5, "x": 0.2}],
            }
        ],
    )
    assert motion_ratio(keyed) == 1.0
    video = {"id": "v", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "x.mp4"}}
    mixed = _timeline(320, 180, [_text("a", 0, 10), video], duration=30)
    assert motion_ratio(mixed) == pytest.approx(30 / 40)  # weighted by layer duration


def test_expand_compound_overlap_shifts_and_fades() -> None:
    inner = _timeline(320, 180, [_text("a", 0, 60)], duration=60)
    outer = _timeline(320, 180, [_compound("c", "inner", 30, 90)], duration=120)
    plain = {layer.id: layer for layer in expand_compound(outer, lambda n: inner).layers}
    assert plain["c/a"].start_f == 30 and plain["c/a"].end_f == 90
    assert plain["c/a"].keyframes == []

    overlapped = _timeline(
        320,
        180,
        [_compound("c", "inner", 30, 90, source={"kind": "compound", "timeline": "inner", "overlap_f": 10})],
        duration=120,
    )
    by_id = {layer.id: layer for layer in expand_compound(overlapped, lambda n: inner).layers}
    layer = by_id["c/a"]
    assert layer.start_f == 20 and layer.end_f == 80  # shifted earlier, window extended
    assert layer.transform.opacity == 0.0
    assert [(k.f, k.opacity) for k in layer.keyframes] == [(10, 1.0)]


def test_expand_compound_overlap_clamps_at_zero_and_keeps_own_keyframes() -> None:
    keyed = _timeline(
        320,
        180,
        [{**_text("a", 5, 60), "keyframes": [{"f": 2, "opacity": 0.4}]}],
        duration=60,
    )
    outer = _timeline(
        320,
        180,
        [_compound("c", "inner", 3, 60, source={"kind": "compound", "timeline": "inner", "overlap_f": 10})],
        duration=120,
    )
    layer = {entry.id: entry for entry in expand_compound(outer, lambda n: keyed).layers}["c/a"]
    assert layer.start_f == 0  # clamped
    # A child that already animates opacity keeps its own track untouched.
    assert layer.transform.opacity == 1.0
    assert [(k.f, k.opacity) for k in layer.keyframes] == [(2, 0.4)]


def test_expand_compound_inlines_nested_audio() -> None:
    inner = _timeline(320, 180, [_text("a", 0, 60)], duration=60).model_copy(
        update={"audio": [AudioTrack(asset="voice.wav", start_f=5, role="voice")]}
    )
    outer = _timeline(320, 180, [_compound("c", "inner", 30, 90)], duration=120).model_copy(
        update={"audio": [AudioTrack(asset="music.wav", start_f=0, role="music")]}
    )
    expanded = expand_compound(outer, lambda n: inner)
    # Outer audio is kept first; the nested track shifts by the compound start.
    assert [(t.asset, t.start_f, t.role) for t in expanded.audio] == [
        ("music.wav", 0, "music"),
        ("voice.wav", 35, "voice"),
    ]

    overlapped = _timeline(
        320,
        180,
        [_compound("c", "inner", 30, 90, source={"kind": "compound", "timeline": "inner", "overlap_f": 10})],
        duration=120,
    )
    shifted = expand_compound(overlapped, lambda n: inner)
    assert [t.start_f for t in shifted.audio] == [25]

    early = _timeline(
        320,
        180,
        [_compound("c", "inner", 3, 60, source={"kind": "compound", "timeline": "inner", "overlap_f": 10})],
        duration=120,
    )
    assert [t.start_f for t in expand_compound(early, lambda n: inner).audio] == [0]


def test_expand_compound_disabled_layer_is_muted() -> None:
    inner = _timeline(320, 180, [_text("a", 0, 60)], duration=60).model_copy(
        update={"audio": [AudioTrack(asset="voice.wav", start_f=5)]}
    )
    outer = _timeline(320, 180, [{**_compound("c", "inner", 0, 60), "enabled": False}], duration=120)
    assert expand_compound(outer, lambda n: inner).audio == []


def test_expand_compound_fade_is_bounded_by_visible_span() -> None:
    short = _timeline(320, 180, [_text("a", 0, 5)], duration=5)
    outer = _timeline(
        320,
        180,
        [_compound("c", "inner", 20, 60, source={"kind": "compound", "timeline": "inner", "overlap_f": 10})],
        duration=120,
    )
    layer = {entry.id: entry for entry in expand_compound(outer, lambda n: short).layers}["c/a"]
    span = layer.end_f - layer.start_f
    assert all(keyframe.f <= span for keyframe in layer.keyframes)


def test_expand_compound_looped_child_gets_no_fade() -> None:
    looped = _timeline(320, 180, [{**_text("a", 0, 60), "loop_f": 10}], duration=60)
    outer = _timeline(
        320,
        180,
        [_compound("c", "inner", 20, 60, source={"kind": "compound", "timeline": "inner", "overlap_f": 5})],
        duration=120,
    )
    layer = {entry.id: entry for entry in expand_compound(outer, lambda n: looped).layers}["c/a"]
    assert layer.keyframes == []


def test_expand_compound_single_frame_child_gets_no_fade() -> None:
    inner = _timeline(320, 180, [_text("a", 0, 1)], duration=1)
    outer = _timeline(
        320,
        180,
        [_compound("c", "inner", 20, 21, source={"kind": "compound", "timeline": "inner", "overlap_f": 10})],
        duration=120,
    )
    layer = {entry.id: entry for entry in expand_compound(outer, lambda n: inner).layers}["c/a"]
    assert layer.end_f - layer.start_f == 1
    assert layer.keyframes == []
    assert layer.transform.opacity == 1.0
