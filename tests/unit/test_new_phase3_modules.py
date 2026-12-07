"""Tests for Phase 3 feature modules."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from vicp.core.audio_enhance import enhance
from vicp.core.audio_mixer import MixPlan, Track
from vicp.core.color_grade import apply_lut
from vicp.core.cost_tracker import CostTracker
from vicp.core.decision_log import Decision, DecisionLog
from vicp.core.delivery_promise import classify_promise, validate_promise
from vicp.core.enhance import available_tools, remove_background, restore_face, upscale
from vicp.core.logo_anim import REVEALS, get_reveal, keyframes, list_reveals
from vicp.core.media_profiles import get_profile, list_profiles
from vicp.core.playback import ClipTransform
from vicp.core.reframe import plan_reframe
from vicp.core.silence_cutter import cut_plan
from vicp.core.source_media import planning_implications, probe
from vicp.core.tool_registry import ToolRegistry, ToolSpec
from vicp.core.typography import (
    ANIMATIONS,
    TextAnimation,
    get_animation,
    list_animations,
    stagger_offsets,
    word_times,
)


def test_delivery_promise_classify() -> None:
    p = classify_promise(has_source_media=True)
    assert p.promise_type.value == "source_led"
    p2 = classify_promise(data_heavy=True)
    assert p2.promise_type.value == "data_explainer"
    assert validate_promise(p, motion_ratio=0.5, has_source=True) == []


def test_delivery_promise_validate_fail() -> None:
    p = classify_promise(has_avatar=True)
    issues = validate_promise(p, motion_ratio=0.0, has_avatar=False)
    assert issues


def test_media_profiles() -> None:
    assert "tiktok" in list_profiles()
    prof = get_profile("tiktok")
    assert prof is not None
    assert prof.width == 1080
    args = prof.ffmpeg_output_args()
    assert "-c:v" in args


def test_decision_log() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = DecisionLog(Path(d) / "dec.json")
        log.append(Decision(stage="script", choice="A", alternatives=["B"], confidence=0.9))
        assert len(log.read()) == 1
        assert len(log.for_stage("script")) == 1
        assert log.for_stage("other") == []


def test_source_media_probe_missing() -> None:
    facts = probe("/nonexistent/file.mp4")
    assert facts["ok"] is False
    notes = planning_implications(facts)
    assert notes


def test_enhance_available() -> None:
    t = available_tools()
    assert {"realesrgan", "rembg", "codeformer", "gfpgan", "pillow"} <= set(t.keys())
    r = upscale("/x.mp4")
    assert "ok" in r
    r2 = remove_background("/x.png")
    assert "ok" in r2
    r3 = restore_face("/x.png")
    assert "ok" in r3


def test_audio_mixer_filter() -> None:
    plan = MixPlan(tracks=[Track(path="a.wav", gain_db=2.0, fade_in_s=0.5), Track(path="b.wav")])
    f = plan.ffmpeg_filter()
    assert "amix" in f
    assert plan.to_dict()["tracks"]


def test_color_grade_missing_lut() -> None:
    r = apply_lut("/a.mp4", "/nope.cube", "/out.mp4")
    assert r["ok"] is False


def test_silence_cut_plan() -> None:
    iv = [{"start": 1.0, "end": 2.0}]
    kept = cut_plan(iv, 5.0)
    assert kept == [(0.0, 1.0), (2.0, 5.0)]


def test_reframe_plan() -> None:
    p = plan_reframe(1920, 1080, 1080, 1920)
    assert "crop=" in p.ffmpeg_crop()


def test_playback_transform() -> None:
    ct = ClipTransform(speed=2.0, reverse=True)
    assert "areverse" in ct.ffmpeg_atempo()
    assert ct.to_dict()["reverse"] is True


def test_audio_enhance_no_ffmpeg(monkeypatch) -> None:
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    r = enhance("/a.wav", "/out.wav")
    assert r["ok"] is False


def test_cost_tracker() -> None:
    ct = CostTracker(cap_usd=1.0, approval_threshold=0.5)
    e = ct.estimate("gen", 0.3)
    assert ct.needs_approval(0.6) is True
    assert ct.needs_approval(0.1) is False
    assert ct.reserve(e, 0.3) is True
    ct.reconcile(e, 0.25)
    assert ct.total_spent() == 0.25
    assert ct.over_cap() is False


def test_tool_registry() -> None:
    reg = ToolRegistry()
    reg.register(ToolSpec(name="t1", capabilities={"video_gen"}, available=True, fallback=None))
    assert reg.get("t1") is not None
    assert len(reg.get_by_capability("video_gen")) == 1
    assert len(reg.get_available()) == 1
    assert reg.find_fallback("t1") is None
    assert "t1" in reg.as_dict()


def test_enhance_tools_dict() -> None:
    t = available_tools()
    assert isinstance(t, dict)


def test_events_log() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.events import EventLog

    with tempfile.TemporaryDirectory() as d:
        log = EventLog(Path(d) / "events.json")
        log.emit("stage_started", {"stage": "script"})
        assert len(log.read()) == 1
        assert len(log.since(0)) == 1


def test_backlot_sim() -> None:
    from vicp.core.backlot_sim import simulate_run

    run = simulate_run("demo", ["research", "script", "render"])
    assert len(run.stages) == 3
    assert run.total_cost_usd > 0


def test_export_bundle() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.export_bundle import build_bundle

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "a.txt"
        src.write_text("hi")
        out = Path(d) / "bundle"
        build_bundle(out, [src], manifest={"x": 1})
        assert (out / "a.txt").exists()
        assert (out / "manifest.json").exists()


def test_video_analysis_brief() -> None:
    from vicp.core.video_analysis_brief import analyze

    b = analyze("/nonexistent.mp4")
    assert b.path == "/nonexistent.mp4"


def test_self_review_missing_file() -> None:
    from vicp.core.self_review import self_review

    r = self_review("/nonexistent.mp4", has_subtitles=True)
    assert r.ok is False
    assert r.issues


def test_version_store() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.version_history import VersionStore

    with tempfile.TemporaryDirectory() as d:
        vs = VersionStore(Path(d) / "versions")
        src = Path(d) / "a.txt"
        src.write_text("hi")
        vs.snapshot("v1", [src], summary="first")
        assert len(vs.list_versions()) == 1
        dest = Path(d) / "restore"
        assert vs.restore("v1", dest) is True
        assert (dest / "a.txt").exists()


def test_overrides() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.overrides import OverrideStore

    with tempfile.TemporaryDirectory() as d:
        o = OverrideStore(Path(d) / "ov.json")
        o.set("c1", {"volume": 0.5})
        assert o.get("c1") == {"volume": 0.5}
        base = {"clips": {"c1": {"volume": 1.0}}}
        merged = o.apply(base)
        assert merged["clips"]["c1"]["volume"] == 0.5
        o.remove("c1")
        assert o.get("c1") == {}


def test_local_ai_catalog() -> None:
    from vicp.core.local_ai import list_capabilities, model_for

    assert "text_generation" in list_capabilities()
    m = model_for("text_generation", "weak")
    assert m is not None
    assert m.tier == "weak"
    m2 = model_for("text_generation", override=m.model_id)
    assert m2 is not None


def test_local_ai_device_info() -> None:
    from vicp.core.local_ai import device_info

    info = device_info()
    assert "tier" in info
    assert "transformers_available" in info


def test_local_ai_run_unavailable() -> None:
    from vicp.core.local_ai import LocalAI

    ai = LocalAI()
    r = ai.run("text_generation", "hello")
    # transformers not installed in this env -> unavailable
    assert r["ok"] is False


def test_local_ai_store() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.local_ai_store import LocalAIStore

    with tempfile.TemporaryDirectory() as d:
        store = LocalAIStore(Path(d) / "ai.json")
        store.set("text_generation", "foo/bar")
        assert store.read() == {"text_generation": "foo/bar"}
        ai = store.build()
        m = ai.resolve("text_generation")
        assert m is not None and m.model_id == "foo/bar"
        store.clear("text_generation")
        assert store.read() == {}


def test_compose_dispatcher() -> None:
    from vicp.core.compose_dispatcher import ComposeDispatcher, RenderRuntime, RuntimeSwapError

    d = ComposeDispatcher()
    d.register(RenderRuntime.FFMPEG, lambda p: {"ok": True, "runtime": "ffmpeg"})
    d.lock(RenderRuntime.FFMPEG)
    assert d.dispatch(RenderRuntime.FFMPEG, {})["ok"] is True
    try:
        d.dispatch(RenderRuntime.HYPERFRAMES, {})
    except RuntimeSwapError:
        pass
    else:
        # no handler registered -> returns error dict, not exception
        r = d.dispatch(RenderRuntime.HYPERFRAMES, {})
        assert r["ok"] is False


def test_style_playbook_load() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.style_playbooks import StylePlaybook, list_playbooks, load_playbook

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "clean.yaml"
        p.write_text("name: clean\ncolors:\n  bg: white\n")
        pb = load_playbook(p)
        assert isinstance(pb, StylePlaybook)
        assert pb.name == "clean"
        assert pb.colors.get("bg") == "white"
        assert list_playbooks(d) == ["clean"]
        # missing file
        pb2 = load_playbook(Path(d) / "nope.yaml")
        assert pb2.name == "nope"


def test_artifacts_validate() -> None:
    from vicp.core.artifacts import ARTIFACT_TYPES, list_types, validate

    assert len(ARTIFACT_TYPES) == 20
    assert "script" in list_types()
    r = validate("script", {"lines": ["a"]})
    assert r.valid is True
    r2 = validate("script", {})
    assert r2.valid is False
    r3 = validate("bogus", {})
    assert r3.valid is False


def test_stock_sources() -> None:
    from vicp.core.stock_sources import free_sources, list_sources, sources_for

    assert len(list_sources()) == 17
    assert all(s.requires_key is False for s in free_sources())
    vids = sources_for("video")
    assert len(vids) >= 10


def test_composition_validator() -> None:
    from vicp.core.composition_validator import validate_composition

    r = validate_composition({"width": 1920, "height": 1080, "layers": [{"start": 0, "end": 10}]})
    assert r.ok is True
    r2 = validate_composition({"layers": [{"start": 5, "end": 3}]})
    assert r2.ok is False


def test_visual_qa_missing() -> None:
    from vicp.core.visual_qa import visual_qa

    r = visual_qa("/nonexistent.mp4")
    assert r.ok is False


def test_contract_tests() -> None:
    from vicp.core.contract_tests import check_tool_contract, run_contracts

    r = check_tool_contract(name="t", has_execute=True, input_schema={}, output_schema={}, dependencies_ok=True)
    assert r.ok is True
    r2 = check_tool_contract(name="", has_execute=False, input_schema=None, output_schema=None)
    assert r2.ok is False
    out = run_contracts([{"name": "a", "has_execute": True, "input_schema": {}, "output_schema": {}}])
    assert out[0].ok is True


def test_approval_gate() -> None:
    from vicp.core.approval_gate import enforce_approval

    r = enforce_approval({"status": "completed", "approved": False}, human_gate=True)
    assert r.allowed is False
    r2 = enforce_approval({"status": "completed", "approved": True}, human_gate=True)
    assert r2.allowed is True
    r3 = enforce_approval({"status": "completed"}, human_gate=False)
    assert r3.allowed is True


def test_voice_enroll_upload() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.db import Store
    from vicp.core.uploads import UploadStore
    from vicp.core.voice_enroll_upload import enroll_voice

    with tempfile.TemporaryDirectory() as d:
        store = Store(Path(d) / "db.sqlite")
        us = UploadStore(Path(d) / "uploads", store)
        sample = Path(d) / "sample.wav"
        sample.write_bytes(b"RIFF" + b"\x00" * 10)
        r = enroll_voice(us, "sess1", "sample.wav", sample)
        assert r["ok"] is True
        assert Path(r["path"]).exists()


def test_storyboard_gate() -> None:

    from vicp.core.storyboard_gate import (
        GateStatus,
        StoryboardGate,
        approve,
        check_approval,
    )

    gate = StoryboardGate(scene_id="s1")
    assert check_approval(gate) is False
    assert gate.status == GateStatus.PENDING

    approve(gate, by="alice")
    assert check_approval(gate) is True
    assert gate.status == "approved"
    assert gate.approved_by == "alice"


def test_paste_video_plan() -> None:
    from vicp.core.paste_video import (
        PasteVideoInput,
        PasteVideoPlan,
        estimate_cost,
        plan_from_reference,
    )
    from vicp.core.storyboard_gate import GateStatus, GateStore, StoryboardGate, check_approval, reject

    inp = PasteVideoInput(path="x.mp4", topic="t", target_duration_s=10.0)
    assert inp.target_duration_s == 10.0
    plan = plan_from_reference({"scenes": []}, "black holes", 10.0)
    assert isinstance(plan, PasteVideoPlan)
    assert plan.keeps
    assert plan.changes
    assert plan.look
    assert plan.tool_path
    assert estimate_cost(plan, 0.1) == 1.0
    gate2 = StoryboardGate(scene_id="s2", status="rejected")
    assert check_approval(gate2) is False
    reject(gate2, reason="bad")
    assert gate2.status == GateStatus.REJECTED
    assert gate2.rejected_reason == "bad"

    with tempfile.TemporaryDirectory() as d:
        store = GateStore(Path(d) / "gates.json")
        g = StoryboardGate(
            scene_id="s3",
            contact_sheet_path="/x.png",
            takes=["t1"],
            prompts=["p"],
            per_asset_cost={"a": 1.0},
            quality_scores={"q": 0.9},
        )
        store.save(g)
        loaded = store.get("s3")
        assert loaded is not None
        assert loaded.scene_id == "s3"
        assert loaded.contact_sheet_path == "/x.png"
        assert loaded.takes == ["t1"]
        assert loaded.per_asset_cost == {"a": 1.0}
        assert loaded.quality_scores == {"q": 0.9}
        assert len(store.list()) == 1
        assert len(store.read()) == 1
        # update replaces
        g2 = StoryboardGate(scene_id="s3", status="approved")
        store.append(g2)
        assert len(store.list()) == 1
        assert store.load("s3") is not None
        assert store.load() is not None
        assert store.delete("s3") is True
        assert store.get("s3") is None


def test_clip_retrieval_rank_and_topk() -> None:
    from vicp.core.clip_retrieval import ClipCandidate, RetrievalResult, rank_clips, top_k

    cands = [
        ClipCandidate(clip_id="a", tags=["action", "fight"], score=0.5),
        ClipCandidate(clip_id="b", tags=["drama"], score=0.9),
        ClipCandidate(clip_id="c", tags=["action"], score=0.2),
    ]
    res = rank_clips(cands, "action scene")
    assert isinstance(res, RetrievalResult)
    assert res[0].clip_id == "a"
    assert len(res) == 3
    assert res.metadata["query_tags"] == ["action", "scene"]
    top = top_k(res, 2)
    assert [c.clip_id for c in top] == ["a", "c"]
    top2 = top_k(cands, 1)
    assert len(top2) == 1


def test_analysis_tools() -> None:
    from vicp.core.analysis_tools import (
        frame_sampler_plan,
        scene_summary,
        transcript_stats,
        visual_qa_summary,
    )

    stats = transcript_stats("Hello world. Foo bar baz!")
    assert stats["word_count"] == 5
    assert stats["sentence_count"] == 2
    assert stats["reading_time_s"] == 5 / 150.0 * 60.0

    ss = scene_summary([{"duration": 2.0}, {"duration": 4.0}, 3.0])
    assert ss["count"] == 3
    assert ss["total_duration"] == 9.0
    assert ss["avg_duration"] == 3.0

    plan = frame_sampler_plan(10.0, 3)
    assert plan == [0.0, 5.0, 10.0]

    res = visual_qa_summary(
        [
            {"ok": True, "issues": []},
            {"ok": False, "issues": ["black frames", "freeze"]},
        ]
    )
    assert res["total"] == 2
    assert res["passed"] == 1
    assert res["failed"] == 1
    assert res["issue_count"] == 2


def test_analysis_tools_extra() -> None:
    from types import SimpleNamespace

    from vicp.core.analysis_tools import (
        frame_sampler_plan,
        scene_summary,
        transcript_stats,
        visual_qa_summary,
    )

    empty = transcript_stats("")
    assert empty["word_count"] == 0
    assert empty["sentence_count"] == 0
    assert empty["avg_word_length"] == 0.0
    assert empty["reading_time_s"] == 0.0

    s = transcript_stats("One two three")
    assert s["sentence_count"] == 1
    assert s["word_count"] == 3

    assert scene_summary(None)["count"] == 0
    assert scene_summary([])["total_duration"] == 0.0
    obj = SimpleNamespace(duration=7.0)
    ss = scene_summary([{"duration": 2.0}, (1.0, 4.0), 3.0, "5", obj, {"start": 0, "end": 2}])
    assert ss["count"] == 6
    assert ss["total_duration"] == 2 + 3 + 3 + 5 + 7 + 2

    assert frame_sampler_plan(10.0, 0) == []
    assert frame_sampler_plan(0.0, 3) == []
    assert frame_sampler_plan(10.0, 1) == [0.0]
    assert frame_sampler_plan(10.0, 2) == [0.0, 10.0]
    assert frame_sampler_plan(-5.0, 3) == []
    assert frame_sampler_plan(10.0, 3) == [0.0, 5.0, 10.0]

    r = visual_qa_summary(None)
    assert r["total"] == 0 and r["passed"] == 0 and r["failed"] == 0

    r_obj = SimpleNamespace(ok=True, issues=["x"])

    res = visual_qa_summary(
        [
            r_obj,
            {"passed": "ok", "errors": "boom"},
            {"status": "failed", "problems": ["a", "a"]},
            "bad",
            True,
        ]
    )
    assert res["total"] == 5
    assert res["passed"] >= 2
    assert "boom" in res["issues"]
    assert res["issue_counts"].get("a") == 2


def test_paste_video() -> None:
    from vicp.core.paste_video import PasteVideoPlan, estimate_cost, plan_from_reference

    plan = plan_from_reference({"facts": {}}, "AI tools", 30.0)
    assert isinstance(plan, PasteVideoPlan)
    assert plan.cost_usd > 0
    assert estimate_cost(plan, 0.05) >= 0


def test_analysis_tools_branches() -> None:
    from types import SimpleNamespace

    from vicp.core.analysis_tools import (
        _issue_text,
        _result_issues,
        _scene_duration,
        frame_sampler_plan,
        scene_summary,
        transcript_stats,
        visual_qa_summary,
    )

    # transcript_stats punctuation-only -> sentence_count 1
    assert transcript_stats("...")["sentence_count"] == 1

    # _scene_duration branches
    assert _scene_duration(True) == 0.0
    assert _scene_duration(3) == 3.0
    assert _scene_duration("bad") == 0.0
    assert _scene_duration("4.5") == 4.5
    assert _scene_duration([1.0, 4.0]) == 3.0
    assert _scene_duration((1.0, 4.0)) == 3.0
    assert _scene_duration(("a", "b")) == 0.0
    assert _scene_duration([1, 2, 3]) == 0.0
    assert _scene_duration({"duration": "2"}) == 2.0
    assert _scene_duration({"duration": "bad"}) == 0.0
    assert _scene_duration({"start": 1, "end": 4}) == 3.0
    assert _scene_duration({"begin": 0, "finish": 2}) == 2.0
    assert _scene_duration({"foo": "bar"}) == 0.0
    o = SimpleNamespace(duration="3", extra=1)
    assert _scene_duration(o) == 3.0
    o2 = SimpleNamespace(seconds="bad")
    assert _scene_duration(o2) == 0.0
    assert _scene_duration(object()) == 0.0

    # scene_summary single non-collection
    assert scene_summary(5)["count"] == 1
    assert scene_summary((1, 2))["count"] == 2

    # frame_sampler_plan bool
    assert frame_sampler_plan(10.0, True) == []

    # _issue_text branches
    assert _issue_text("hi") == "hi"
    assert _issue_text({"message": "m"}) == "m"
    assert _issue_text({"foo": "bar"}) == "{'foo': 'bar'}"
    ns = SimpleNamespace(description="d")
    assert _issue_text(ns) == "d"
    assert _issue_text(42) == "42"

    # _result_issues branches
    assert _result_issues({"issues": "single"}) == ["single"]
    assert _result_issues({"issues": None}) == []
    assert _result_issues(SimpleNamespace(errors=["e"])) == ["e"]
    assert _result_issues(SimpleNamespace()) == []
    from vicp.core.analysis_tools import _as_list

    assert _as_list(None) == []
    assert _as_list(5) == [5]

    # _is_passed dict value int / status int
    assert visual_qa_summary({"ok": 5})["passed"] == 1
    assert visual_qa_summary({"status": 5})["passed"] == 0
    assert visual_qa_summary(SimpleNamespace(ok=5))["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(status="ok"))["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(status=5))["passed"] == 0
    assert visual_qa_summary(SimpleNamespace(status=True))["passed"] == 1

    # visual_qa_summary branches
    assert visual_qa_summary("bad")["total"] == 1
    assert visual_qa_summary(({"ok": False, "issues": ["z"]},))["issue_count"] == 1

    # _is_passed branches via visual_qa_summary
    assert visual_qa_summary({"status": "passed"})["passed"] == 1
    assert visual_qa_summary({"status": True})["passed"] == 1
    assert visual_qa_summary({"result": "ok"})["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(passed="ok"))["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(status="nope"))["passed"] == 0
    assert visual_qa_summary(5)["passed"] == 0
    assert visual_qa_summary("passed")["passed"] == 1


def test_color_scopes() -> None:
    import tempfile
    from pathlib import Path

    from PIL import Image

    from vicp.core.color_scopes import apply_curve, curve_lut, histogram, vectorscope, waveform

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "img.png"
        Image.new("RGB", (16, 8), (128, 64, 32)).save(src)
        h = histogram(str(src))
        assert len(h.bins) == 256
        assert sum(h.red) == 16 * 8
        w = waveform(str(src))
        assert len(w.data) == 256
        v = vectorscope(str(src))
        assert len(v.data) == 256
        lut = curve_lut([(0.0, 0.0), (1.0, 1.0)])
        assert lut[0] == 0 and lut[-1] == 255
        out = Path(d) / "out.png"
        r = apply_curve(str(src), str(out), [(0.0, 0.0), (1.0, 1.0)])
        assert r["ok"] is True and out.exists()


def test_onnx_runner_registry() -> None:
    from vicp.core.enhance import available_models, model_info
    from vicp.core.enhance.onnx_runner import ENHANCE_MODELS, hf_available, onnx_available

    assert "realesrgan_x2" in available_models()
    info = model_info("realesrgan_x2")
    assert info is not None and info["scale"] == 2
    assert model_info("nope") is None
    assert ENHANCE_MODELS["u2net"].input_size == 320
    assert isinstance(onnx_available(), bool)
    assert isinstance(hf_available(), bool)


def test_polish_pipeline_handlers() -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint
    from vicp.core.pipelines.handlers import POLISH_HANDLERS, audio_mix_handler, reframe_handler, silence_cut_handler

    cp = Checkpoint(stage="audio_mix")
    r = audio_mix_handler(cp)
    assert r.ok is True
    assert "amix" in cp.data["audio_mix"]["filter"]

    cp2 = Checkpoint(stage="silence_cut")
    cp2.data["silence_intervals"] = [{"start": 1.0, "end": 2.0}]
    cp2.data["duration_s"] = 5.0
    r2 = silence_cut_handler(cp2)
    assert r2.ok is True
    assert cp2.data["silence_cut"]["kept_ranges"] == [(0.0, 1.0), (2.0, 5.0)]

    cp3 = Checkpoint(stage="reframe")
    r3 = reframe_handler(cp3)
    assert r3.ok is True
    assert "crop=" in cp3.data["reframe"]["ffmpeg_crop"]
    assert set(POLISH_HANDLERS) == {"audio_mix", "silence_cut", "reframe"}


def test_polish_pipeline_manifest() -> None:
    from pathlib import Path

    from vicp.core.pipelines.manifest import load_manifest

    m = load_manifest(Path("pipeline_defs/polish.yaml"))
    assert m.name == "polish"
    assert [s.name for s in m.stages] == ["audio_mix", "silence_cut", "reframe"]


def test_finish_missing_input() -> None:
    from vicp.core.media.finish import apply_audio_mix, apply_reframe, apply_silence_cut

    assert apply_reframe("/nonexistent.mp4", "/tmp/o.mp4", "crop=1:1:0:0")["ok"] is False
    assert apply_silence_cut("/nonexistent.mp4", "/tmp/o.mp4", [])["ok"] is False
    assert apply_audio_mix("/nonexistent.mp4", [], "/tmp/o.mp4")["ok"] is False


def test_scene_detect_missing() -> None:
    from vicp.core.scene_detect import detect_scenes

    r = detect_scenes("/nonexistent.mp4")
    assert r.count == 0
    assert r.threshold == 0.3


def test_audio_analysis_missing() -> None:
    from vicp.core.audio_analysis import analyze_audio

    r = analyze_audio("/nonexistent.wav")
    assert r.ok is False
    assert r.errors


def test_stock_search_plan() -> None:
    from vicp.core.stock_search import plan_search, search_sources

    results = plan_search("black holes", "video")
    assert len(results) >= 10
    assert all(r.query == "black holes" for r in results)
    assert any(r.source == "nasa" for r in results)
    assert "pexels" in search_sources("video")
    subset = plan_search("x", "video", sources=["nasa"])
    assert len(subset) == 1


def test_pacing_analysis() -> None:
    from vicp.core.pacing import analyze_pacing

    r = analyze_pacing([2.0, 3.0, 4.0])
    assert r.shots == 3
    assert r.total_s == 9.0
    assert r.rhythm == "medium"
    assert analyze_pacing([]).rhythm == "unknown"
    fast = analyze_pacing([0.5, 0.5])
    assert fast.rhythm == "fast"
    slow = analyze_pacing([25.0])
    assert slow.rhythm == "slow"
    assert slow.issues


def test_timeline_edit_operations() -> None:
    from vicp.core.schemas import AudioTrack, Layer, TextSource, Timeline
    from vicp.core.timeline_edit import (
        add_fade,
        append_audio,
        reorder,
        set_audio_gain,
        set_enabled,
        split,
        summary,
        trim,
    )

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[
            Layer(id="a", start_f=0, end_f=30, source=TextSource(text="A")),
            Layer(id="b", start_f=10, end_f=40, source=TextSource(text="B")),
        ],
        audio=[AudioTrack(asset="vo.wav", role="voice")],
    )
    t = trim(tl, "a", 5, 20)
    assert t.layers[0].start_f == 5 and t.layers[0].end_f == 20
    s = split(tl, "a", 15)
    assert [layer.id for layer in s.layers] == ["a", "a_b", "b"]
    r = reorder(tl, ["b", "a"])
    assert [layer.id for layer in r.layers] == ["b", "a"]
    d = set_enabled(tl, "a", False)
    assert d.layers[0].z < 0
    g = set_audio_gain(tl, 0, -6.0)
    assert g.audio[0].volume_db == -6.0
    f = add_fade(tl, 0, 0.5, 1.0)
    assert f.audio[0].fade_in_s == 0.5
    a = append_audio(tl, AudioTrack(asset="music.wav", role="music"))
    assert len(a.audio) == 2
    assert summary(tl)["duration_f"] == 90


def test_image_metrics() -> None:
    import tempfile
    from pathlib import Path

    from PIL import Image

    from vicp.core.image_metrics import analyze_image

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "img.png"
        Image.new("RGB", (32, 24), (128, 128, 128)).save(p)
        m = analyze_image(str(p))
        assert m.width == 32 and m.height == 24
        assert 120 <= m.brightness <= 136
        assert "low contrast" in m.issues


def test_beat_detection_missing_and_silent(tmp_path) -> None:
    from vicp.core.beats import detect_beats, nearest_beat

    assert detect_beats("/nonexistent.wav").bpm == 0.0
    assert nearest_beat([1.0, 2.0], 1.4) == 1.0
    # silent wav -> no beats
    import wave

    p = tmp_path / "silent.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000)
    assert detect_beats(str(p)).bpm == 0.0


def test_subtitle_sync() -> None:
    from vicp.core.subtitle_sync import Cue, check_sync

    cues = [Cue(0.0, 1.0, "hello"), Cue(1.0, 2.0, "world")]
    r = check_sync(cues)
    assert r.cues == 2 and r.ok is True
    bad = [Cue(0.0, 0.2, "too short"), Cue(0.1, 1.0, "overlap")]
    r2 = check_sync(bad)
    assert r2.ok is False
    assert r2.overlaps
    assert r2.too_short


def test_transcript_parse_srt_vtt() -> None:
    from vicp.core.transcript import parse_transcript, to_srt, to_words

    srt = "1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n2\n00:00:04,500 --> 00:00:06,000\nSecond cue\n"
    cues = parse_transcript(srt)
    assert len(cues) == 2
    assert cues[0].start_s == 1.0 and cues[0].end_s == 3.0
    assert len(cues[0].words) == 2
    assert len(to_words(cues)) == 4
    vtt = "WEBVTT\n\n00:01.000 --> 00:02.000\nHi there\n"
    v2 = parse_transcript(vtt)
    assert len(v2) == 1 and v2[0].text == "Hi there"
    out = to_srt(cues)
    assert "00:00:01,000 --> 00:00:03,000" in out
    assert parse_transcript("") == []


def test_character_artifacts() -> None:
    from vicp.core.character import (
        Action,
        ActionTimeline,
        CharacterDesign,
        Pose,
        PoseLibrary,
        RigPart,
        RigPlan,
        build_character_bundle,
    )

    design = CharacterDesign(id="c1", name="Hero", palette=["#fff", "#000"])
    rig = RigPlan(character_id="c1", parts=[RigPart("root"), RigPart("arm", parent="root")])
    poses = PoseLibrary(character_id="c1", poses=[Pose("idle"), Pose("wave", {"arm": 30.0})])
    timeline = ActionTimeline(character_id="c1", actions=[Action("idle", 0, 30), Action("wave", 30, 60)])
    bundle = build_character_bundle(design, rig, poses, timeline)
    assert bundle["ok"] is True
    assert poses.get("wave") is not None
    bad_rig = RigPlan(character_id="c1", parts=[RigPart("arm", parent="missing")])
    assert bad_rig.validate()
    bad_tl = ActionTimeline(character_id="c1", actions=[Action("x", 10, 10)])
    assert bad_tl.validate()


def test_provider_contracts() -> None:
    from vicp.core.provider_contracts import cheapest, contracts_for, get_contract, list_contracts, to_dict

    assert "fal" in list_contracts()
    c = get_contract("elevenlabs")
    assert c is not None and "tts" in c.capabilities
    assert get_contract("nope") is None
    assert contracts_for("video_gen")
    free = cheapest("stock")
    assert free is not None and free.requires_key is False
    d = to_dict(get_contract("fal"))
    assert d["provider"] == "fal" and d["models"]


def test_gpu_detection() -> None:
    from vicp.core.gpu import GpuInfo, detect_gpu, runnable_models, summary

    info = detect_gpu()
    assert isinstance(info, GpuInfo)
    assert info.backend in {"cuda", "mps", "rocm", "none"}
    fake = GpuInfo(available=True, backend="cuda", name="Fake", vram_gb=24.0)
    models = runnable_models(fake)
    assert any(m.model == "wan-2.2" for m in models)
    assert runnable_models(GpuInfo(available=False)) == []
    s = summary(fake)
    assert s["available"] is True and s["vram_gb"] == 24.0


def test_avatar_bundle() -> None:
    from vicp.core.avatar import Avatar, AvatarScene, LipSyncPlan, build_avatar_bundle, estimate_duration_s

    avatar = Avatar(id="a1", provider="heygen", voice_id="v1")
    plan = LipSyncPlan(avatar_id="a1", audio_asset="vo.wav", start_f=0, end_f=90)
    bundle = build_avatar_bundle([AvatarScene(avatar=avatar, lip_sync=plan)])
    assert bundle["ok"] is True
    assert estimate_duration_s(plan) == 3.0
    bad = LipSyncPlan(avatar_id="", audio_asset="", start_f=5, end_f=5)
    assert bad.validate()


def test_stock_fetch_validation() -> None:
    from vicp.core.stock_fetch import _validate_url, download

    assert _validate_url("https://example.com/x") == "https://example.com/x"
    try:
        _validate_url("file:///etc/passwd")
    except ValueError:
        pass
    else:
        raise AssertionError("file scheme should be rejected")
    r = download("file:///etc/passwd", "/tmp/should-not-exist")
    assert r["ok"] is False


def test_provider_adapters_expanded() -> None:
    from vicp.core.providers.adapters import all_providers, providers_for

    names = {p.name for p in all_providers()}
    assert {"veo", "seedance", "grok", "minimax", "higgsfield", "local_wan"} <= names
    assert len(providers_for("video_gen")) >= 12


def test_storyboard_generation() -> None:
    from vicp.core.storyboard import generate_storyboard, to_dict

    board = generate_storyboard("AI", ["Establish the city at dawn", "You feel the change", "42 percent growth"])
    assert len(board.shots) == 3
    assert board.shots[0].shot_type == "wide"
    assert board.shots[1].shot_type == "close"
    assert board.shots[2].shot_type == "detail"
    assert board.total_s > 0
    d = to_dict(board)
    assert d["shots"][0]["prompt"].startswith("wide shot")


def test_sound_design_packs() -> None:
    from vicp.core.sound_design import KINDS, PACKS, cue_plan, get_pack, list_packs, total_duration

    assert list_packs() == sorted(PACKS)
    assert set(list_packs()) == {"minimal", "documentary", "commercial", "playful"}

    for name, cues in PACKS.items():
        assert cues, name
        assert len({cue.name for cue in cues}) == len(cues)
        assert {cue.kind for cue in cues} <= set(KINDS)
        assert all(cue.duration_s > 0 and cue.gain_db <= 0 for cue in cues)
        assert total_duration(name) == round(sum(cue.duration_s for cue in cues), 3)

    assert get_pack("minimal") is PACKS["minimal"]
    assert get_pack("nope") is None

    # the long whoosh fits the 1.2 s gap; the final event takes the shortest whoosh
    plan = cue_plan("commercial", [{"t": 0.0, "kind": "whoosh"}, {"t": 1.2, "kind": "whoosh"}])
    assert [entry["name"] for entry in plan] == ["swell_whoosh", "snap_whoosh"]
    assert [entry["t"] for entry in plan] == [0.0, 1.2]
    snap = next(cue for cue in PACKS["commercial"] if cue.name == "snap_whoosh")
    assert plan[1]["gain_db"] == snap.gain_db

    # events are sorted into timeline order, unknown kinds and packs are dropped
    assert cue_plan("minimal", [{"t": 2.0, "kind": "click"}, {"t": 0.5, "kind": "impact"}]) == [
        {"t": 0.5, "name": "sub_impact", "gain_db": -10.0},
        {"t": 2.0, "name": "tick", "gain_db": -18.0},
    ]
    assert cue_plan("minimal", [{"t": 0.0, "kind": "laser"}]) == []
    assert cue_plan("nope", [{"t": 0.0, "kind": "click"}]) == []
    assert cue_plan("minimal", []) == []
    # a missing, non-numeric or boolean t defaults to zero
    tick = {"name": "tick", "gain_db": -18.0}
    assert cue_plan("minimal", [{"kind": "click"}, {"t": "soon", "kind": "click"}, {"t": True, "kind": "click"}]) == [
        {"t": 0.0, **tick},
        {"t": 0.0, **tick},
        {"t": 0.0, **tick},
    ]
    assert total_duration("nope") == 0.0


def test_transition_library() -> None:
    from vicp.core.transition_lib import (
        TRANSITIONS,
        by_family,
        ffmpeg_filter,
        get_transition,
        list_transitions,
    )

    assert len(TRANSITIONS) == 12
    names = list_transitions()
    assert names == sorted(names)
    assert "crossfade" in names
    assert all(spec.name == name for name, spec in TRANSITIONS.items())
    assert all(spec.duration_f > 0 for spec in TRANSITIONS.values())
    assert all(spec.family in {"dissolve", "wipe", "slide", "zoom", "glitch", "light"} for spec in TRANSITIONS.values())

    spec = get_transition("crossfade")
    assert spec is not None
    assert spec.family == "dissolve"
    assert get_transition("nope") is None

    for family in ("dissolve", "wipe", "slide", "zoom", "glitch", "light"):
        members = by_family(family)
        assert members
        assert all(member.family == family for member in members)
    assert by_family("unknown") == []

    assert ffmpeg_filter(spec, 1.5) == "xfade=transition=fade:duration=0.4:offset=1.5"
    assert ffmpeg_filter(spec, 2, fps=24) == "xfade=transition=fade:duration=0.5:offset=2"
    punch = get_transition("zoom_punch")
    assert punch is not None
    assert ffmpeg_filter(punch, 0.0) == "xfade=transition=zoomin:duration=0.2:offset=0"


def test_typography_presets() -> None:
    assert len(ANIMATIONS) >= 8
    names = list_animations()
    assert names == sorted(names)
    assert {
        "typewriter",
        "word_pop",
        "slide_mask",
        "blur_in",
        "scale_snap",
        "letter_wave",
        "highlight_sweep",
        "caption_karaoke",
    } <= set(names)

    anim = get_animation("typewriter")
    assert isinstance(anim, TextAnimation)
    assert anim.name == "typewriter"
    assert anim.enter and anim.exit and anim.ease
    assert anim.duration_f > 0
    assert get_animation("missing") is None

    times = word_times(["one", "two", "three"], start_s=1.0, wps=2.0)
    assert [t["w"] for t in times] == ["one", "two", "three"]
    assert [t["start_s"] for t in times] == [1.0, 1.5, 2.0]
    assert [t["end_s"] for t in times] == [1.5, 2.0, 2.5]
    assert word_times([], start_s=0.0) == []
    assert word_times(["solo"], start_s=0.0)[0]["end_s"] == 0.4  # default 2.5 wps
    try:
        word_times(["x"], start_s=0.0, wps=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("wps must be positive")

    assert stagger_offsets(3, 0.1) == [0.0, 0.1, 0.2]
    assert stagger_offsets(0, 0.5) == []
    assert stagger_offsets(-2, 0.5) == []


def test_timeline_templates() -> None:
    from vicp.core.templates import TEMPLATES, get_template, instantiate, list_templates, required_roles

    expected = {"intro_10s", "outro_15s", "lower_third", "end_card", "title_card"}
    assert len(TEMPLATES) >= 5
    assert expected <= set(list_templates())
    assert list_templates() == sorted(TEMPLATES)

    intro = get_template("intro_10s")
    assert intro is not None
    assert intro.fps == 30 and intro.duration_f == 300
    assert get_template("missing") is None

    roles = required_roles("intro_10s")
    assert roles == ["title", "subtitle", "logo"]
    assert required_roles("title_card") == ["title", "subtitle"]

    timeline = instantiate("intro_10s", {"title": "Hello", "subtitle": "World", "logo": "logo.png"})
    assert timeline["name"] == "intro_10s"
    assert timeline["duration_f"] == 300
    assert timeline["slots"][0] == {"role": "title", "start_f": 0, "end_f": 90, "content": "Hello"}
    assert timeline["filled"] == {"title": "Hello", "subtitle": "World", "logo": "logo.png"}

    with pytest.raises(ValueError, match="missing fills"):
        instantiate("intro_10s", {"title": "Hello"})
    with pytest.raises(KeyError):
        instantiate("missing", {})
    with pytest.raises(KeyError):
        required_roles("missing")

    for tpl in TEMPLATES.values():
        assert tpl.slots and tpl.duration_f > 0
        for slot in tpl.slots:
            assert 0 <= slot["start_f"] < slot["end_f"] <= tpl.duration_f
            assert slot["role"] in required_roles(tpl.name)


def test_logo_reveal_presets() -> None:
    assert len(REVEALS) >= 6
    assert {"fade", "pop", "spin", "slide_up", "zoom_blur", "draw"} <= set(list_reveals())
    assert list_reveals() == sorted(REVEALS)

    pop = get_reveal("pop")
    assert pop is not None
    assert pop.scale_from < pop.scale_to == 1.0
    assert get_reveal("does_not_exist") is None

    frames = keyframes(pop, 30)
    assert len(frames) == 8
    assert frames[0]["f"] == 0
    assert frames[0]["opacity"] == 0.0
    assert frames[-1]["opacity"] == 1.0
    assert frames[-1]["scale"] == 1.0
    assert [frame["f"] for frame in frames] == sorted(frame["f"] for frame in frames)
    assert all(0.0 <= frame["opacity"] <= 1.0 for frame in frames)
    assert max(frame["scale"] for frame in frames) > 1.0  # outBack overshoots

    slower = keyframes(pop, 15)
    assert slower[-1]["f"] < frames[-1]["f"]
