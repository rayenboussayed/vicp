"""The service: every operation behind the MCP tools and the dashboard."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import types
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from vicp.engines.blender import BlenderScene, Object3D
from vicp.media.text import find_font

from tests.conftest import b64
from vicp import service as service_mod
from vicp.config import Settings
from vicp.core.overrides import OverrideStore
from vicp.db import FINISHED, Job, JobStatus, NotFoundError
from vicp.sandbox import SourceError
from vicp.schemas import Effect, TextSource, Timeline, TimelineScene
from vicp.service import Service, lint_timeline

pytestmark = pytest.mark.anyio


async def done(svc: Service, job: Job, timeout: float = 120) -> Job:
    for _ in range(int(timeout * 10)):
        job = svc.store.get_job(job.id)
        if job.status in FINISHED:
            return job
        await asyncio.sleep(0.1)
    raise AssertionError(f"job {job.kind} did not finish: {job}")


def simple(**extra: Any) -> Timeline:
    return Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi"}}],
            **extra,
        }
    )


async def test_runtime_is_shared_through_the_store(svc: Service) -> None:
    rt = await svc.update_runtime({"crf": 30})
    assert rt.crf == 30 and svc.store.get_setting("runtime")["crf"] == 30
    svc.store.set_setting("runtime", {**rt.model_dump(mode="json"), "crf": 12, "concurrency": {"tts": 3}})
    assert (await svc.refresh_runtime()).crf == 30  # re-read at most once a second
    svc._runtime_at = 0
    fresh = await svc.refresh_runtime()
    assert fresh.crf == 12 and svc.jobs.limiters["tts"].limit == 3  # type: ignore[index]
    svc._runtime_at = 0
    assert await svc.refresh_runtime() is fresh  # unchanged: nothing re-applied


async def test_sessions_assets_and_logs(svc: Service, settings: Any, media: dict[str, Path]) -> None:
    s = svc.create_session("demo")
    svc.log(s.id, "tool", {}, "ok", None, None, 1)
    svc.log("not-a-session", "tool", {}, "error", None, "x", 1)
    assert len(svc.session_info(s.id)["actions"]) == 1
    a = svc.import_asset(s.id, "head.png", data_base64=b64(media["head"]))
    copy = settings.data_dir.parent / "copy.wav"  # inside the import root
    copy.write_bytes(media["tone"].read_bytes())
    assert svc.import_asset(s.id, "tone.wav", path=str(copy)).kind == "audio"
    assert svc.resolve(s.id, f"sha256:{a.sha256}") == svc.resolve(s.id, "head.png")
    for kwargs, err in (
        ({"data_base64": "eA==", "path": "x"}, ValueError),
        ({}, ValueError),
        ({"path": "/etc/hostname"}, PermissionError),
        ({"path": str(settings.data_dir.parent / "nope.png")}, ValueError),
        ({"data_base64": "A" * (5 << 20)}, ValueError),
    ):
        with pytest.raises(err):
            svc.import_asset(s.id, "x.png", **kwargs)
    with pytest.raises(ValueError, match="extension"):
        svc.import_asset(s.id, "noext", data_base64="eA==")

    async def chunks() -> AsyncIterator[bytes]:
        yield b"abc"
        yield b"def"

    up = await svc.upload(s.id, "data.txt", chunks())
    assert up.size == 6 and svc.resolve(s.id, "data.txt").read_bytes() == b"abcdef"
    svc.delete_session(s.id)
    with pytest.raises(NotFoundError):
        svc.session_info(s.id)


def test_import_helpers_validate_branches(tmp_path: Path) -> None:
    """decode_inline_blob/resolve_import_path: the import_asset branches, unit-tested pure."""
    import base64 as _b64

    assert service_mod.decode_inline_blob(_b64.b64encode(b"hi").decode(), 3) == b"hi"
    with pytest.raises(ValueError, match="inline data is limited"):
        service_mod.decode_inline_blob("A" * (5 << 20), 3)
    root = tmp_path / "root"
    root.mkdir()
    target = root / "a.wav"
    target.write_bytes(b"x")
    assert service_mod.resolve_import_path(str(target), [root]) == target.resolve()
    with pytest.raises(PermissionError, match="outside"):
        service_mod.resolve_import_path("/etc/hostname", [root])
    with pytest.raises(ValueError, match="no such file"):
        service_mod.resolve_import_path(str(root / "missing.wav"), [root])


async def test_timelines_lint_preview_and_stills(svc: Service, settings: Any) -> None:
    s = svc.create_session("t")
    font = settings.data_dir.parent / "font.ttf"
    font.write_bytes(Path(find_font("Hi")).read_bytes())
    svc.import_asset(s.id, "font.ttf", path=str(font))
    tl = simple().model_copy(
        update={
            "layers": [
                simple()
                .layers[0]
                .model_copy(update={"source": simple().layers[0].source.model_copy(update={"font": "font.ttf"})})
            ]
        }
    )
    tl = Timeline.model_validate(tl.model_dump())
    tl2 = Timeline.model_validate(
        {**tl.model_dump(), "captions": {"words": [{"w": "a", "start": 0, "end": 0.2}], "font": "DejaVu Sans"}}
    )
    assert svc.save_timeline(s.id, "main", tl)["warnings"] == []
    assert svc.asset_map(s.id, tl2) == {"font.ttf": str(svc.resolve(s.id, "font.ttf"))}
    png = svc.preview_frame(s.id, "main", 99, 32)
    assert Image.open(io.BytesIO(png)).size == (32, 18)
    assert Image.open(io.BytesIO(svc.preview_frame(s.id, "main", 0, None))).size == (64, 36)
    assert svc.save_still(s.id, "main", 3, "cover").name == "cover.png"
    assert svc.get_timeline(s.id, "main") == tl
    with pytest.raises(NotFoundError):
        svc.save_timeline(
            s.id,
            "x",
            Timeline.model_validate(
                {
                    "duration_f": 1,
                    "layers": [
                        {"id": "i", "start_f": 0, "end_f": 1, "source": {"kind": "image", "asset": "missing.png"}}
                    ],
                }
            ),
        )


async def test_preview_frame_honours_the_preview_scale(settings: Any) -> None:
    scaled = Service(settings.model_copy(update={"preview_scale": 0.5}))
    await scaled.start()
    try:
        s = scaled.create_session("scale")
        scaled.save_timeline(s.id, "main", simple())
        assert Image.open(io.BytesIO(scaled.preview_frame(s.id, "main", 0, None))).size == (32, 18)
        assert Image.open(io.BytesIO(scaled.preview_frame(s.id, "main", 0, 16))).size == (16, 9)
    finally:
        await scaled.stop()


def test_preview_settings_default_off_and_validate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    plain = Settings(data_dir=tmp_path / "data")
    assert plain.preview_prefetch == 0 and plain.preview_buffer_frames == 0
    monkeypatch.setenv("VICP_PREVIEW_PREFETCH", "3")
    monkeypatch.setenv("VICP_PREVIEW_BUFFER_FRAMES", "2")
    from_env = Settings(data_dir=tmp_path / "data")
    assert (from_env.preview_prefetch, from_env.preview_buffer_frames) == (3, 2)
    for bad in ({"preview_prefetch": -1}, {"preview_buffer_frames": -1}):
        with pytest.raises(ValueError):
            Settings(data_dir=tmp_path / "data", **bad)


async def test_preview_without_settings_keeps_the_direct_path(svc: Service) -> None:
    s = svc.create_session("plain")
    svc.save_timeline(s.id, "main", simple())
    assert Image.open(io.BytesIO(svc.preview_frame(s.id, "main", 0, 32))).size == (32, 18)
    assert svc._previewers == {}
    assert svc.preview_stats(s.id) == dict.fromkeys(service_mod._PREVIEW_STAT_KEYS, 0)


async def test_preview_uses_the_cached_previewer_when_configured(settings: Any) -> None:
    svc = Service(settings.model_copy(update={"preview_prefetch": 2, "preview_buffer_frames": 1}))
    await svc.start()
    try:
        s = svc.create_session("ring")
        svc.save_timeline(s.id, "main", simple())
        png = svc.preview_frame(s.id, "main", 0, 32)
        direct = svc.render_frame(s.id, "main", 0)
        direct.thumbnail((32, 18))
        assert Image.open(io.BytesIO(png)).tobytes() == direct.tobytes()
        assert len(svc._previewers) == 1
        key = next(iter(svc._previewers))
        entry = svc._previewers[key]
        assert key[0] == s.id
        assert entry.previewer.options.prefetch == 2 and entry.previewer.compositor.buffer_frames == 1
        svc.preview_frame(s.id, "main", 0, 32)
        stats = svc.preview_stats(s.id)
        assert stats["hits"] > 0 and stats["rendered"] >= 1
        assert next(iter(svc._previewers.values())) is entry  # the same ring, not a rebuild
    finally:
        await svc.stop()


async def test_preview_buffer_frames_reach_the_compositor(settings: Any) -> None:
    svc = Service(settings.model_copy(update={"preview_buffer_frames": 2}))
    await svc.start()
    try:
        s = svc.create_session("buffer")
        svc.save_timeline(s.id, "main", simple())
        svc.preview_frame(s.id, "main", 0, None)
        entry = next(iter(svc._previewers.values()))
        comp = entry.previewer.compositor
        assert comp.buffer_frames == 2 and comp.buffer_stats()["misses"] == 1
        entry.previewer.clear()  # keep the compositor buffer: the next draw must hit it
        svc.preview_frame(s.id, "main", 0, None)
        assert comp.buffer_stats()["hits"] == 1
    finally:
        await svc.stop()


async def test_preview_prepares_the_scene_under_the_pointer(settings: Any) -> None:
    svc = Service(settings.model_copy(update={"preview_prefetch": 2}))
    await svc.start()
    try:
        s = svc.create_session("scenes")
        tl = Timeline(
            width=64,
            height=36,
            fps=10,
            duration_f=20,
            scenes=[TimelineScene(0, 5, "a"), TimelineScene(5, 12, "b"), TimelineScene(12, 20, "c")],
            layers=[{"id": "t", "start_f": 0, "end_f": 20, "source": {"kind": "text", "text": "Hi"}}],
        )
        svc.save_timeline(s.id, "main", tl)
        # Frame 4 is the last of scene a, so the prefetch window spills into scene b:
        # preparing scene a has to swap those frames out, which the ring reports.
        svc.preview_frame(s.id, "main", 4, 16)
        stats = svc.preview_stats(s.id)
        assert stats["prepared_scenes"] > 0 and stats["prepared"] > 0
    finally:
        await svc.stop()


async def test_preview_cache_follows_the_timeline_version(settings: Any) -> None:
    svc = Service(settings.model_copy(update={"preview_prefetch": 1}))
    await svc.start()
    try:
        s = svc.create_session("version")
        svc.save_timeline(s.id, "main", simple())
        svc.preview_frame(s.id, "main", 0, 16)
        old_key = next(iter(svc._previewers))
        old_entry = svc._previewers[old_key]
        svc.save_timeline(s.id, "main", simple(background="#202020"))
        svc.preview_frame(s.id, "main", 0, 16)
        assert len(svc._previewers) == 1
        new_key = next(iter(svc._previewers))
        assert new_key != old_key and svc._previewers[new_key] is not old_entry
        assert svc.preview_stats(s.id)["hits"] == 0  # fresh ring, fresh counters
    finally:
        await svc.stop()


async def test_preview_cache_is_bounded_and_dropped_with_the_session(settings: Any) -> None:
    svc = Service(settings.model_copy(update={"preview_buffer_frames": 1}))
    await svc.start()
    try:
        sessions = []
        for index in range(service_mod._PREVIEWER_CACHE_MAX + 1):
            s = svc.create_session(f"s{index}")
            svc.save_timeline(s.id, "main", simple())
            svc.preview_frame(s.id, "main", 0, 16)
            sessions.append(s)
        assert len(svc._previewers) == service_mod._PREVIEWER_CACHE_MAX
        assert all(key[0] != sessions[0].id for key in svc._previewers)  # the oldest was evicted
        svc.delete_session(sessions[1].id)
        assert all(key[0] != sessions[1].id for key in svc._previewers)
        assert len(svc._previewers) == service_mod._PREVIEWER_CACHE_MAX - 1
    finally:
        await svc.stop()


def _text_timeline() -> Timeline:
    """A small timeline whose single text layer is big enough that edits change pixels."""
    return Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi", "size": 0.5}}],
        }
    )


async def test_override_store_applies_to_previews_and_renders(svc: Service) -> None:
    s = svc.create_session("overrides")
    svc.save_timeline(s.id, "main", _text_timeline())
    baseline = svc.preview_frame(s.id, "main", 0, None)
    # No store file: the default path is identical to the explicit bypass.
    assert baseline == svc.preview_frame(s.id, "main", 0, None, apply_overrides=False)

    store = OverrideStore(svc.override_store_path(s.id))
    store.set("t", {"text": "Turned"})
    text_frame = svc.preview_frame(s.id, "main", 0, None)
    assert text_frame != baseline  # the stored text reached the rendered pixels
    store.set("t", {"transform": {"x": 0.1, "opacity": 0.3}})
    edited = svc.preview_frame(s.id, "main", 0, None)
    assert edited != text_frame and edited != baseline  # ... and so did the transform
    assert svc.preview_frame(s.id, "main", 0, None, apply_overrides=False) == baseline

    tl, applied = svc._with_overrides(s.id, svc.get_timeline(s.id, "main"))
    assert applied == ["t"]
    source = tl.layers[0].source
    assert isinstance(source, TextSource) and source.text == "Turned"
    assert (tl.layers[0].transform.x, tl.layers[0].transform.opacity) == (0.1, 0.3)

    job = await done(svc, svc.render(s.id, "main", "edited", 0, None))
    assert job.status is JobStatus.DONE, job.error
    assert job.params["overridden_clips"] == ["t"]
    assert job.result["overridden_clips"] == ["t"]


async def test_malformed_override_store_is_logged_and_skipped(svc: Service, caplog: pytest.LogCaptureFixture) -> None:
    s = svc.create_session("bad-overrides")
    svc.save_timeline(s.id, "main", _text_timeline())
    baseline = svc.preview_frame(s.id, "main", 0, None)
    path = svc.override_store_path(s.id)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text("{not json", encoding="utf-8")
    with caplog.at_level("WARNING", logger="vicp.core.overrides"):
        assert svc.preview_frame(s.id, "main", 0, None) == baseline
    assert "override store" in caplog.text

    path.write_text(json.dumps({"t": {"transform": {"x": "left"}}}), encoding="utf-8")
    with caplog.at_level("WARNING", logger="vicp.core.service"):
        assert svc.preview_frame(s.id, "main", 0, None) == baseline
    assert "invalid overrides" in caplog.text

    # A store that only names unknown clips (or holds non-mapping entries) applies nothing and records nothing.
    path.write_text(json.dumps({"ghost": {"text": "x"}, "t": "junk", "u": {}}), encoding="utf-8")
    assert svc.preview_frame(s.id, "main", 0, None) == baseline
    assert svc._with_overrides(s.id, svc.get_timeline(s.id, "main"))[1] == []


def test_lint_rules() -> None:
    bad = Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 10,
            "transitions": [{"at_f": f, "type": "flash", "frames": 2} for f in (1, 3, 5, 7)],
            "layers": [
                {"id": "late", "start_f": 2, "end_f": 99, "source": {"kind": "text", "text": "x", "size": 0.01}}
            ],
        }
    )
    warnings = lint_timeline(bad)
    assert len(warnings) == 4 and any("WCAG" in w for w in warnings)
    tall = Timeline.model_validate(
        {
            "width": 36,
            "height": 64,
            "duration_f": 10,
            "layers": [
                {"id": "t", "start_f": 0, "end_f": 10, "source": {"kind": "text", "text": "x", "size": 0.04}},
                {"id": "s", "start_f": 0, "end_f": 10, "source": {"kind": "shape", "shape": "rect"}},
            ],
        }
    )
    assert lint_timeline(tall) == []


def _invert_cube(path: Path) -> Path:
    """A 2x2x2 inverting LUT, written red index fastest as .cube expects."""
    rows = "\n".join(f"{1 - r} {1 - g} {1 - b}" for b in (0, 1) for g in (0, 1) for r in (0, 1))
    path.write_text(f"LUT_3D_SIZE 2\n{rows}\n", encoding="utf-8")
    return path


def _mean_gray(png: bytes) -> float:
    data = Image.open(io.BytesIO(png)).convert("L").tobytes()
    return sum(data) / len(data)


async def test_render_applies_the_timeline_grade(svc: Service, tmp_path: Path) -> None:
    lut = _invert_cube(tmp_path / "invert.cube")
    s = svc.create_session("grade")
    plain = _text_timeline()
    svc.save_timeline(s.id, "plain", plain)
    svc.save_timeline(s.id, "graded", plain.model_copy(update={"grade": str(lut)}))
    plain_job = await done(svc, svc.render(s.id, "plain", "plain", 0, None))
    graded_job = await done(svc, svc.render(s.id, "graded", "graded", 0, None))
    assert plain_job.status is JobStatus.DONE and graded_job.status is JobStatus.DONE, graded_job.error
    assert plain_job.result["graded"] is False
    assert graded_job.result["graded"] is True
    assert graded_job.result["sha256"] != plain_job.result["sha256"]
    # The picture really changed: the inverted frame of the dark timeline is far brighter.
    plain_frame = _mean_gray(svc.inspect_frame(s.id, "plain.mp4", 0, None))
    graded_frame = _mean_gray(svc.inspect_frame(s.id, "graded.mp4", 0, None))
    assert graded_frame > plain_frame + 100


async def test_render_grade_failure_fails_the_job(svc: Service, tmp_path: Path) -> None:
    bad = tmp_path / "bad.cube"
    bad.write_text("not a lut", encoding="utf-8")
    s = svc.create_session("bad-grade")
    svc.save_timeline(s.id, "main", _text_timeline().model_copy(update={"grade": str(bad)}))
    job = await done(svc, svc.render(s.id, "main", "out", 0, None))
    assert job.status is JobStatus.FAILED
    assert "grade failed" in (job.error or "")


async def test_render_sfx_effects_and_captions_jobs(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("jobs")
    svc.import_asset(s.id, "tone.wav", data_base64=b64(media["tone"]))
    svc.import_asset(s.id, "clip.mp4", data_base64=b64(media["clip"]))
    svc.import_asset(s.id, "head.png", data_base64=b64(media["head"]))
    svc.import_asset(s.id, "words.json", data_base64=b64(media["words"]))
    svc.save_timeline(s.id, "main", simple(audio=[{"asset": "tone.wav"}]))
    job = await done(svc, svc.render(s.id, "main", "out", 0, None))
    assert job.status is JobStatus.DONE and job.result["asset"] == "out.mp4", job.error
    assert (await done(svc, svc.sfx(s.id, "pop", {}))).result["asset"] == "pop.wav"
    fx = svc.audio_effects(s.id, "tone.wav", [Effect(name="gain", params={"db": -3})], "quiet")
    assert (await done(svc, fx)).result["duration_s"] == 1.0
    with pytest.raises(ValueError):
        svc.sfx(s.id, "nope", {})
    with pytest.raises(ValueError):
        svc.audio_effects(s.id, "tone.wav", [Effect(name="nope")], "x")
    for fmt in ("srt", "vtt", "ass"):
        assert svc.captions_export(s.id, "words.json", fmt).name == f"words.{fmt}"  # type: ignore[arg-type]
    assert Image.open(io.BytesIO(svc.inspect_frame(s.id, "out.mp4", 0.2, 32))).width == 32
    assert Image.open(io.BytesIO(svc.inspect_frame(s.id, "head.png", 0, 16))).width == 16
    assert Image.open(io.BytesIO(svc.inspect_frame(s.id, "head.png", 0, None))).width == 64
    sha = svc.store.get_asset(s.id, "clip.mp4").sha256
    assert svc.inspect_frame(s.id, f"sha256:{sha}", 0, None)
    assert Image.open(io.BytesIO(svc.contact_sheet(s.id, "out.mp4"))).width > 100
    report = svc.quality_check(s.id, "out.mp4", 0.4, 0.6)
    assert report["gates"]["duration_in_window"] and svc.quality_check(s.id, "out.mp4")["file"]


async def test_speech_jobs(svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    s = svc.create_session("speech")
    svc.import_asset(s.id, "ref.wav", data_base64=b64(media["tone"]))

    def synthesize(*_a: Any, out: Path, speaker_wav: Path | None, **kw: Any) -> dict[str, Any]:
        out.write_bytes(media["tone"].read_bytes())
        assert speaker_wav is not None
        return {"model": kw["model"], "device": "cpu"}

    def transcribe(*_a: Any, **kw: Any) -> dict[str, Any]:
        return {"language": "en", "words": [{"w": "hi", "start": 0, "end": 0.5}], "model": kw["model"]}

    monkeypatch.setattr(service_mod.speech, "synthesize", synthesize)
    monkeypatch.setattr(service_mod.speech, "transcribe", transcribe)
    tts = await done(svc, svc.tts(s.id, "Hello", "voice", speaker_asset="ref.wav"))
    assert tts.result["duration_s"] == pytest.approx(1.0, abs=0.05) and tts.result["model"] == svc.runtime.tts_model
    stt = await done(svc, svc.stt(s.id, "voice.wav", "words", model="tiny"))
    assert json.loads(svc.resolve(s.id, "words.json").read_text())["model"] == "tiny" and stt.result["words"]


async def test_blender_jobs(svc: Service) -> None:
    import importlib.util
    import shutil

    if importlib.util.find_spec("bpy") is None and shutil.which("blender") is None:
        pytest.skip("needs bpy wheel or Blender binary (vicp[blender])")
    s = svc.create_session("3d")
    scene = BlenderScene(width=32, height=18, samples=1, frames=1, objects=[Object3D(name="c", type="cube")])
    still = await done(svc, svc.blender_render(s.id, scene, "plate"))
    assert still.result["asset"] == "plate.png", still.error
    anim = await done(svc, svc.blender_render(s.id, scene.model_copy(update={"frames": 2}), "spin"))
    assert anim.result["asset"] == "spin.mp4", anim.error


async def test_models_and_functions(svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc.models, "install", lambda engine, name, tos: Path(f"/m/{engine}/{name}"))
    job = await done(svc, svc.install_model("stt", "tiny"))
    assert job.result == {"engine": "stt", "name": "tiny", "path": "/m/stt/tiny"}
    svc.remove_model("stt", "tiny")
    assert any(m.name == "tiny" for m in svc.model_catalog())

    s = svc.create_session("fn")
    svc.import_asset(s.id, "head.png", data_base64=b64(media["head"]))
    svc.import_asset(s.id, "tone.wav", data_base64=b64(media["tone"]))
    svc.create_function("double_it", "data", "Doubles a number", "def run(p):\n    return p['x'] * 2\n")
    with pytest.raises(ValueError, match="exists"):
        svc.create_function("double_it", "data", "again", "def run(p):\n    return 1\n")
    assert (
        svc.create_function(
            "double_it", "data", "Doubles", "def run(p):\n    return p['x'] * 2\n", replace=True
        ).description
        == "Doubles"
    )
    with pytest.raises(SourceError):
        svc.create_function("bad_fn", "data", "nope", "import os\ndef run(p): pass")
    assert (await done(svc, svc.run_function(s.id, "double_it", {"x": 21}, None, None))).result == {"result": 42}
    svc.create_function("red_fx", "frame", "Red channel", "def run(f, t, p):\n    f[..., 0] = 255\n    return f\n")
    frame = await done(svc, svc.run_function(s.id, "red_fx", {}, "head.png", None))
    assert frame.result["asset"] == "red_fx.png", frame.error
    svc.create_function("quiet_fx", "audio", "Halve", "def run(x, sr, p):\n    return x * 0.5\n")
    assert (await done(svc, svc.run_function(s.id, "quiet_fx", {}, "tone.wav", "q"))).result["asset"] == "q.wav"
    with pytest.raises(ValueError, match="needs input_asset"):
        svc.run_function(s.id, "red_fx", {}, None, None)
    await svc.update_runtime({"eval_enabled": False})
    with pytest.raises(PermissionError):
        svc.run_function(s.id, "double_it", {}, None, None)


async def test_health_reports_hardware(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    service_mod._gpus.cache_clear()
    h = svc.health()
    assert h["engines"]["pyo"] and h["queues"]["render"]["limit"] == 1 and h["gpus"] == []
    monkeypatch.setattr(service_mod.shutil, "which", lambda _n: "/usr/bin/nvidia-smi")
    calls = 0

    def fake_run(*a: object, **k: object) -> object:
        nonlocal calls
        calls += 1
        return types.SimpleNamespace(stdout="NVIDIA RTX 4090, 24564, 1200, 7\n")

    monkeypatch.setattr(service_mod.subprocess, "run", fake_run)
    service_mod._gpus.cache_clear()
    assert service_mod._gpus() == [
        {"name": "NVIDIA RTX 4090", "memory_total_mb": 24564, "memory_used_mb": 1200, "util_pct": 7}
    ]
    # Second call within the TTL reuses the cache: no new nvidia-smi spawn.
    assert service_mod._gpus() == service_mod._gpus() and calls == 1
    service_mod._gpus.cache_clear()
    assert base64  # keep the import used for readability of b64 helpers


async def test_health_helpers_are_pure(svc: Service) -> None:
    """summarize_job_statuses/engine_availability: extracted health pieces, tested direct."""
    from vicp.db import Job, JobStatus

    jobs = [
        Job(
            id="a",
            session_id="s",
            pool="render",
            kind="render",
            status=JobStatus.DONE,
            progress=1.0,
            message="",
            params={},
            result=None,
            error=None,
            created_at=0.0,
            started_at=None,
            finished_at=None,
        ),
        Job(
            id="b",
            session_id="s",
            pool="render",
            kind="render",
            status=JobStatus.FAILED,
            progress=1.0,
            message="",
            params={},
            result=None,
            error=None,
            created_at=0.0,
            started_at=None,
            finished_at=None,
        ),
        Job(
            id="c",
            session_id="s",
            pool="render",
            kind="render",
            status=JobStatus.DONE,
            progress=1.0,
            message="",
            params={},
            result=None,
            error=None,
            created_at=0.0,
            started_at=None,
            finished_at=None,
        ),
    ]
    assert service_mod.summarize_job_statuses(jobs) == {JobStatus.DONE: 2, JobStatus.FAILED: 1}
    assert service_mod.summarize_job_statuses([]) == {}
    engines = service_mod.engine_availability(svc.settings)
    assert set(engines) == {"faster_whisper", "coqui_tts", "torch", "pyo", "blender", "raqm", "ffmpeg"}


async def test_color_grade_ingests_the_graded_output(svc: Service, media: dict[str, Path], tmp_path: Path) -> None:
    """Regression: the graded file must be stored with its real container suffix, not a kind name."""
    lut = _invert_cube(tmp_path / "invert.cube")
    s = svc.create_session("color-grade")
    svc.import_asset(s.id, "clip.mp4", data_base64=b64(media["clip"]))
    result = svc.color_grade(s.id, "clip.mp4", str(lut), "graded.mp4")
    assert result["ok"] is True, result
    assert result["asset"].endswith(".mp4")
    assert result["sha256"]
