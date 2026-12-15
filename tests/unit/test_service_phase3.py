"""Uncovered Service surface: font install, captions branch, voice-enroll failure, blender wrapper,
and the Phase 3 enhancement / grading / finishing wrappers (color_grade, silence_cut, reframe,
audio_enhance, enhance_image, finish_*).

Note on the wrappers: they previously handed ``ingest_file`` the asset *kind* ("video"/"audio")
where an extension ("mp4"/"wav") is expected, so the blob-ingest step always raised
``ValueError: unsupported file type`` after ffmpeg succeeded. Fixed to pass the output's
real suffix; the tests below pin the successful ingest + linked asset.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import vicp.core.service as service_mod
from tests.conftest import b64
from vicp.core.db import FINISHED, Job, JobStatus, NotFoundError
from vicp.core.engines.blender import BlenderScene, Object3D
from vicp.core.media.text import find_font
from vicp.core.service import Service

pytestmark = pytest.mark.anyio

_REAL_WHICH = shutil.which


async def done(svc: Service, job: Job, timeout: float = 120) -> Job:
    for _ in range(int(timeout * 10)):
        job = svc.store.get_job(job.id)
        if job.status in FINISHED:
            return job
        await asyncio.sleep(0.1)
    raise AssertionError(f"job {job.kind} did not finish: {job}")


def _seed(svc: Service, media: dict[str, Path], *names: str) -> str:
    """Create a session and import the named session-scoped media fixtures into it."""
    sid = svc.create_session("phase3").id
    for name in names:
        svc.import_asset(sid, name, data_base64=b64(media[Path(name).stem]))
    return sid


def _probe(path: Path, settings: Any) -> dict[str, Any]:
    out = subprocess.run(
        [settings.ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def _video_size(path: Path, settings: Any) -> tuple[int, int]:
    stream = next(s for s in _probe(path, settings)["streams"] if s["codec_type"] == "video")
    return int(stream["width"]), int(stream["height"])


def _bad_ffprobe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point shutil.which('ffprobe') at a script emitting non-JSON, exercising the probe except path."""
    script = tmp_path / "ffprobe-bad"
    script.write_text("#!/bin/sh\necho 'this is not json'\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda name: str(script) if name == "ffprobe" else _REAL_WHICH(name))


def _no_ffprobe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "ffprobe" else _REAL_WHICH(name))


def _identity_cube(path: Path) -> Path:
    rows = "\n".join(f"{r} {g} {b}" for r in (0.0, 1.0) for g in (0.0, 1.0) for b in (0.0, 1.0))
    path.write_text(f"LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n{rows}\n", encoding="utf-8")
    return path


# -------------------------------------------------------------------------------------- font_install
def test_font_install_success_and_rejections(sync_svc: Service, settings: Any, tmp_path: Path) -> None:
    sid = sync_svc.create_session("fonts").id
    with pytest.raises(ValueError, match=r"needs one of \.ttf/\.otf/\.ttc"):
        sync_svc.font_install(sid, "logo.png")

    sync_svc.import_asset(sid, "broken.ttf", data_base64=base64.b64encode(b"not a font").decode())
    with pytest.raises(ValueError, match="not a readable font"):
        sync_svc.font_install(sid, "broken.ttf")
    assert not (settings.fonts_dir / "broken.ttf").exists()

    src = tmp_path / "brand.ttf"
    src.write_bytes(Path(find_font("Hi")).read_bytes())
    sync_svc.import_asset(sid, "brand.ttf", path=str(src))
    dest = sync_svc.font_install(sid, "brand.ttf")
    assert dest == settings.fonts_dir / "brand.ttf"
    assert dest.read_bytes() == src.read_bytes()

    # sha256: refs carry no extension themselves: the resolved blob decides.
    asset = sync_svc.store.get_asset(sid, "brand.ttf")
    by_sha = sync_svc.font_install(sid, f"sha256:{asset.sha256}")
    assert by_sha.is_file() and by_sha.suffix == ".ttf"
    png = tmp_path / "logo.png"
    Image.new("RGBA", (8, 8)).save(png)
    sync_svc.import_asset(sid, "logo.png", path=str(png))
    png_asset = sync_svc.store.get_asset(sid, "logo.png")
    with pytest.raises(ValueError, match=r"needs one of"):
        sync_svc.font_install(sid, f"sha256:{png_asset.sha256}")


# -------------------------------------------------------------------------------------- captions branch
def test_captions_export_ass_and_unknown_format(sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "words.json")
    asset = sync_svc.captions_export(sid, "words.json", "ass", output="subs.ass", width=640, height=360)
    text = sync_svc.resolve(sid, asset.name).read_text(encoding="utf-8")
    assert asset.name == "subs.ass"
    assert "[Script Info]" in text and "PlayResX: 640" in text and "Dialogue:" in text
    # An unlisted format falls through the match without binding `text` (branch 838 -> 840).
    with pytest.raises(UnboundLocalError):
        sync_svc.captions_export(sid, "words.json", "bogus")  # type: ignore[arg-type]


# -------------------------------------------------------------------------------------- voice enroll
def test_voice_enroll_copy_failure_preserves_previous_sample(
    sync_svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = _seed(sync_svc, media, "tone.wav")
    monkeypatch.setattr(service_mod, "sample_duration", lambda *_a: 10.0)
    voice = sync_svc.voice_enroll(sid, "alice", "tone.wav", consent=True)
    dest = Path(voice.sample_path)
    before = dest.read_bytes()

    def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(service_mod.shutil, "copyfileobj", boom)
    with pytest.raises(OSError, match="disk full"):
        sync_svc.voice_enroll(sid, "alice", "tone.wav", consent=True)
    # The atomic-copy contract: the previously enrolled sample survives, no temp file is left behind.
    assert dest.read_bytes() == before
    assert [p.name for p in dest.parent.iterdir()] == [dest.name]


# -------------------------------------------------------------------------------------- blender wrapper
async def test_blender_render_without_bpy_fails_cleanly(svc: Service) -> None:
    if importlib.util.find_spec("bpy") is not None or shutil.which("blender") is not None:
        pytest.skip("needs bpy wheel or Blender binary (vicp[blender])")
    sid = svc.create_session("3d").id
    scene = BlenderScene(width=32, height=18, samples=1, frames=1, objects=[Object3D(name="c", type="cube")])
    job = await done(svc, svc.blender_render(sid, scene, "plate"))
    assert job.status is JobStatus.FAILED
    assert job.error is not None and "blender failed" in job.error and "bpy" in job.error
    assert not (svc.settings.work_dir / f"{job.id}-frames").exists()


async def test_blender_render_wrapper_still_and_animation(
    svc: Service, settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service-side wrapper around blender.run: frame copy (still) and ffmpeg encode (animation)."""
    seen: dict[str, Any] = {}

    def fake_run(scene: BlenderScene, mapping: dict[str, str], frames_dir: Path, _bin: str | None) -> dict[str, Any]:
        seen["mapping"] = dict(mapping)
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, scene.frames + 1):
            Image.new("RGB", (scene.width, scene.height), (200, 30, 30)).save(frames_dir / f"frame_{i:04d}.png")
        return {"device": "cpu", "frames": scene.frames}

    monkeypatch.setattr(service_mod.blender, "run", fake_run)
    sid = svc.create_session("3dwrap").id
    svc.import_asset(sid, "model.glb", data_base64=base64.b64encode(b"glTF fake").decode())
    scene = BlenderScene(
        width=32,
        height=18,
        samples=1,
        frames=1,
        objects=[Object3D(name="c", type="cube"), Object3D(name="m", type="model", model="model.glb")],
    )
    still = await done(svc, svc.blender_render(sid, scene, "plate"))
    assert still.status is JobStatus.DONE, still.error
    assert still.result is not None and still.result["asset"] == "plate.png" and still.result["frames"] == 1
    assert Path(seen["mapping"]["model.glb"]).is_file()
    assert svc.resolve(sid, "plate.png").is_file()
    assert not (svc.settings.work_dir / f"{still.id}-frames").exists()

    anim = await done(svc, svc.blender_render(sid, scene.model_copy(update={"frames": 3}), "spin"))
    assert anim.status is JobStatus.DONE, anim.error
    assert anim.result is not None and anim.result["asset"] == "spin.mp4" and anim.result["frames"] == 3
    assert _video_size(svc.resolve(sid, "spin.mp4"), settings) == (32, 18)
    assert not (svc.settings.work_dir / f"{anim.id}-frames").exists()


# -------------------------------------------------------------------------------------- color_grade
def test_color_grade_applies_lut_and_ingests(
    sync_svc: Service, settings: Any, media: dict[str, Path], tmp_path: Path
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    lut = _identity_cube(tmp_path / "identity.cube")
    dest = settings.data_dir / "outputs" / "graded.mp4"
    result = sync_svc.color_grade(sid, "clip.mp4", str(lut), "graded.mp4")
    assert result["ok"] is True and result["asset"] == "graded.mp4" and result["sha256"]
    assert sync_svc.store.get_asset(sid, "graded.mp4").sha256 == result["sha256"]
    assert dest.is_file() and dest.stat().st_size > 0
    assert _video_size(dest, settings) == (160, 90)

    missing = sync_svc.color_grade(sid, "clip.mp4", str(tmp_path / "nope.cube"), "nope.mp4")
    assert missing["ok"] is False and "lut not found" in missing["error"]


# -------------------------------------------------------------------------------------- silence_cut (plan)
def test_silence_cut_plan_tone_and_all_silence(sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "clip.mp4", "silence.wav")
    loud = sync_svc.silence_cut(sid, "clip.mp4")
    assert loud["ok"] is True and loud["silence_intervals"] == []
    assert loud["duration_s"] == pytest.approx(1.0, abs=0.2)
    assert len(loud["kept_ranges"]) == 1 and loud["kept_ranges"][0][0] == 0.0

    quiet = sync_svc.silence_cut(sid, "silence.wav")
    assert quiet["ok"] is True and quiet["duration_s"] == pytest.approx(1.0, abs=0.2)
    assert quiet["silence_intervals"][0]["start"] == pytest.approx(0.0, abs=0.1)
    assert quiet["kept_ranges"] == []


def test_silence_cut_plan_probe_failure_and_missing_ffprobe(
    sync_svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sid = _seed(sync_svc, media, "tone.wav")
    _bad_ffprobe(monkeypatch, tmp_path)
    failed = sync_svc.silence_cut(sid, "tone.wav")
    assert failed["ok"] is True and failed["duration_s"] == 0.0 and failed["kept_ranges"] == []

    _no_ffprobe(monkeypatch)
    missing = sync_svc.silence_cut(sid, "tone.wav")
    assert missing["ok"] is True and missing["duration_s"] == 0.0 and missing["kept_ranges"] == []


# -------------------------------------------------------------------------------------- reframe (plan)
def test_reframe_plan_probes_real_dimensions(sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    result = sync_svc.reframe(sid, "clip.mp4", 90, 160)
    assert result == {
        "ok": True,
        "src": (160, 90),
        "dst": (90, 160),
        "ffmpeg_crop": "crop=50:90:55:0,scale=90:160",
    }


def test_reframe_plan_probe_failure_and_missing_ffprobe(
    sync_svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    _bad_ffprobe(monkeypatch, tmp_path)
    failed = sync_svc.reframe(sid, "clip.mp4", 1080, 1920)
    assert failed["src"] == (1920, 1080) and failed["ffmpeg_crop"] == "crop=607:1080:656:0,scale=1080:1920"

    _no_ffprobe(monkeypatch)
    missing = sync_svc.reframe(sid, "clip.mp4", 960, 540)
    assert missing["src"] == (1920, 1080) and missing["ffmpeg_crop"] == "crop=1920:1080:0:0,scale=960:540"


# -------------------------------------------------------------------------------------- audio_enhance
def test_audio_enhance_succeeds_and_png_input_fails(sync_svc: Service, settings: Any, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "tone.wav", "head.png")
    dest = settings.data_dir / "outputs" / "enh.wav"
    result = sync_svc.audio_enhance(sid, "tone.wav", "enh.wav", denoise=True, normalize_lufs=-16.0)
    assert result["ok"] is True and result["asset"] == "enh.wav" and result["sha256"]
    assert sync_svc.store.get_asset(sid, "enh.wav").sha256 == result["sha256"]
    assert dest.is_file() and dest.stat().st_size > 0
    assert float(_probe(dest, settings)["format"]["duration"]) == pytest.approx(1.0, abs=0.5)

    bad = sync_svc.audio_enhance(sid, "head.png", "bad.wav")
    assert bad["ok"] is False and bad["returncode"] != 0


# -------------------------------------------------------------------------------------- enhance_image
def test_enhance_image_ops_and_unknown_op(
    sync_svc: Service, settings: Any, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = _seed(sync_svc, media, "head.png")
    outputs = settings.data_dir / "outputs"

    up = sync_svc.enhance_image(sid, "head.png", "upscale", output="up.png", scale=3)
    assert up["ok"] is True and up["size"] == [192, 144] and up["asset"] == "up.png" and up["sha256"]
    assert sync_svc.store.get_asset(sid, "up.png").sha256 == up["sha256"]
    with Image.open(outputs / "up.png") as img:
        assert img.size == (192, 144)

    nobg = sync_svc.enhance_image(sid, "head.png", "remove_bg", output="nobg.png", threshold=230)
    assert nobg["ok"] is True and nobg["asset"] == "nobg.png"
    with Image.open(outputs / "nobg.png") as img:
        assert img.size == (64, 48) and img.mode == "RGBA"

    face = sync_svc.enhance_image(sid, "head.png", "restore_face", output="face.png")
    assert face["ok"] is True and face["asset"] == "face.png" and (outputs / "face.png").is_file()

    defaulted = sync_svc.enhance_image(sid, "head.png", "upscale", scale=2)
    assert defaulted["ok"] is True and defaulted["asset"].endswith("_x2.png")
    assert (outputs / defaulted["asset"]).is_file()

    assert sync_svc.enhance_image(sid, "head.png", "sharpen") == {"ok": False, "error": "unknown op: sharpen"}

    def failing_upscale(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"ok": False, "error": "engine down"}

    monkeypatch.setattr("vicp.core.enhance.upscale", failing_upscale)
    assert sync_svc.enhance_image(sid, "head.png", "upscale", output="down.png") == {
        "ok": False,
        "error": "engine down",
    }
    with pytest.raises(NotFoundError):
        sync_svc.store.get_asset(sid, "down.png")


def test_output_names_cannot_escape_the_outputs_dir(
    sync_svc: Service, settings: Any, media: dict[str, Path], tmp_path: Path
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4", "tone.wav", "head.png")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.color_grade(sid, "clip.mp4", str(tmp_path / "x.cube"), "../evil.mp4")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.audio_enhance(sid, "tone.wav", "../evil.wav")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.enhance_image(sid, "head.png", "upscale", output=str(tmp_path / "evil.png"))
    assert not (settings.data_dir / "evil.mp4").exists()
    assert not (settings.data_dir / "evil.wav").exists()
    with pytest.raises(NotFoundError):
        sync_svc.store.get_asset(sid, "evil.mp4")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.save_output(sid, "../evil.png", media["clip"], {})
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.get_timeline(sid, "../evil")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.font_install(sid, "../evil.ttf")
    with pytest.raises(ValueError, match="invalid session id"):
        sync_svc.decision_record("../bad", "stage", "choice")
    # A LUT that resolves but fails inside ffmpeg returns the failure, ingesting nothing.
    garbage = tmp_path / "garbage.cube"
    garbage.write_text("this is not a lut\n", encoding="utf-8")
    failed = sync_svc.color_grade(sid, "clip.mp4", str(garbage), "broken.mp4")
    assert failed["ok"] is False
    with pytest.raises(NotFoundError):
        sync_svc.store.get_asset(sid, "broken.mp4")
    # A LUT outside the import roots is refused without touching ffmpeg.
    outside = sync_svc.color_grade(sid, "clip.mp4", str(tmp_path.parent / "outside.cube"), "graded.mp4")
    assert outside["ok"] is False and "outside the import roots" in outside["error"]


# -------------------------------------------------------------------------------------- finish_reframe
def _probe_raises(*_args: object, **_kwargs: object) -> dict[str, Any]:
    raise service_mod.ffmpeg.FFmpegError("cannot probe")


def test_finish_reframe_probes_missing_meta(
    sync_svc: Service, settings: Any, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    # No width/height in the asset meta: the real stream size is probed (160x90),
    # so the portrait plan fits instead of assuming 1080p and failing.
    dest = settings.data_dir / "outputs" / "reframed.mp4"
    result = sync_svc.finish_reframe(sid, "clip.mp4", 90, 160, "reframed.mp4")
    assert result["ok"] is True and _video_size(dest, settings) == (90, 160)

    # Partial meta still probes the missing side; complete meta skips the probe.
    asset = sync_svc.store.get_asset(sid, "clip.mp4")
    sync_svc.store.link_asset(sid, "clip.mp4", asset.sha256, {"source": "path", "width": 160})
    assert sync_svc.finish_reframe(sid, "clip.mp4", 90, 160, "half.mp4")["ok"] is True
    sync_svc.store.link_asset(sid, "clip.mp4", asset.sha256, {"source": "path", "width": 160, "height": 90})

    # sha256: refs have no store row either; probing makes them work too.
    by_sha = sync_svc.finish_reframe(sid, f"sha256:{asset.sha256}", 90, 160, "by_sha.mp4")
    assert by_sha["ok"] is True

    # Complete meta skips the probe entirely: even a broken probe cannot matter.
    monkeypatch.setattr(service_mod.ffmpeg, "probe", _probe_raises)
    assert sync_svc.finish_reframe(sid, "clip.mp4", 90, 160, "meta.mp4")["ok"] is True

    # An unreadable probe keeps the conservative 1080p default, whose crop the 160x90 clip rejects.
    # The sha256: ref has no store row, so the probe branch is the one that runs.
    bad = sync_svc.finish_reframe(sid, f"sha256:{asset.sha256}", 90, 160, "bad.mp4")
    assert bad["ok"] is False and bad["returncode"] != 0
    assert not (settings.data_dir / "outputs" / "bad.mp4").exists()  # partial output cleaned up


# -------------------------------------------------------------------------------------- finish_silence_cut
def test_finish_silence_cut_succeeds_and_silence_has_no_ranges(
    sync_svc: Service, settings: Any, media: dict[str, Path]
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4", "silence.wav")
    dest = settings.data_dir / "outputs" / "trimmed.mp4"
    result = sync_svc.finish_silence_cut(sid, "clip.mp4", "trimmed.mp4")
    assert result["ok"] is True and result["asset"] == "trimmed.mp4" and result["sha256"] and result["ranges"]
    assert sync_svc.store.get_asset(sid, "trimmed.mp4").sha256 == result["sha256"]
    assert dest.is_file() and _video_size(dest, settings) == (160, 90)

    nothing = sync_svc.finish_silence_cut(sid, "silence.wav", "nothing.mp4")
    assert nothing == {"ok": False, "error": "no kept ranges"}


def test_finish_silence_cut_surfaces_probe_failures(
    sync_svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    # A failed probe must surface instead of silently planning against duration 0.
    monkeypatch.setattr(service_mod.ffmpeg, "probe", _probe_raises)
    failed = sync_svc.finish_silence_cut(sid, "clip.mp4", "failed.mp4")
    assert failed["ok"] is False and "ffprobe failed" in failed["error"]

    monkeypatch.setattr(service_mod.ffmpeg, "probe", lambda *_a, **_k: {"format": {}})
    unknown = sync_svc.finish_silence_cut(sid, "clip.mp4", "unknown.mp4")
    assert unknown == {"ok": False, "error": "could not determine duration"}


def test_finish_silence_cut_probe_failure_and_missing_ffprobe(
    sync_svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    # finish_silence_cut reads the configured ffprobe (not shutil.which), so point it at broken binaries.
    script = tmp_path / "ffprobe-bad"
    script.write_text("#!/bin/sh\necho 'this is not json'\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(sync_svc.settings, "ffprobe", str(script))
    failed = sync_svc.finish_silence_cut(sid, "clip.mp4", "probe-failed.mp4")
    assert failed["ok"] is False and "ffprobe failed" in failed["error"]

    monkeypatch.setattr(sync_svc.settings, "ffprobe", str(tmp_path / "missing-ffprobe"))
    missing = sync_svc.finish_silence_cut(sid, "clip.mp4", "no-probe.mp4")
    assert missing["ok"] is False and "ffprobe failed" in missing["error"]


def test_finish_validates_output_before_writing(sync_svc: Service, settings: Any, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "clip.mp4")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.finish_reframe(sid, "clip.mp4", 90, 90, "../../escape.mp4")
    assert not (settings.data_dir / "escape.mp4").exists()
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.finish_silence_cut(sid, "clip.mp4", "../escape.mp4")
    with pytest.raises(ValueError, match="invalid asset name"):
        sync_svc.finish_audio_mix(sid, "clip.mp4", [], "../escape.mp4")


def test_finish_failure_keeps_a_previous_output(
    sync_svc: Service, settings: Any, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.core.media import finish as finish_mod

    sid = _seed(sync_svc, media, "clip.mp4")
    dest = settings.data_dir / "outputs" / "keep.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"previous")
    monkeypatch.setattr(finish_mod, "apply_reframe", lambda *_a, **_k: {"ok": False, "error": "boom"})
    result = sync_svc.finish_reframe(sid, "clip.mp4", 90, 160, "keep.mp4")
    assert result == {"ok": False, "error": "boom"}
    assert dest.read_bytes() == b"previous"  # a failed run never deletes a good output
    assert not (dest.parent / ".keep.partial.mp4").exists()


def test_finish_audio_mix_validates_gains(sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "clip.mp4", "tone.wav")
    with pytest.raises(ValueError):
        sync_svc.finish_audio_mix(sid, "clip.mp4", [{"asset": "tone.wav", "gain_db": "abc"}], "x.mp4")
    with pytest.raises(ValueError, match="finite"):
        sync_svc.finish_audio_mix(sid, "clip.mp4", [{"asset": "tone.wav", "gain_db": float("nan")}], "x.mp4")
    # An explicit null means 0 dB rather than a TypeError.
    assert sync_svc.finish_audio_mix(sid, "clip.mp4", [{"asset": "tone.wav", "gain_db": None}], "null-gain.mp4")["ok"]


# -------------------------------------------------------------------------------------- finish_audio_mix
def test_finish_audio_mix_succeeds_and_bad_tracks(sync_svc: Service, settings: Any, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media, "clip.mp4", "tone.wav")
    assert sync_svc.finish_audio_mix(sid, "clip.mp4", [], "mix.mp4") == {"ok": False, "error": "no tracks"}
    with pytest.raises(NotFoundError):
        sync_svc.finish_audio_mix(sid, "clip.mp4", [{"asset": "ghost.wav"}], "mix.mp4")

    dest = settings.data_dir / "outputs" / "mix.mp4"
    # Second track omits gain_db, exercising the 0.0 dB default.
    result = sync_svc.finish_audio_mix(
        sid, "clip.mp4", [{"asset": "tone.wav", "gain_db": -3}, {"asset": "tone.wav"}], "mix.mp4"
    )
    assert result["ok"] is True and result["asset"] == "mix.mp4" and result["sha256"]
    assert sync_svc.store.get_asset(sid, "mix.mp4").sha256 == result["sha256"]
    assert dest.is_file() and _video_size(dest, settings) == (160, 90)
    assert any(s["codec_type"] == "audio" for s in _probe(dest, settings)["streams"])


def test_sequence_clip_confined_to_import_roots(sync_svc: Service) -> None:
    session = sync_svc.create_session("seq")
    with pytest.raises(PermissionError, match="VICP_IMPORT_ROOTS"):
        sync_svc.sequence_clip(session.id, "/etc", "*.png", "out.mp4")
