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

import vicp.core.service as service_mod
from tests.conftest import b64
from vicp.core.batch import BATCH_CACHE_DOC, BatchRecipe
from vicp.core.db import FINISHED, Job, JobStatus, NotFoundError
from vicp.core.engines.blender import BlenderScene, Object3D
from vicp.core.graphics import GraphicsSpec
from vicp.core.media.text import find_font
from vicp.core.sandbox import SourceError
from vicp.core.schemas import Effect, Timeline
from vicp.core.service import Service, lint_timeline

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


async def test_compound_timeline_renders_expanded(svc: Service) -> None:
    s = svc.create_session("compound")
    inner = Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "red", "start_f": 0, "end_f": 15, "source": {"kind": "color", "color": "#ff0000"}}],
        }
    )
    outer = Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 20,
            "layers": [{"id": "c", "start_f": 5, "end_f": 20, "source": {"kind": "compound", "timeline": "inner"}}],
        }
    )
    svc.save_timeline(s.id, "inner", inner)
    svc.save_timeline(s.id, "main", outer)
    img = Image.open(io.BytesIO(svc.preview_frame(s.id, "main", 6, None))).convert("RGB")
    assert img.getpixel((32, 18)) == (255, 0, 0)  # inner color, offset by the compound layer's start
    dangling = Timeline.model_validate(
        {
            **outer.model_dump(),
            "layers": [{**outer.layers[0].model_dump(), "source": {"kind": "compound", "timeline": "nope"}}],
        }
    )
    svc.save_timeline(s.id, "dangling", dangling)
    with pytest.raises(NotFoundError, match="nope"):
        svc.preview_frame(s.id, "dangling", 0, None)


async def test_plugins_service_reports_ordered_manifests(svc: Service) -> None:
    root = svc.settings.data_dir / "plugins"
    payloads = {"b": {"name": "b", "requires": ["a"]}, "a": {"name": "a"}, "bad": {"name": "bad", "entry": "/x"}}
    for dirname, payload in payloads.items():
        (root / dirname).mkdir(parents=True, exist_ok=True)
        (root / dirname / "plugin.json").write_text(json.dumps(payload), encoding="utf-8")
    report = svc.plugins()
    assert report["root"] == str(root)
    assert report["order"] == ["a", "b", "bad"]  # dependency order, broken entry last
    assert any(error.startswith("bad: entry must be relative") for error in report["errors"])


async def test_math_render_asset(svc: Service) -> None:
    s = svc.create_session("math")
    asset = svc.math_render(s.id, r"\\alpha^2", "eq.png")
    assert asset.name == "eq.png" and asset.kind == "image"


async def test_shot_sequence_apply_creates_timeline(svc: Service) -> None:
    sid = svc.create_session("sequence").id
    out = svc.shot_sequence_apply(sid, "promo", ["crash-zoom-punch", "radial-wave"], total_frames=120)
    assert out["shots"] == 2 and out["end_f"] == 120
    default = svc.shot_sequence_apply(sid, "promo-arc")
    assert default["shots"] == 4
    teaser = svc.shot_sequence_apply(sid, "teaser", total_frames=200, arc="social-teaser")
    assert teaser["shots"] == 4 and teaser["end_f"] == 200
    wiped = svc.shot_sequence_apply(sid, "wiped", total_frames=200, arc="social-teaser", transition="wipe")
    assert wiped["shots"] == 4
    slotted = svc.shot_sequence_apply(sid, "slotted", total_frames=200, slot_recipes=["crash-zoom-punch"] * 4)
    assert slotted["shots"] == 4


async def test_save_document_caps_size_and_lists_real_sessions(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    session = svc.create_session("docs")
    svc.save_document(session.id, "small", {"k": 1})
    assert svc.list_documents(session.id) == ["small"]
    monkeypatch.setattr(svc.settings, "max_document_mb", 1)
    with pytest.raises(ValueError, match="too large"):
        svc.save_document(session.id, "big", {"k": "x" * (1024 * 1024 + 1)})


async def test_multicam_inputs_are_validated(svc: Service, media: dict[str, Path]) -> None:
    session = svc.create_session("multicam")
    svc.import_asset(session.id, "clip.mp4", data_base64=b64(media["clip"]))
    with pytest.raises(ValueError, match="switch row"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[0.0, 1.0]], "x.mp4")
    with pytest.raises(ValueError, match="integer"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[0.0, 1.0, 0.5]], "x.mp4")
    with pytest.raises(ValueError, match="switch row"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], ["123"], "x.mp4")  # a string is not a row
    with pytest.raises(ValueError, match="numbers"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[0.0, 1.0, True]], "x.mp4")
    with pytest.raises(ValueError, match="numbers"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[0.0, 1.0, "0"]], "x.mp4")
    with pytest.raises(ValueError, match="finite"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[0.0, float("nan"), 0]], "x.mp4")
    with pytest.raises(ValueError, match="finite"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[float("inf"), 1.0, 0]], "x.mp4")
    with pytest.raises(ValueError, match="non-negative"):
        svc.multicam_cut(session.id, ["clip.mp4"], [0.0], [[0.0, 1.0, -1]], "x.mp4")
    with pytest.raises(ValueError, match="invalid asset name"):
        svc.get_document(session.id, "../bad")


async def test_decision_log_round_trip(svc: Service) -> None:
    session = svc.create_session("decisions")
    assert svc.decision_list(session.id) == []
    first = svc.decision_record(
        session.id, "script", "hook", confidence=0.8, alternatives=["calm"], reasoning="shorter"
    )
    assert first["stage"] == "script" and first["reasoning"] == "shorter" and first["alternatives"] == ["calm"]
    svc.decision_record(session.id, "render", "x264")
    assert len(svc.decision_list(session.id)) == 2
    assert [d["stage"] for d in svc.decision_list(session.id, stage="script")] == ["script"]
    # Decisions are per session.
    assert svc.decision_list(svc.create_session("other").id) == []
    with pytest.raises(NotFoundError):
        svc.decision_list("00000000-0000-0000-0000-000000000000")


async def test_storyboard_gate_round_trip(svc: Service) -> None:
    session = svc.create_session("gates")
    assert svc.storyboard_gate_list(session.id) == []
    gate = svc.storyboard_gate_append(
        session.id, "s1", contact_sheet_path="sheet.png", takes=["t1"], quality_scores={"t1": 0.9}
    )
    assert gate["scene_id"] == "s1" and gate["status"] == "pending" and gate["takes"] == ["t1"]
    approved = svc.storyboard_gate_approve(session.id, "s1", by="alice")
    assert approved["status"] == "approved" and approved["approved_by"] == "alice"
    rejected = svc.storyboard_gate_reject(session.id, "s1", reason="too dark")
    assert rejected["status"] == "rejected" and rejected["rejected_reason"] == "too dark"
    svc.storyboard_gate_append(session.id, "s2")
    assert [g["scene_id"] for g in svc.storyboard_gate_list(session.id)] == ["s1", "s2"]
    assert svc.storyboard_gate_delete(session.id, "s2") is True
    assert svc.storyboard_gate_delete(session.id, "s2") is False
    with pytest.raises(ValueError, match="no storyboard gate"):
        svc.storyboard_gate_approve(session.id, "missing")


async def test_event_log_round_trip(svc: Service) -> None:
    session = svc.create_session("events")
    assert svc.event_list(session.id) == []
    first = svc.event_emit(session.id, "render_started", {"job": "j1"})
    assert first["kind"] == "render_started" and first["payload"] == {"job": "j1"}
    svc.event_emit(session.id, "render_done")
    assert [e["kind"] for e in svc.event_list(session.id)] == ["render_started", "render_done"]
    assert [e["kind"] for e in svc.event_list(session.id, since=first["timestamp"])] == [
        "render_started",
        "render_done",
    ]
    assert svc.event_list(session.id, since=first["timestamp"] + 1) == []
    # Events are per session.
    assert svc.event_list(svc.create_session("other").id) == []


async def test_video_analysis_brief(svc: Service, media: dict[str, Path]) -> None:
    session = svc.create_session("brief")
    svc.import_asset(session.id, "clip.mp4", data_base64=b64(media["clip"]))
    brief = svc.video_analysis_brief(session.id, "clip.mp4")
    assert brief["path"].endswith(".mp4") and brief["facts"]
    with pytest.raises(NotFoundError):
        svc.video_analysis_brief(session.id, "missing.mp4")


async def test_source_media_helpers(svc: Service, media: dict[str, Path]) -> None:
    session = svc.create_session("source")
    svc.import_asset(session.id, "clip.mp4", data_base64=b64(media["clip"]))
    facts = svc.source_media_probe(session.id, "clip.mp4")
    assert facts["ok"] and facts["video"]["codec"]
    notes = svc.source_media_implications(facts)
    assert isinstance(notes, list)
    assert svc.source_media_implications({"ok": False}) == ["unreadable media; verify file"]
    with pytest.raises(NotFoundError):
        svc.source_media_probe(session.id, "missing.mp4")


async def test_contract_check(svc: Service) -> None:
    results = svc.contract_check(
        [
            {"name": "good", "has_execute": True, "input_schema": {}, "output_schema": {}},
            {"name": "", "has_execute": False},
        ]
    )
    assert results[0]["ok"] is True and results[0]["failures"] == []
    assert results[1]["ok"] is False
    assert results[1]["failures"] == [
        "missing name",
        "missing execute",
        "missing input schema",
        "missing output schema",
    ]


async def test_backlot_simulate(svc: Service) -> None:
    run = svc.backlot_simulate("demo", ["script", "render"])
    assert run["project"] == "demo"
    assert [stage["name"] for stage in run["stages"]] == ["script", "render"]
    assert run["stages"][0]["cost_usd"] == 0.05 and run["stages"][1]["duration_s"] == 1.2
    assert round(run["total_cost_usd"], 6) == 0.15 and round(run["total_duration_s"], 6) == 2.2


async def test_avatar_engines_and_render(svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    engines = svc.avatar_engines()
    assert engines[0]["name"] == "lipsync-2d" and engines[0]["available"] is True
    session = svc.create_session("avatar")
    svc.import_asset(session.id, "head.png", data_base64=b64(media["head"]))
    svc.import_asset(session.id, "tone.wav", data_base64=b64(media["tone"]))
    out = svc.avatar_render(session.id, "head.png", "tone.wav", output="talking", fps=12, width=64, height=36)
    assert out["asset"] == "talking.mp4" and out["backend"] == "lipsync-2d"
    assert out["frames"] >= 12 and out["size"] == [64, 36] and out["peak_openness"] > 0
    report = svc.quality_check(session.id, "talking.mp4", 0.0, 3.0)
    assert report["file"] and report["gates"]["duration_in_window"]
    with pytest.raises(ValueError, match="not installed"):
        svc.avatar_render(session.id, "head.png", "tone.wav", backend="sadtalker")
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())

    def fake_runner(image: Path, audio: Path, out: Path) -> dict[str, float]:
        out.write_bytes(b"fake mp4")
        return {"frames": 2, "duration_s": 0.1}

    monkeypatch.setattr("vicp.core.engines.avatar.load_runner", lambda _name: fake_runner)
    ml = svc.avatar_render(session.id, "head.png", "tone.wav", output="ml", backend="sadtalker")
    assert ml["backend"] == "sadtalker" and ml["asset"] == "ml.mp4" and ml["frames"] == 2
    monkeypatch.setattr("vicp.core.engines.avatar.load_runner", lambda _name: lambda *args: {})
    with pytest.raises(ValueError, match="produced no output"):
        svc.avatar_render(session.id, "head.png", "tone.wav", backend="sadtalker")


async def test_remotion_import(svc: Service) -> None:
    session = svc.create_session("remotion")
    saved = svc.remotion_import(
        session.id,
        {
            "fps": 24,
            "durationInFrames": 48,
            "sequences": [{"from": 0, "durationInFrames": 24, "element": {"type": "text", "text": "Hi"}}],
        },
    )
    assert saved["name"] == "remotion" and saved["frames"] == 48 and saved["layers"] == 1
    assert svc.get_timeline(session.id, "remotion").fps == 24


async def test_scene3d_simulate(svc: Service) -> None:
    scene = {
        "objects": [
            {"shape": {"kind": "sphere3d"}, "physics": {"height": 1.0, "collide": True}},
            {"shape": {"kind": "sphere3d"}, "x": 0.5, "physics": {"height": 1.0, "collide": True}},
        ]
    }
    report = svc.scene3d_simulate(scene, 0.2, 320, 180)
    assert report["nodes"] == [0, 1] and len(report["bodies"]) == 2
    assert svc.scene3d_simulate({"objects": [{"shape": {"kind": "box3d"}}]}, 0.0)["bodies"] == []


async def test_scene_apply_creates_timeline(svc: Service) -> None:
    sid = svc.create_session("scene").id
    out = svc.scene_apply(
        sid,
        "scene",
        {
            "tracks": {"t": {"source": {"kind": "text", "text": "Hi"}}},
            "steps": [
                {"play": [{"track": "t", "animation": {"kind": "fade_in"}, "frames": 10}]},
                {"section": "done"},
            ],
        },
    )
    assert out["end_f"] == 10 and out["sections"] == [("done", 10)]


async def test_shot_recipe_apply_creates_timeline(svc: Service) -> None:
    sid = svc.create_session("recipe").id
    out = svc.shot_recipe_apply(sid, "crash-zoom-punch", "shot")
    assert out["recipe"] == "crash-zoom-punch"
    assert out["layers"] == 5  # camera recipe adds its frame prop
    assert out["end_f"] > 0
    with pytest.raises(NotFoundError):
        svc.shot_recipe_apply(sid, "missing", "shot")


async def test_blender_bridge_helpers(svc: Service, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vicp.core.engines import blender_socket as bs

    class _Fake:
        def __init__(self, *_a: object, **_k: object) -> None:
            pass

        def __enter__(self) -> _Fake:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def list_objects(self) -> list[str]:
            return ["Cube"]

        def execute_code(self, code: str) -> dict[str, str]:
            return {"code": code}

        def snapshot(self, path: str) -> dict[str, str]:
            return {"path": path}

    monkeypatch.setattr(bs, "BlenderSocketClient", _Fake)
    assert svc.blender_bridge_objects() == ["Cube"]
    assert svc.blender_bridge_execute("print(1)") == {"code": "print(1)"}
    await svc.update_runtime({"eval_enabled": False})
    with pytest.raises(PermissionError, match="eval_enabled"):
        svc.blender_bridge_execute("print(2)")
    await svc.update_runtime({"eval_enabled": True})
    shot = tmp_path / "x.png"  # snapshot paths are confined to the import roots
    assert svc.blender_bridge_snapshot(str(shot)) == {"path": str(shot)}
    with pytest.raises(PermissionError, match="VICP_IMPORT_ROOTS"):
        svc.blender_bridge_snapshot("/nope/x.png")


async def test_media_probe(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clip = tmp_path / "clip.mp4"  # probe paths must live under the import roots (tmp_path)
    clip.write_bytes(media["clip"].read_bytes())
    assert svc.confine_path(str(clip), must_exist=True) == clip.resolve()
    with pytest.raises(ValueError, match="no such file"):
        svc.confine_path(str(tmp_path / "missing.mp4"), must_exist=True)
    info = svc.media_probe(str(clip))
    assert info["duration_s"] > 0 and info["duration_f"] >= 1 and info["fps"] == 30
    with pytest.raises(PermissionError, match="outside the server's VICP_IMPORT_ROOTS"):
        svc.media_probe("/nope/missing.mp4")  # outside the import roots: refused before probing
    with pytest.raises(ValueError, match="no such file"):
        svc.media_probe(str(tmp_path / "missing.mp4"))  # inside the roots but absent
    monkeypatch.setattr("vicp.core.service.ffmpeg.probe", lambda *_a: {"format": {}})
    with pytest.raises(ValueError, match="could not determine"):
        svc.media_probe(str(clip))


async def test_timeline_fit(svc: Service, tmp_path: Path) -> None:
    sid = svc.create_session("fit").id
    tl = simple()
    short = tl.model_copy(update={"duration_f": 2})
    svc.save_timeline(sid, "main", short)
    out = svc.timeline_fit(sid, "main")
    assert out["old_duration_f"] == 2
    assert out["duration_f"] == max(2, *(layer.end_f for layer in short.layers))
    # Already long enough: unchanged (fit never shrinks).
    again = svc.timeline_fit(sid, "main")
    assert again["duration_f"] == out["duration_f"] == again["old_duration_f"]


async def test_blender_bridge_probe_offline(svc: Service) -> None:
    assert svc.blender_bridge_probe("127.0.0.1", 1) == {"available": False}


async def test_shot_recipe_list_and_get(svc: Service) -> None:
    items = svc.shot_recipe_list()
    assert len(items) >= 100
    one = svc.shot_recipe_get(items[0]["id"])
    assert one is not None and one["id"] == items[0]["id"]
    assert svc.shot_recipe_get("nope-nope") is None
    filtered = svc.shot_recipe_list(category="camera")
    assert all(r["category"] == "camera" for r in filtered)
    searched = svc.shot_recipe_list(query="zoom")
    assert len(searched) > 0


async def test_graphics_template_adds_layers(svc: Service) -> None:
    s = svc.create_session("graphics")
    svc.save_timeline(s.id, "main", simple())
    result = svc.graphics_add(s.id, "main", GraphicsSpec(template="lower-third", start_f=0, end_f=15, name="Ada"))
    assert result["template"] == "lower-third"
    assert {"lower-third-bar", "lower-third-name"} <= {layer.id for layer in svc.get_timeline(s.id, "main").layers}
    again = svc.graphics_add(s.id, "main", GraphicsSpec(template="lower-third", start_f=0, end_f=15, name="Ada"))
    assert again["layer_ids"] == ["lower-third-bar-2", "lower-third-name-2"]


async def test_batch_process_cache_force_and_errors(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("batch")
    svc.import_asset(s.id, "clip.mp4", data_base64=b64(media["clip"]))
    cut_recipe = BatchRecipe.model_validate(
        {"glob": "*.mp4", "steps": [{"tool": "cut_ranges", "args": {"ranges": [[0.0, 0.2]]}}]}
    )
    plan = svc.batch_process(s.id, cut_recipe, dry_run=True)
    assert isinstance(plan, dict) and plan["pending"] == 1 and plan["items"][0]["output"] == "clip_batch.mp4"
    job = svc.batch_process(s.id, cut_recipe, "report.json")
    assert isinstance(job, Job)
    finished = await done(svc, job)
    assert finished.status is JobStatus.DONE and finished.result["done"] == 1 and finished.result["errors"] == 0
    assert "clip_batch.mp4" in {asset.name for asset in svc.store.list_assets(s.id)}
    again = svc.batch_process(s.id, cut_recipe, "report2.json")
    assert isinstance(again, Job)
    cached = await done(svc, again)
    assert cached.result["cached"] == 1 and cached.result["done"] == 0
    forced = svc.batch_process(s.id, cut_recipe, "report3.json", force=True)
    assert isinstance(forced, Job)
    assert (await done(svc, forced)).result["done"] == 1
    bad_recipe = BatchRecipe.model_validate(
        {"glob": "*.mp4", "steps": [{"tool": "cut_ranges", "args": {"ranges": [[5.0, 1.0]]}}]}
    )
    bad = svc.batch_process(s.id, bad_recipe, "bad.json", force=True)
    assert isinstance(bad, Job)
    assert (await done(svc, bad)).result["errors"] == 1  # one bad item is reported, not raised
    svc.save_document(s.id, BATCH_CACHE_DOC, {"entries": "not-a-map"})
    assert svc.batch_process(s.id, cut_recipe, dry_run=True)["pending"] == 1  # corrupt cache is ignored
    with pytest.raises(ValueError, match="no session assets match"):
        svc.batch_process(s.id, cut_recipe.model_copy(update={"glob": "*.wav"}))


async def test_audio_analyze_kinds(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("audio")
    svc.import_asset(s.id, "tone.wav", data_base64=b64(media["tone"]))
    assert svc.audio_analyze(s.id, "tone.wav", "tempo")["beat_count"] >= 0
    assert svc.audio_analyze(s.id, "tone.wav", "onsets")["onset_count"] >= 0
    assert svc.audio_analyze(s.id, "tone.wav", "chroma")["dominant"]
    assert svc.audio_analyze(s.id, "tone.wav", "mel", n_mels=8)["n_mels"] == 8
    assert svc.audio_analyze(s.id, "tone.wav", "mfcc", n_mfcc=5)["n_mfcc"] == 5
    assert svc.audio_analyze(s.id, "tone.wav", "pitch")["voiced_frames"] >= 0
    assert svc.audio_analyze(s.id, "tone.wav", "spectral")["rms_mean"] is not None
    assert svc.audio_analyze(s.id, "tone.wav", "hpss")["harmonic_share"] is not None
    assert svc.audio_analyze(s.id, "tone.wav", "segments", n_segments=3)["n_segments"] >= 1
    assert svc.audio_analyze(s.id, "tone.wav", "summary")["chroma"]["dominant"]
    with pytest.raises(ValueError, match="unknown analysis kind"):
        svc.audio_analyze(s.id, "tone.wav", "nope")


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

    seen: dict[str, Any] = {}

    def synthesize_sentences(*_a: Any, out: Path, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        out.write_bytes(media["tone"].read_bytes())
        return {"model": kw["model"], "device": "cpu", "sentences": [{"text": t} for t in kw["sentences"]]}

    monkeypatch.setattr(service_mod.speech, "synthesize", synthesize_sentences)
    timed = await done(svc, svc.tts(s.id, "One. Two.", "timed", sentence_timings=True, sentence_pause_s=0.5))
    assert seen["sentences"] == ["One.", "Two."] and seen["pause_s"] == 0.5
    assert [sentence["text"] for sentence in timed.result["sentences"]] == ["One.", "Two."]
    stt = await done(svc, svc.stt(s.id, "voice.wav", "words", model="tiny"))
    assert json.loads(svc.resolve(s.id, "words.json").read_text())["model"] == "tiny" and stt.result["words"]


async def test_tts_piper_routing_and_clone_rejection(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    s = svc.create_session("piper")
    svc.import_asset(s.id, "ref.wav", data_base64=b64(media["tone"]))

    def synthesize_piper(*_a: Any, out: Path, **kw: Any) -> dict[str, Any]:
        out.write_bytes(media["tone"].read_bytes())
        return {"model": kw["model"], "engine": "piper"}

    monkeypatch.setattr(service_mod.piper, "synthesize_piper", synthesize_piper)
    job = await done(svc, svc.tts(s.id, "Hello", "piper-voice", model="piper:en_US-lessac-medium"))
    assert job.result["engine"] == "piper" and job.result["duration_s"] == pytest.approx(1.0, abs=0.05)
    with pytest.raises(ValueError, match="fixed single-speaker"):
        svc.tts(s.id, "Hello", "x", model="piper:en_US-lessac-medium", speaker_asset="ref.wav")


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
    from vicp.core.db import Job, JobStatus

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
    assert set(engines) == {"faster_whisper", "coqui_tts", "piper_tts", "torch", "pyo", "blender", "raqm", "ffmpeg"}


async def test_save_output_honours_local_save_cap(svc: Service, tmp_path: Path) -> None:
    session = svc.create_session("cap")
    small = tmp_path / "small.png"
    small.write_bytes(b"\x89PNG" + b"\x00" * 64)
    # Default (local_save_max_mb=0): effectively uncapped, small file ingests fine.
    asset = svc.save_output(session.id, "small.png", small, {})
    assert asset.name == "small.png"
    # Operator-set 1 MiB cap: a larger local render is refused, not ingested.
    svc.settings.local_save_max_mb = 1
    big = tmp_path / "big.png"
    big.write_bytes(b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="MiB limit"):
        svc.save_output(session.id, "big.png", big, {})


async def test_stock_download_confines_to_session(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    session = svc.create_session("stock")
    # Happy path with the network iterator replaced (SSRF/URL handling is
    # covered in test_stock_fetch_ssrf): bytes land as a session upload asset.
    monkeypatch.setattr(service_mod, "iter_download_chunks", lambda url, cap: iter([b"RIFF", b"data-bytes"]))
    asset = svc.stock_download(session.id, "https://example.com/a.wav", "a.wav")
    assert asset.name == "a.wav" and asset.meta["storage"] == "uploads" and asset.meta["source"] == "stock"
    assert svc.resolve(session.id, "a.wav").read_bytes() == b"RIFFdata-bytes"
    with pytest.raises(ValueError, match="max_bytes"):
        svc.stock_download(session.id, "https://example.com/a.wav", "b.wav", max_bytes=0)
    with pytest.raises(ValueError, match="invalid asset name"):
        svc.stock_download(session.id, "https://example.com/a.wav", "../evil.wav")
    with pytest.raises(NotFoundError):
        svc.stock_download("no-such-session", "https://example.com/a.wav", "a.wav")


async def test_film_convert_and_export_round_trip(svc: Service) -> None:
    html = (
        '<meta name="viewport" content="width=640, height=360"><section>'
        '<video id="v" src="clip.mp4#t=1,3" at="0"></video>'
        '<iframe id="t" title="Hello" at="0.5" dur="2"></iframe>'
        "</section>"
    )
    tl = svc.film_convert(html)
    assert tl.width == 640 and [layer.id for layer in tl.layers] == ["v", "t"]
    session = svc.create_session("film")
    # Text-only timeline saves without assets; export it back to film.html.
    svc.save_timeline(session.id, "main", simple())
    exported = svc.film_export(session.id, "main")
    assert 'id="t"' in exported and "Hi" in exported


async def test_film_convert_applies_session_overrides(svc: Service) -> None:
    html = (
        '<meta name="viewport" content="width=640, height=360"><section>'
        '<video id="v" src="clip.mp4#t=1,3" at="0"></video>'
        "</section>"
    )
    session = svc.create_session("overrides")
    assert svc.override_list(session.id) == {}
    stored = svc.override_set(session.id, "v", {"x": 0.25, "scale": 2.0, "bogus": "kept"})
    assert stored["x"] == 0.25 and stored["bogus"] == "kept"
    assert svc.film_convert(html).layers[0].transform.x == 0.5  # no session: untouched
    edited = svc.film_convert(html, session.id)
    assert edited.layers[0].transform.x == 0.25 and edited.layers[0].transform.scale == 2.0
    assert svc.override_list(session.id)["v"]["scale"] == 2.0
    svc.override_remove(session.id, "v")
    assert svc.override_list(session.id) == {}
    assert svc.film_convert(html, session.id).layers[0].transform.x == 0.5


async def test_nle_export_requires_extra_or_writes_xml(svc: Service) -> None:
    import importlib.util

    session = svc.create_session("nle")
    svc.save_timeline(session.id, "main", simple())
    if importlib.util.find_spec("opentimelineio") is None:
        with pytest.raises(RuntimeError, match=r"vicp\[nle\]"):
            svc.nle_export(session.id, "main")
    else:
        asset = svc.nle_export(session.id, "main")
        assert asset.name == "timeline.xml"
        body = svc.resolve(session.id, "timeline.xml").read_text(encoding="utf-8")
        assert "<xmeml" in body
        otio_asset = svc.nle_export(session.id, "main", "edit.otio")
        assert otio_asset.name == "edit.otio"
        otio_body = svc.resolve(session.id, "edit.otio").read_text(encoding="utf-8")
        assert "OTIO_SCHEMA" in otio_body
        reimported = svc.nle_import(session.id, "edit.otio", "back")
        assert reimported["name"] == "back" and reimported["frames"] == 15 and reimported["layers"] == 1
        assert svc.get_timeline(session.id, "back").layers[0].source == simple().layers[0].source


def test_version_snapshot_list_restore(sync_svc: Service) -> None:
    session = sync_svc.create_session("versions")
    tl = simple()
    sync_svc.save_timeline(session.id, "main", tl)
    sync_svc.save_document(session.id, "board", {"items": [1]})

    snap = sync_svc.version_snapshot(session.id, "v1", "first cut")
    assert snap["version"] == "v1" and snap["summary"] == "first cut"
    assert sorted(snap["files"]) == ["board.document.json", "main.timeline.json"]
    assert [v["version"] for v in sync_svc.version_list(session.id)] == ["v1"]

    sync_svc.save_timeline(session.id, "main", tl.model_copy(update={"duration_f": tl.duration_f + 5}))
    sync_svc.delete_document(session.id, "board")
    # A stray file in the snapshot folder is ignored by the restore.
    (sync_svc.settings.data_dir / "versions" / session.id / "v1" / "notes.txt").write_text("x")
    assert sync_svc.version_restore(session.id, "v1") == {"version": "v1", "timelines": 1, "documents": 1}
    assert sync_svc.get_timeline(session.id, "main").duration_f == tl.duration_f
    assert sync_svc.get_document(session.id, "board") == {"items": [1]}

    # A stray file in the snapshot folder is ignored, not loaded.
    stray = sync_svc.settings.data_dir / "versions" / session.id / "v1" / "notes.txt"
    stray.write_text("not a versioned object", encoding="utf-8")
    assert sync_svc.version_restore(session.id, "v1") == {"version": "v1", "timelines": 1, "documents": 1}

    with pytest.raises(NotFoundError, match="not found"):
        sync_svc.version_restore(session.id, "missing")
    with pytest.raises(NotFoundError):
        sync_svc.version_list("no-such-session")


def test_bundle_export_collects_assets_and_manifest(sync_svc: Service, media: dict[str, Path], tmp_path: Path) -> None:
    import base64

    session = sync_svc.create_session("bundle")
    sync_svc.import_asset(session.id, "head.png", data_base64=base64.b64encode(media["head"].read_bytes()).decode())
    sync_svc.import_asset(session.id, "clip.mp4", data_base64=base64.b64encode(media["clip"].read_bytes()).decode())

    out = sync_svc.bundle_export(session.id, str(tmp_path / "bundle"), manifest={"note": "cut 1"})
    assert out["files"] == ["clip.mp4", "head.png", "manifest.json"]
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    assert manifest["note"] == "cut 1" and manifest["assets"] == ["clip.mp4", "head.png"]

    subset = sync_svc.bundle_export(session.id, str(tmp_path / "subset"), assets=["head.png"])
    assert subset["files"] == ["head.png", "manifest.json"]

    with pytest.raises(PermissionError, match="VICP_IMPORT_ROOTS"):
        sync_svc.bundle_export(session.id, "/outside/bundle")


def test_artifact_validation(sync_svc: Service) -> None:
    assert "script" in sync_svc.artifact_types()
    assert sync_svc.artifact_validate("script", {"lines": ["a"]}) == {
        "artifact_type": "script",
        "valid": True,
        "errors": [],
    }
    bad = sync_svc.artifact_validate("script", {})
    assert bad["valid"] is False and bad["errors"] == ["missing required key: lines"]
    unknown = sync_svc.artifact_validate("nope", {})
    assert unknown["valid"] is False and unknown["errors"] == ["unknown artifact type: nope"]


def test_analysis_helpers(sync_svc: Service) -> None:
    stats = sync_svc.analysis_transcript_stats("Hello world. Bye now.")
    assert stats["word_count"] == 4 and stats["sentence_count"] == 2
    assert sync_svc.analysis_frame_plan(10.0, 3) == [0.0, 5.0, 10.0]
    assert sync_svc.analysis_frame_plan(0.0, 3) == []


def test_composition_validation(sync_svc: Service) -> None:
    good = sync_svc.composition_validate({"width": 320, "height": 180, "fps": 30, "layers": []})
    assert good == {"ok": True, "issues": []}
    bad = sync_svc.composition_validate({"layers": [{"start": 5, "end": 5}], "audio": [{"gain_db": 9}]})
    assert bad["ok"] is False
    assert [issue["location"] for issue in bad["issues"]] == ["root", "root", "layers[0]", "audio[0]"]


def test_paste_video_helpers(sync_svc: Service) -> None:
    plan = sync_svc.paste_video_plan({"path": "ref.mp4", "look": "noir"}, "topic", 30.0)
    assert plan["look"] == "noir"
    assert plan["target_duration_s"] == 30.0
    assert plan["cost_usd"] == 0.3
    assert isinstance(plan["keeps"], list) and plan["tool_path"]
    assert sync_svc.paste_video_cost(30.0, 0.05) == 1.5
    assert sync_svc.paste_video_cost(0.0, 2.0) == 0.0
