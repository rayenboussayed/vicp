"""Every MCP tool through the SDK's in-memory client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server.mcpserver import Image

import vicp.server.mcp_server as mcp_server
from tests.conftest import b64
from vicp.core.schemas import Timeline
from vicp.core.service import Service

pytestmark = pytest.mark.anyio


async def call(c: Client, tool: str, **args: Any) -> Any:
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


async def test_tools_end_to_end(svc: Service, media: dict[str, Path]) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert len(names) == 163
        assert {"render", "tts", "function_run", "catalog_get", "film_parse", "profile_list", "corpus_search"} <= names
        assert {"film_convert", "film_export", "nle_export", "text_segment"} <= names
        assert {
            "ffmpeg_cut",
            "ffmpeg_concat",
            "ffmpeg_cropdetect",
            "ffmpeg_deinterlace",
            "ffmpeg_denoise",
            "ffmpeg_redact",
            "ffmpeg_straighten",
            "ffmpeg_reverse",
            "ffmpeg_pad",
            "ffmpeg_freeze",
            "delivery_check",
            "ffmpeg_export",
            "ffmpeg_proxy",
            "background_clip",
            "still_clip",
            "sequence_clip",
            "metadata_write",
        } <= names
        sid = (await call(c, "session_create", title="demo"))["id"]
        assert (await call(c, "session_list"))["result"][0]["id"] == sid
        await call(c, "asset_import", session_id=sid, name="head.png", data_base64=b64(media["head"]))
        await call(c, "asset_import", session_id=sid, name="tone.wav", data_base64=b64(media["tone"]))
        assert len((await call(c, "asset_list", session_id=sid))["result"]) == 2
        assert "pop" in (await call(c, "catalog_get", section="motions"))["motions"]
        assert set(await call(c, "catalog_get")) >= {"effects", "sfx", "style"}
        tl = {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "h", "start_f": 0, "end_f": 15, "source": {"kind": "image", "asset": "head.png"}}],
        }
        assert (await call(c, "timeline_save", session_id=sid, name="main", timeline=tl))["frames"] == 15
        assert (await call(c, "timeline_get", session_id=sid, name="main"))["duration_f"] == 15
        preview = await call(c, "preview_frame", session_id=sid, timeline="main", frame=3)
        assert preview[0].mime_type == "image/png"
        assert (await call(c, "still_save", session_id=sid, timeline="main", frame=0))["name"] == "still.png"
        job = await call(c, "render", session_id=sid, timeline="main", wait_s=120)
        assert job["status"] == "done", job
        assert (await call(c, "job_status", job_id=job["id"]))["status"] == "done"
        assert (await call(c, "job_cancel", job_id=job["id"]))["status"] == "done"
        queued = await call(c, "render", session_id=sid, timeline="main", output="second", wait_s=0)
        assert (await call(c, "job_status", job_id=queued["id"], wait_s=120))["status"] == "done"
        assert (await call(c, "sfx", session_id=sid, name="pop"))["status"] == "done"
        fx = await call(c, "audio_effects", session_id=sid, asset="tone.wav", effects=[{"name": "reverse"}])
        assert fx["result"]["asset"] == "processed.wav"
        frame = await call(c, "inspect_frame", session_id=sid, asset="render.mp4", t=0.1)
        assert frame[0].mime_type == "image/png"
        assert (await call(c, "contact_sheet", session_id=sid, asset="render.mp4"))[0].type == "image"
        assert "gates" in await call(c, "quality_check", session_id=sid, asset="render.mp4")
        info = await call(c, "session_info", session_id=sid)
        assert info["timelines"] == ["main"] and len(info["actions"]) >= 10
        assert "queues" in await call(c, "server_status")
        fn = await call(
            c,
            "function_create",
            name="triple_it",
            kind="data",
            description="Triples a number",
            source="def run(p):\n    return p['x'] * 3\n",
        )
        assert fn["sha256"]
        assert (await call(c, "function_list"))["result"][0]["name"] == "triple_it"
        assert "return" in (await call(c, "function_get", name="triple_it"))["source"]
        assert (await call(c, "function_run", session_id=sid, name="triple_it", params={"x": 2}))["result"] == {
            "result": 6
        }
        assert (await call(c, "function_delete", name="triple_it")) == {"deleted": "triple_it"}
        prompt = await c.get_prompt("explainer_video", {"topic": "octopus hearts"})
        assert "octopus hearts" in prompt.messages[0].content.text  # type: ignore[union-attr]

        facts = await call(c, "source_media_probe", session_id=sid, asset="tone.wav")
        assert facts["ok"] and facts["audio"]["codec"]
        notes = (await call(c, "source_media_implications", facts=facts))["result"]
        assert "no video stream; treat as audio-only" in notes

        contracts = (
            await call(
                c,
                "contract_check",
                tools=[{"name": "t", "has_execute": True, "input_schema": {}, "output_schema": {}}],
            )
        )["result"]
        assert contracts[0]["ok"] is True
        sim = await call(c, "backlot_simulate", project="demo", stages=["script"])
        assert sim["stages"][0]["name"] == "script" and sim["total_cost_usd"] == 0.05
        engines = (await call(c, "avatar_engines"))["result"]
        assert engines[0]["name"] == "lipsync-2d" and engines[0]["available"] is True
        head = await call(
            c,
            "avatar_render",
            session_id=sid,
            image_asset="head.png",
            audio_asset="tone.wav",
            fps=12,
            width=64,
            height=36,
        )
        assert head["asset"] == "head-talking.mp4" and head["frames"] >= 12
        rem = await call(
            c, "remotion_import", session_id=sid, composition={"fps": 24, "durationInFrames": 48, "sequences": []}
        )
        assert rem["frames"] == 48
        sim = await call(
            c, "scene3d_simulate", scene={"objects": [{"shape": {"kind": "sphere3d"}, "physics": {"collide": True}}]}
        )
        assert len(sim["bodies"]) == 1 and sim["impacts"] == []
        await call(c, "override_set", session_id=sid, clip_id="v", overrides={"x": 0.25})
        assert (await call(c, "override_list", session_id=sid))["v"]["x"] == 0.25
        await call(c, "override_remove", session_id=sid, clip_id="v")
        assert not await call(c, "override_list", session_id=sid)

        assert "script" in (await call(c, "artifact_types"))["result"]
        assert (await call(c, "artifact_validate", artifact_type="script", data={"lines": []}))["valid"] is True
        assert (await call(c, "analysis_transcript_stats", text="One two three."))["word_count"] == 3
        assert (await call(c, "analysis_frame_plan", duration=10.0, n=3))["result"] == [0.0, 5.0, 10.0]
        comp = await call(c, "composition_validate", composition={"width": 16, "height": 9, "layers": []})
        assert comp["ok"] is True
        pv = await call(c, "paste_video_plan", ref_analysis={"path": "ref.mp4"}, topic="t", target_duration_s=10.0)
        assert pv["cost_usd"] == 0.1 and pv["target_duration_s"] == 10.0
        assert (await call(c, "paste_video_cost", target_duration_s=10.0, provider_cost_per_s=0.02))["result"] == 0.2
        gate = await call(c, "storyboard_gate_append", session_id=sid, scene_id="s1", takes=["take1"])
        assert gate["status"] == "pending" and gate["takes"] == ["take1"]
        approved = await call(c, "storyboard_gate_approve", session_id=sid, scene_id="s1", by="alice")
        assert approved["status"] == "approved"
        assert (await call(c, "storyboard_gate_reject", session_id=sid, scene_id="s1", reason="dark"))[
            "rejected_reason"
        ] == "dark"
        assert [g["scene_id"] for g in (await call(c, "storyboard_gate_list", session_id=sid))["result"]] == ["s1"]
        assert (await call(c, "storyboard_gate_delete", session_id=sid, scene_id="s1"))["result"] is True
        ev = await call(c, "event_emit", session_id=sid, kind="render_started", payload={"job": "j1"})
        assert ev["kind"] == "render_started" and ev["payload"] == {"job": "j1"}
        assert [e["kind"] for e in (await call(c, "event_list", session_id=sid))["result"]] == ["render_started"]
        brief = await call(c, "video_analysis_brief", session_id=sid, asset="tone.wav")
        assert brief["facts"] and brief["path"].endswith(".wav")


async def test_speech_blender_and_captions_tools(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import shutil

    if importlib.util.find_spec("bpy") is None and shutil.which("blender") is None:
        pytest.skip("needs bpy wheel or Blender binary (vicp[blender])")

    def synthesize(*_a: Any, out: Path, **_k: Any) -> dict[str, Any]:
        out.write_bytes(media["tone"].read_bytes())
        return {"model": "m", "device": "cpu"}

    monkeypatch.setattr("vicp.core.service.speech.synthesize", synthesize)
    monkeypatch.setattr(
        "vicp.core.service.speech.transcribe", lambda *a, **k: {"words": [{"w": "hi", "start": 0.0, "end": 0.4}]}
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create"))["id"]
        assert (await call(c, "tts", session_id=sid, text="hello"))["status"] == "done"
        assert (await call(c, "stt", session_id=sid, asset="voice.wav"))["result"]["asset"] == "words.json"
        sub = await call(c, "captions_export", session_id=sid, words_asset="words.json", format="srt")
        assert sub["name"] == "words.srt"
        scene = {"width": 32, "height": 18, "frames": 1, "samples": 1, "objects": [{"name": "c", "type": "cube"}]}
        assert (await call(c, "blender_render", session_id=sid, scene=scene, output="cube.png", wait_s=120))[
            "status"
        ] == "done"


async def test_plugin_list_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        report = await call(c, "plugin_list")
        assert report["plugins"] == [] and report["errors"] == []


async def test_audio_analyze_tool(svc: Service, media: dict[str, Path]) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="audio"))["id"]
        await call(c, "asset_import", session_id=sid, name="tone.wav", data_base64=b64(media["tone"]))
        r = await call(c, "audio_analyze", session_id=sid, asset="tone.wav", kind="mel", n_mels=8)
        assert r["n_mels"] == 8
        r = await call(c, "audio_analyze", session_id=sid, asset="tone.wav", kind="mfcc", n_mfcc=5)
        assert r["n_mfcc"] == 5
        r = await call(c, "audio_analyze", session_id=sid, asset="tone.wav", kind="segments", n_segments=3)
        assert r["n_segments"] >= 1
        r = await call(c, "audio_analyze", session_id=sid, asset="tone.wav", kind="tempo")
        assert "tempo_bpm" in r
        assert (await call(c, "audio_analyze", session_id=sid, asset="tone.wav", kind="summary"))["chroma"]["dominant"]


async def test_math_render_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="math"))["id"]
        r = await call(c, "math_render", session_id=sid, expression="x^2", output="eq.png")
        assert r["name"] == "eq.png"


async def test_duration_tools(svc: Service, media: dict[str, Path], tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"  # probe paths must live under the import roots (tmp_path)
    clip.write_bytes(media["clip"].read_bytes())
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        probed = await call(c, "media_probe", path=str(clip))
        assert probed["duration_f"] >= 1
        sid = (await call(c, "session_create", title="dur"))["id"]
        await call(c, "shot_recipe_apply", session_id=sid, recipe_id="crash-zoom-punch", name="shot")
        fitted = await call(c, "timeline_fit", session_id=sid, name="shot")
        assert fitted["duration_f"] >= fitted["old_duration_f"]


async def test_blender_bridge_action_tools(svc: Service, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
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
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        assert (await call(c, "blender_bridge_objects"))["result"] == ["Cube"]
        assert await call(c, "blender_bridge_execute", code="print(1)") == {"code": "print(1)"}
        shot = tmp_path / "x.png"  # snapshot paths are confined to the import roots
        assert await call(c, "blender_bridge_snapshot", path=str(shot)) == {"path": str(shot)}


async def test_document_tools(svc: Service, tmp_path: Path) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="docs"))["id"]
        assert (await call(c, "document_list", session_id=sid))["result"] == []
        saved = await call(c, "document_save", session_id=sid, name="canvas", body={"items": [1, 2]})
        assert saved["name"] == "canvas"
        assert (await call(c, "document_list", session_id=sid))["result"] == ["canvas"]
        assert await call(c, "document_get", session_id=sid, name="canvas") == {"items": [1, 2]}
        deleted = await call(c, "document_delete", session_id=sid, name="canvas")
        assert deleted == {"name": "canvas", "deleted": True}
        again = await call(c, "document_delete", session_id=sid, name="canvas")
        assert again["deleted"] is False  # a mistyped name is not reported as success
        snap = await call(c, "version_snapshot", session_id=sid, version="v1", summary="docs")
        assert snap["version"] == "v1"
        assert [v["version"] for v in (await call(c, "version_list", session_id=sid))["result"]] == ["v1"]
        assert await call(c, "version_restore", session_id=sid, version="v1") == {
            "version": "v1",
            "timelines": 0,
            "documents": 0,
        }
        bundle = await call(c, "bundle_export", session_id=sid, output=str(tmp_path / "bundle"))
        assert bundle["files"] == ["manifest.json"]
        assert (await call(c, "document_list", session_id=sid))["result"] == []


async def test_font_install_tool(svc: Service, tmp_path: Path) -> None:
    from vicp.core.media.text import find_font

    copied = tmp_path / "custom.ttf"
    copied.write_bytes(Path(find_font("A")).read_bytes())
    sid = svc.create_session("fonts").id
    svc.import_asset(sid, "custom.ttf", path=str(copied))
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        out = await call(c, "font_install", session_id=sid, name="custom.ttf")
        assert Path(out["path"]).is_file()


async def test_decision_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="decisions"))["id"]
        assert (await call(c, "decision_list", session_id=sid))["result"] == []
        recorded = await call(
            c, "decision_record", session_id=sid, stage="script", choice="hook", confidence=0.8, reasoning="shorter"
        )
        assert recorded["stage"] == "script" and recorded["reasoning"] == "shorter"
        await call(c, "decision_record", session_id=sid, stage="render", choice="x264")
        assert len((await call(c, "decision_list", session_id=sid))["result"]) == 2
        assert [d["stage"] for d in (await call(c, "decision_list", session_id=sid, stage="script"))["result"]] == [
            "script"
        ]


async def test_shot_sequence_apply_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="sequence"))["id"]
        out = await call(c, "shot_sequence_apply", session_id=sid, name="promo", total_frames=120)
        assert out["shots"] == 4 and out["end_f"] == 120
        explainer = await call(c, "shot_sequence_apply", session_id=sid, name="explainer", arc="explainer")
        assert explainer["shots"] == 5


async def test_scene_apply_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="scene"))["id"]
        out = await call(
            c,
            "scene_apply",
            session_id=sid,
            name="scene",
            script={"tracks": {"t": {"source": {"kind": "text", "text": "Hi"}}}, "steps": [{"wait": 5}]},
        )
        assert out["end_f"] == 5 and out["sections"] == []


async def test_shot_recipe_apply_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="recipe"))["id"]
        out = await call(c, "shot_recipe_apply", session_id=sid, recipe_id="crash-zoom-punch", name="shot")
        assert out["recipe"] == "crash-zoom-punch"


async def test_blender_bridge_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        r = await call(c, "blender_bridge_probe", host="127.0.0.1", port=1)
        assert r == {"available": False}


async def test_shot_recipes_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        items = (await call(c, "shot_recipe_list", category="camera"))["result"]
        assert isinstance(items, list) and len(items) > 0
        one = (await call(c, "shot_recipe_get", recipe_id=items[0]["id"]))["result"]
        assert one is not None and one["id"] == items[0]["id"]
        missing = (await call(c, "shot_recipe_get", recipe_id="nope-nope"))["result"]
        assert missing is None


async def test_batch_process_tool(svc: Service, media: dict[str, Path]) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="batch"))["id"]
        await call(c, "asset_import", session_id=sid, name="clip.mp4", data_base64=b64(media["clip"]))
        recipe = {"glob": "*.mp4", "steps": [{"tool": "cut_ranges", "args": {"ranges": [[0.0, 0.1]]}}]}
        plan = await call(c, "batch_process", session_id=sid, recipe=recipe, dry_run=True)
        assert plan["dry_run"] is True and plan["pending"] == 1
        result = await call(c, "batch_process", session_id=sid, recipe=recipe, wait_s=120)
        assert result["job"]["status"] == "done" and result["job"]["result"]["done"] == 1


async def test_graphics_template_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="gfx"))["id"]
        timeline = Timeline.model_validate(
            {
                "width": 64,
                "height": 36,
                "duration_f": 15,
                "layers": [{"id": "bg", "start_f": 0, "end_f": 15, "source": {"kind": "color", "color": "#000000"}}],
            }
        )
        await call(c, "timeline_save", session_id=sid, name="main", timeline=timeline)
        result = await call(
            c,
            "graphics_template",
            session_id=sid,
            timeline="main",
            template="title",
            start_f=0,
            end_f=10,
            title="Hello",
        )
        assert result["template"] == "title"
        stored = svc.get_timeline(sid, "main")
        assert set(result["layer_ids"]) <= {layer.id for layer in stored.layers}


async def test_contract_describes_the_tool_surface(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        full = await call(c, "contract")
        names = {entry["name"] for entry in full["tools"]}
        assert full["contract_version"] == "1.0" and full["tool_count"] == len(names) == 163
        assert {"contract", "render", "catalog_get"} <= names
        render = next(entry for entry in full["tools"] if entry["name"] == "render")
        assert render["input_schema"]["type"] == "object" and "session_id" in render["input_schema"]["properties"]
        only = (await c.call_tool("contract", {"tool": "render"})).structured_content
        assert only is not None and only["tool_count"] == 1 and only["tools"] == [render]
        missing = (await c.call_tool("contract", {"tool": "no-such-tool"})).structured_content
        assert missing is not None and missing["tools"] == []


async def test_errors_and_the_off_switch(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        bad = await c.call_tool("session_info", {"session_id": "00000000-0000-0000-0000-000000000000"})
        assert bad.is_error and "NotFoundError" in bad.content[0].text  # type: ignore[union-attr]
        actions = svc.store.list_actions("x")
        assert actions == []
        await svc.update_runtime({"mcp_enabled": False})
        off = await c.call_tool("session_list", {})
        assert off.is_error and "switched off" in off.content[0].text  # type: ignore[union-attr]


def test_result_summaries() -> None:
    assert mcp_server._jsonable(Image(data=b"x", format="png")) == {"image": "png"}
    assert mcp_server._jsonable("x" * 3000).endswith("(3000 chars)")
    assert mcp_server._jsonable({"a": [1, "b"]}) == {"a": [1, "b"]}
    assert mcp_server._summary({"a": "y" * 1999}) == {"a": "y" * 1999}
    assert mcp_server._summary(["y" * 1900] * 20)["truncated"] is True
