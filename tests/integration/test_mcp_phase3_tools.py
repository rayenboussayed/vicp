"""Phase 3 MCP tool adapters through the SDK's in-memory client.

Core service logic behind these tools is covered elsewhere; these tests pin the
adapter layer itself: every tool is called through ``build_server(svc)`` and the
structured result is asserted by keys/types (exact values only where the
underlying parser/planner is deterministic).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from PIL import Image

import vicp.server.mcp_server as mcp_server
from tests.conftest import b64
from vicp.core.service import Service

pytestmark = pytest.mark.anyio

FILM_HTML = (
    '<meta name="viewport" content="width=640, height=360"><section>'
    '<video id="v" src="clip.mp4#t=1,3" at="0"></video>'
    '<iframe id="t" title="Hello" at="0.5" dur="2"></iframe>'
    "</section>"
)

TEXT_TIMELINE: dict[str, Any] = {
    "width": 64,
    "height": 36,
    "duration_f": 15,
    "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi"}}],
}


async def call(c: Client, tool: str, **args: Any) -> Any:
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


async def call_error_text(c: Client, tool: str, **args: Any) -> str:
    r = await c.call_tool(tool, args)
    assert r.is_error, r.structured_content
    first = r.content[0] if r.content else None
    return str(getattr(first, "text", first))


def unwrap(result: Any) -> Any:
    """List/str-returning tools wrap their payload as ``{"result": ...}``."""
    if isinstance(result, dict) and set(result) == {"result"}:
        return result["result"]
    return result


async def test_film_and_nle_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="film"))["id"]

        parsed = await call(c, "film_parse", html=FILM_HTML)
        assert set(parsed) >= {"width", "height", "tracks", "clips", "duration"}
        assert parsed["width"] == 640 and parsed["height"] == 360
        assert isinstance(parsed["tracks"], int) and isinstance(parsed["clips"], int)
        assert parsed["clips"] >= 2 and isinstance(parsed["duration"], (int, float))

        converted = await call(c, "film_convert", html=FILM_HTML)
        assert converted["width"] == 640 and converted["height"] == 360
        assert [layer["id"] for layer in converted["layers"]] == ["v", "t"]

        # Text-only timeline: timeline_save validates referenced assets, and there are none.
        saved = await call(c, "timeline_save", session_id=sid, name="main", timeline=TEXT_TIMELINE)
        assert saved["frames"] == 15

        exported = unwrap(await call(c, "film_export", session_id=sid, timeline="main"))
        assert isinstance(exported, str) and 'id="t"' in exported and "Hi" in exported

        # vicp[nle] (OpenTimelineIO) is installed in this environment.
        asset = await call(c, "nle_export", session_id=sid, timeline="main")
        assert asset["name"] == "timeline.xml"
        names = {a["name"] for a in unwrap(await call(c, "asset_list", session_id=sid))}
        assert "timeline.xml" in names
        otio_asset = await call(c, "nle_export", session_id=sid, timeline="main", output="edit.otio")
        assert otio_asset["name"] == "edit.otio"
        back = await call(c, "nle_import", session_id=sid, asset="edit.otio", name="back")
        assert back["name"] == "back" and back["frames"] == 15


async def test_profile_qc_and_corpus_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        profiles = unwrap(await call(c, "profile_list"))
        assert profiles and all(set(p) >= {"name", "width", "height", "aspect", "codec"} for p in profiles)
        assert isinstance(profiles[0]["width"], int) and isinstance(profiles[0]["name"], str)

        media_names = unwrap(await call(c, "media_profile_list"))
        assert isinstance(media_names, list) and "tiktok" in media_names
        assert all(isinstance(n, str) for n in media_names)

        profile = await call(c, "media_profile_inspect", name="tiktok")
        assert set(profile) >= {
            "name",
            "width",
            "height",
            "fps",
            "video_codec",
            "audio_codec",
            "crf",
            "caption_format",
            "ffmpeg_output_args",
        }
        assert profile["name"] == "tiktok" and profile["width"] == 1080
        assert "-c:v" in profile["ffmpeg_output_args"]

        unknown = await call_error_text(c, "media_profile_inspect", name="no-such-profile")
        assert "unknown profile" in unknown

        risk = await call(c, "qc_slideshow_risk", repetition=0.9, decorative_visuals=0.2, weak_motion=0.5)
        assert set(risk) == {"score", "level", "dimensions"}
        assert isinstance(risk["score"], float) and 0.0 <= risk["score"] <= 1.0
        assert isinstance(risk["level"], str) and len(risk["dimensions"]) == 6

        gate = await call(c, "qc_precompose_gate", promise_type="source_led", motion_ratio=0.5, has_source=True)
        assert gate == {"ok": True, "blockers": [], "warnings": []}

        bad_gate = await call_error_text(c, "qc_precompose_gate", promise_type="bogus-promise")
        assert "unknown promise_type" in bad_gate

        index_json = json.dumps(
            [
                {
                    "source": "pexels",
                    "url": "https://example.com/rain.mp4",
                    "duration": 1.0,
                    "tags": ["rain", "city"],
                    "embedding": None,
                    "title": "Rain",
                }
            ]
        )
        corpus = await call(c, "corpus_search", query="rain", k=10, index_json=index_json)
        assert len(corpus["hits"]) == 1
        assert corpus["hits"][0]["source"] == "pexels" and "rain" in corpus["hits"][0]["tags"]

        plan = await call(c, "stock_search_plan", query="black holes", media_type="video")
        assert plan["queries"] and all(set(q) >= {"source", "url", "media_type"} for q in plan["queries"])

        gpu = await call(c, "gpu_info")
        assert {"available", "backend", "name", "vram_gb", "runnable_models"} <= set(gpu)
        assert isinstance(gpu["available"], bool) and isinstance(gpu["backend"], str)
        assert isinstance(gpu["vram_gb"], (int, float)) and isinstance(gpu["runnable_models"], list)

        providers = await call(c, "provider_contracts")
        assert providers["providers"] and set(providers["providers"][0]) >= {
            "provider",
            "models",
            "capabilities",
        }


async def test_path_based_media_tools(
    svc: Service, media: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Path-based tools confine to VICP_IMPORT_ROOTS: admit the shared media dir.
    svc.settings.import_roots.append(media["clip"].parent)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        analyzed = await call(c, "reference_analyze", path=str(media["clip"]), topic="ocean")
        assert isinstance(analyzed["facts"], dict) and analyzed["facts"]
        assert analyzed["concepts"] and all("title" in concept for concept in analyzed["concepts"])

        plain = await call(c, "reference_analyze", path=str(media["clip"]))
        assert plain["concepts"] == []

        silence = unwrap(await call(c, "silence_detect", path=str(media["silence"])))
        assert isinstance(silence, list) and silence and silence[0]["start"] == 0.0
        assert silence[0]["end"] > 0.0

        reframe = await call(c, "reframe_plan", src_w=1920, src_h=1080, dst_w=1080, dst_h=1920)
        assert set(reframe) == {"crop_w", "crop_h", "crop_x", "crop_y", "ffmpeg_crop"}
        assert reframe["crop_w"] > 0 and reframe["crop_h"] > 0 and "crop=" in reframe["ffmpeg_crop"]

        up_out = tmp_path / "up.png"
        upscaled = await call(c, "enhance_upscale", path=str(media["head"]), scale=2, output=str(up_out))
        assert upscaled["ok"] is True and up_out.exists()

        bg_out = tmp_path / "bg.png"
        removed = await call(c, "enhance_remove_bg", path=str(media["head"]), output=str(bg_out))
        assert removed["ok"] is True and bg_out.exists()

        face_out = tmp_path / "face.png"
        restored = await call(c, "enhance_restore_face", path=str(media["head"]), output=str(face_out))
        assert restored["ok"] is True and face_out.exists()

        # Weights are model files: confined like every other path input.
        with pytest.raises(PermissionError, match="VICP_IMPORT_ROOTS"):
            mcp_server._confined_weights(svc, "/nope/model.pth")
        seen: dict[str, object] = {}
        monkeypatch.setattr(
            "vicp.core.enhance.upscale",
            lambda p, scale=2, output=None, weights=None: seen.update(w=weights) or {"ok": True},
        )
        await call(c, "enhance_upscale", path=str(media["head"]), weights="https://example.com/m.pth")
        assert seen["w"] == "https://example.com/m.pth"  # a URL is left to the model loader

        hist = await call(c, "color_histogram", path=str(media["head"]), bins=16)
        assert set(hist) == {"bins", "red", "green", "blue"}
        assert len(hist["bins"]) == 16 and len(hist["red"]) == 16

        curve_out = tmp_path / "curved.png"
        curved = await call(
            c,
            "color_apply_curve",
            path=str(media["head"]),
            output=str(curve_out),
            points=[[0.0, 0.0], [1.0, 1.0]],
        )
        assert curved["ok"] is True and curve_out.exists()

        scenes = await call(c, "analysis_scenes", path=str(media["clip"]), threshold=0.3)
        assert set(scenes) == {"count", "scenes"}
        assert isinstance(scenes["count"], int) and isinstance(scenes["scenes"], list)

        audio = await call(c, "analysis_audio", path=str(media["tone"]))
        assert set(audio) >= {"ok", "lufs", "true_peak_db", "clipping", "silence_ratio", "errors"}
        assert audio["ok"] is True and isinstance(audio["errors"], list)

        metrics = await call(c, "analysis_image_metrics", path=str(media["head"]))
        assert metrics["width"] == 64 and metrics["height"] == 48
        assert isinstance(metrics["sharpness"], float) and isinstance(metrics["issues"], list)

        beats = await call(c, "analysis_beats", path=str(media["tone"]))
        assert set(beats) == {"bpm", "beats_s", "confidence"}
        assert isinstance(beats["bpm"], (int, float)) and isinstance(beats["beats_s"], list)


async def test_timeline_and_text_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        summary = await call(c, "timeline_summary", timeline=TEXT_TIMELINE)
        assert summary["duration_f"] == 15 and len(summary["layers"]) == 1
        assert summary["layers"][0]["id"] == "t" and summary["size"] == [64, 36]

        trimmed = await call(c, "timeline_trim", timeline=TEXT_TIMELINE, layer_id="t", start_f=0, end_f=10)
        assert trimmed["layers"][0]["end_f"] == 10 and trimmed["layers"][0]["start_f"] == 0

        pacing = await call(c, "analysis_pacing", shot_durations=[2.0, 3.0, 4.0])
        assert pacing["shots"] == 3 and pacing["total_s"] == 9.0
        assert isinstance(pacing["rhythm"], str) and isinstance(pacing["issues"], list)

        sync = await call(
            c,
            "analysis_subtitle_sync",
            cues=[
                {"start_s": 0.0, "end_s": 1.0, "text": "hello"},
                {"start_s": 0.5, "end_s": 1.5, "text": "overlap"},
            ],
        )
        assert sync["cues"] == 2 and sync["ok"] is False and sync["overlaps"]

        transcript = await call(
            c,
            "transcript_parse",
            text="1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n2\n00:00:04,500 --> 00:00:06,000\nSecond cue\n",
        )
        assert len(transcript["cues"]) == 2 and transcript["cues"][0]["text"] == "Hello world"
        assert transcript["words"] and transcript["words"][0]["w"] == "Hello"


async def test_character_and_avatar_bundles(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        bundle = await call(
            c,
            "character_bundle",
            design={"id": "c1", "name": "Hero", "palette": ["#fff", "#000"]},
            rig={
                "character_id": "c1",
                "parts": [{"name": "root"}, {"name": "arm", "parent": "root"}],
            },
            poses={
                "character_id": "c1",
                "poses": [{"name": "idle"}, {"name": "wave", "rotations": {"arm": 30.0}}],
            },
            actions={
                "character_id": "c1",
                "actions": [
                    {"pose": "idle", "start_f": 0, "end_f": 30},
                    {"pose": "wave", "start_f": 30, "end_f": 60},
                ],
            },
        )
        assert bundle["ok"] is True and bundle["errors"] == []
        assert set(bundle) >= {"design", "rig", "poses", "actions"}

        avatar = await call(
            c,
            "avatar_bundle",
            scenes=[
                {
                    "avatar": {"id": "a1", "provider": "heygen", "voice_id": "v1"},
                    "lip_sync": {
                        "avatar_id": "a1",
                        "audio_asset": "vo.wav",
                        "start_f": 0,
                        "end_f": 90,
                    },
                    "captions": True,
                }
            ],
        )
        assert avatar["ok"] is True and avatar["errors"] == [] and len(avatar["scenes"]) == 1


async def test_session_asset_finish_tools(svc: Service, media: dict[str, Path], tmp_path: Path) -> None:
    # The grading/finishing services return a structured {"ok": False, ...}
    # dict (never raise) when their input cannot be processed; these calls pin
    # that adapter contract with inputs that deterministically take that path
    # (missing LUT, non-audio input, a crop larger than the fixture clip,
    # a fully silent file, and an empty track list).
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="finish"))["id"]

        def asset_of(result: Any) -> str:
            assert result["ok"] is True and result["sha256"]
            return str(result["asset"])

        await call(c, "asset_import", session_id=sid, name="head.png", data_base64=b64(media["head"]))
        await call(c, "asset_import", session_id=sid, name="tone.wav", data_base64=b64(media["tone"]))
        await call(c, "asset_import", session_id=sid, name="clip.mp4", data_base64=b64(media["clip"]))
        await call(c, "asset_import", session_id=sid, name="silence.wav", data_base64=b64(media["silence"]))
        await call(c, "asset_import", session_id=sid, name="words.json", data_base64=b64(media["words"]))
        await call(c, "asset_import", session_id=sid, name="silent.mp4", data_base64=b64(media["silent"]))

        graded = await call(
            c,
            "color_grade",
            session_id=sid,
            asset="clip.mp4",
            lut_path=str(tmp_path / "missing.cube"),
            output="graded.mp4",
        )
        assert graded["ok"] is False and "lut not found" in graded["error"]

        cut_plan = await call(c, "silence_cut", session_id=sid, asset="clip.mp4")
        assert cut_plan["ok"] is True and isinstance(cut_plan["duration_s"], (int, float))
        assert cut_plan["kept_ranges"]

        plan = await call(c, "reframe", session_id=sid, asset="clip.mp4", dst_w=90, dst_h=90)
        assert plan["ok"] is True and plan["ffmpeg_crop"].startswith("crop=90:90")

        enhanced_audio = await call(c, "audio_enhance", session_id=sid, asset="head.png", output="enhanced.wav")
        assert enhanced_audio["ok"] is False and enhanced_audio["returncode"] != 0

        enhanced_image = await call(
            c,
            "enhance_image",
            session_id=sid,
            asset="head.png",
            op="upscale",
            output="svc-up.png",
            scale=2,
        )
        assert enhanced_image["ok"] is True

        # finish_reframe probes the real stream size (uploads have no stored
        # dimensions), so the square plan fits the 160x90 fixture clip.
        reframed = await call(
            c,
            "finish_reframe",
            session_id=sid,
            asset="clip.mp4",
            dst_w=90,
            dst_h=90,
            output="reframed.mp4",
        )
        assert reframed["ok"] is True and reframed["asset"] == "reframed.mp4"

        trimmed = await call(c, "finish_silence_cut", session_id=sid, asset="silence.wav", output="trimmed.mp4")
        assert trimmed["ok"] is False and trimmed["error"] == "no kept ranges"

        mixed = await call(
            c,
            "finish_audio_mix",
            session_id=sid,
            video="clip.mp4",
            tracks=[],
            output="mixed.mp4",
        )
        assert mixed["ok"] is False and mixed["error"] == "no tracks"

        captions = await call(c, "captions_export", session_id=sid, words_asset="words.json", format="srt")
        assert captions["name"] == "words.srt"

        # Same recording aligned with itself: zero offset, high confidence.
        aligned = await call(c, "audio_align", session_id=sid, reference_asset="tone.wav", other_asset="tone.wav")
        drifted = await call(
            c, "audio_align", session_id=sid, reference_asset="tone.wav", other_asset="tone.wav", windows=0.2
        )
        assert len(drifted["windows"]) >= 2
        assert drifted["drift"]["residual_s"] == pytest.approx(0.0, abs=0.01)
        assert aligned["offset_s"] == pytest.approx(0.0, abs=0.001)
        assert aligned["confidence"] > 0.3

        levels = await call(c, "measure_levels", session_id=sid, asset="clip.mp4")
        assert levels["y"][1] is not None and isinstance(levels["has_illegal_samples"], bool)
        legal = await call(c, "legalize", session_id=sid, asset="clip.mp4", output="legal.mp4")
        assert legal["ok"] is True and legal["standard"] == "bt709" and "levels" in legal
        toned = await call(c, "tone_map", session_id=sid, asset="clip.mp4", output="toned.mp4")
        assert toned["ok"] is True and toned["algorithm"] == "hable"
        graded = await call(
            c, "apply_grade", session_id=sid, asset="clip.mp4", output="graded.mp4", contrast=1.1, saturation=0.9
        )
        assert graded["ok"] is True and graded["grade"]["contrast"] == 1.1

        assert (
            asset_of(await call(c, "look_sheet", session_id=sid, asset="clip.mp4", output="sheet.png", cols=2, rows=1))
            == "sheet.png"
        )
        assert (
            asset_of(
                await call(c, "grid_composite", session_id=sid, assets=["clip.mp4", "silent.mp4"], output="grid.png")
            )
            == "grid.png"
        )
        assert (
            asset_of(
                await call(c, "waveform", session_id=sid, asset="clip.mp4", output="wave.mp4", width=320, height=180)
            )
            == "wave.mp4"
        )
        assert (
            asset_of(
                await call(
                    c, "waveform", session_id=sid, asset="clip.mp4", output="spec.png", mode="spectrum", at_s=0.2
                )
            )
            == "spec.png"
        )
        assert (
            asset_of(await call(c, "sphere_view", session_id=sid, asset="clip.mp4", output="sphere.mp4", yaw=20))
            == "sphere.mp4"
        )
        assert (
            asset_of(await call(c, "stabilize", session_id=sid, asset="clip.mp4", output="stable.mp4")) == "stable.mp4"
        )
        assert (
            asset_of(
                await call(
                    c, "speed_ramp", session_id=sid, asset="clip.mp4", output="ramp.mp4", segments=[[0.0, 0.5, 2.0]]
                )
            )
            == "ramp.mp4"
        )
        assert (
            asset_of(await call(c, "loop_clip", session_id=sid, asset="clip.mp4", output="loop.mp4", times=2))
            == "loop.mp4"
        )
        assert (
            asset_of(
                await call(
                    c,
                    "broll",
                    session_id=sid,
                    main_asset="clip.mp4",
                    broll_asset="silent.mp4",
                    windows=[[0.0, 0.3]],
                    output="broll.mp4",
                )
            )
            == "broll.mp4"
        )


async def test_stock_tools(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.stock_fetch import StockHit

    monkeypatch.setattr(
        "vicp.core.service.iter_download_chunks",
        lambda _url, _cap: iter([b"RIFF", b"stock-bytes"]),
    )
    monkeypatch.setattr(
        "vicp.core.stock_fetch.nasa_search",
        lambda _q, _limit=10: [
            StockHit(
                source="nasa",
                title="Earth",
                url="https://example.com/earth.mp4",
                thumb=None,
                license="public domain",
            )
        ],
    )
    monkeypatch.setattr(
        "vicp.core.stock_fetch.wikimedia_search",
        lambda _q, _limit=10: [
            StockHit(
                source="wikimedia",
                title="Ocean",
                url="https://example.com/ocean.mp4",
                thumb="https://example.com/ocean.jpg",
                license="CC BY",
            )
        ],
    )

    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="stock"))["id"]

        # No network: the download iterator and both live searches are stubbed above.
        asset = await call(
            c,
            "stock_download",
            session_id=sid,
            url="https://example.com/a.wav",
            name="downloaded.wav",
        )
        assert asset["name"] == "downloaded.wav"

        live = await call(c, "stock_search_live", query="earth", limit=5)
        assert {h["source"] for h in live["hits"]} == {"nasa", "wikimedia"}
        assert all(set(h) >= {"source", "title", "url", "thumb", "license"} for h in live["hits"])


async def test_stt_and_blender_tools_fail_cleanly_without_engines(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # STT: never download a faster-whisper model here. Stub transcribe to fail
    # (the unit MCP test stubs it to succeed) and assert the clean job failure.
    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("stubbed: model unavailable in tests")

    monkeypatch.setattr("vicp.core.service.speech.transcribe", unavailable)

    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="speech"))["id"]
        await call(c, "asset_import", session_id=sid, name="tone.wav", data_base64=b64(media["tone"]))

        stt = await c.call_tool("stt", {"session_id": sid, "asset": "tone.wav", "wait_s": 60})
        if stt.is_error:
            assert "stubbed" in str(getattr(stt.content[0], "text", stt.content[0]))  # type: ignore[index]
        else:
            job = stt.structured_content or {}
            assert job.get("status") == "failed", job
            assert "stubbed" in json.dumps(job).lower()

        # Blender: with the bpy wheel present this renders; without it the job
        # fails cleanly (or the tool errors). Either is a clean adapter result.
        scene = {"width": 32, "height": 18, "frames": 1, "samples": 1, "objects": [{"name": "c", "type": "cube"}]}
        blender = await c.call_tool(
            "blender_render",
            {"session_id": sid, "scene": scene, "output": "cube.png", "wait_s": 120},
        )
        if blender.is_error:
            assert blender.content and getattr(blender.content[0], "text", "")
        else:
            job = blender.structured_content or {}
            assert job.get("status") in {"done", "failed"}, job


async def test_text_segment_tool(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call(c, "text_segment", text="Dr. Smith paid $5.50. He left.", language="en")
        sentences = result["result"] if isinstance(result, dict) and "result" in result else result
        assert list(sentences) == ["Dr. Smith paid $5.50.", "He left."]
        german = await call(c, "text_segment", text="Guten Morgen. Wie geht es?", language="de")
        german_list = german["result"] if isinstance(german, dict) and "result" in german else german
        assert list(german_list) == ["Guten Morgen.", "Wie geht es?"]


async def test_ffmpeg_tools(svc: Service, media: dict[str, Path], tmp_path: Path) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="ffmpeg-tools"))["id"]
        await call(c, "asset_import", session_id=sid, name="clip.mp4", data_base64=b64(media["clip"]))
        await call(c, "asset_import", session_id=sid, name="silent.mp4", data_base64=b64(media["silent"]))
        await call(c, "asset_import", session_id=sid, name="head.png", data_base64=b64(media["head"]))

        def asset_of(result: Any) -> str:
            assert result["ok"] is True and result["sha256"]
            return str(result["asset"])

        # No suffix on the first output exercises the default-extension branch.
        assert (
            asset_of(await call(c, "ffmpeg_cut", session_id=sid, asset="clip.mp4", ranges=[[0.0, 0.5]], output="cut"))
            == "cut.mp4"
        )
        assert (
            asset_of(
                await call(c, "ffmpeg_concat", session_id=sid, assets=["clip.mp4", "clip.mp4"], output="joined.mp4")
            )
            == "joined.mp4"
        )
        detected = await call(c, "ffmpeg_cropdetect", session_id=sid, asset="clip.mp4")
        assert detected["width"] == 160 and detected["ffmpeg_crop"].startswith("crop=")
        assert (
            asset_of(await call(c, "ffmpeg_deinterlace", session_id=sid, asset="clip.mp4", output="de.mp4")) == "de.mp4"
        )
        assert asset_of(await call(c, "ffmpeg_denoise", session_id=sid, asset="clip.mp4", output="dn.mp4")) == "dn.mp4"
        assert (
            asset_of(
                await call(
                    c,
                    "ffmpeg_redact",
                    session_id=sid,
                    asset="clip.mp4",
                    output="red.mp4",
                    x=10,
                    y=10,
                    width=40,
                    height=30,
                )
            )
            == "red.mp4"
        )
        assert (
            asset_of(await call(c, "ffmpeg_straighten", session_id=sid, asset="clip.mp4", output="st.mp4", degrees=2.0))
            == "st.mp4"
        )
        assert (
            asset_of(await call(c, "ffmpeg_reverse", session_id=sid, asset="clip.mp4", output="rev.mp4")) == "rev.mp4"
        )
        assert (
            asset_of(await call(c, "ffmpeg_pad", session_id=sid, asset="clip.mp4", output="pad.mp4", start_s=0.25))
            == "pad.mp4"
        )
        assert (
            asset_of(
                await call(
                    c, "ffmpeg_freeze", session_id=sid, asset="clip.mp4", output="frz.mp4", hold_s=0.25, mode="extend"
                )
            )
            == "frz.mp4"
        )

        checked = await call(c, "delivery_check", session_id=sid, asset="clip.mp4", platform="custom")
        assert checked["platform"] == "custom" and isinstance(checked["rows"], list)
        assert (
            asset_of(
                await call(
                    c,
                    "ffmpeg_export",
                    session_id=sid,
                    asset="clip.mp4",
                    output="export.mp4",
                    preset="x",
                    normalize=False,
                )
            )
            == "export.mp4"
        )
        assert (
            asset_of(await call(c, "ffmpeg_proxy", session_id=sid, asset="clip.mp4", output="proxy.mp4", width=80))
            == "proxy.mp4"
        )
        assert (
            asset_of(
                await call(
                    c,
                    "background_clip",
                    session_id=sid,
                    output="bg.mp4",
                    duration_s=0.4,
                    width=64,
                    height=36,
                    gradient=["0x102030", "0x405060"],
                    angle_deg=30,
                )
            )
            == "bg.mp4"
        )
        assert (
            asset_of(
                await call(
                    c,
                    "still_clip",
                    session_id=sid,
                    asset="head.png",
                    output="still.mp4",
                    duration_s=0.4,
                    width=64,
                    height=48,
                )
            )
            == "still.mp4"
        )
        frames = tmp_path / "frames"
        frames.mkdir()
        for index in range(1, 4):
            Image.new("RGB", (48, 27), (index * 30, 0, 0)).save(frames / f"f_{index:03d}.png")
        assert (
            asset_of(
                await call(
                    c,
                    "sequence_clip",
                    session_id=sid,
                    frames_dir=str(frames),
                    pattern="f_*.png",
                    output="seq.mp4",
                    fps=10,
                )
            )
            == "seq.mp4"
        )
        tagged = await call(
            c,
            "metadata_write",
            session_id=sid,
            asset="clip.mp4",
            output="tagged.mp4",
            chapters_text="0:00 Intro\n0:00:01.000 Body\n",
            tags={"title": "E2E"},
        )
        assert tagged["ok"] is True and tagged["chapters_written"] == 2

        names = {a["name"] for a in unwrap(await call(c, "asset_list", session_id=sid))}
        # Assets this test creates (the colour/delivery ones are asserted in
        # test_session_asset_finish_tools, which owns its own session).
        assert {
            "cut.mp4",
            "joined.mp4",
            "de.mp4",
            "dn.mp4",
            "red.mp4",
            "st.mp4",
            "rev.mp4",
            "pad.mp4",
            "frz.mp4",
            "export.mp4",
            "proxy.mp4",
            "bg.mp4",
            "still.mp4",
            "seq.mp4",
            "tagged.mp4",
        } <= names


async def test_doctor_report_and_multicam_tools(svc: Service, media: dict[str, Path]) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="doctor"))["id"]
        report = await call(c, "doctor")
        assert report["ok"] is True and "filters" in report and "extras" in report
        await call(c, "asset_import", session_id=sid, name="clip.mp4", data_base64=b64(media["clip"]))
        synced = unwrap(await call(c, "multicam_sync", session_id=sid, assets=["clip.mp4", "clip.mp4"]))
        assert [row["camera"] for row in synced] == [0, 1]
        drifted = unwrap(await call(c, "multicam_sync", session_id=sid, assets=["clip.mp4", "clip.mp4"], windows=0.2))
        assert all(abs(row["drift_slope"]) < 1e-3 for row in drifted)
        cut = await call(
            c,
            "multicam_cut",
            session_id=sid,
            cameras=["clip.mp4", "clip.mp4"],
            offsets=[0.0, 0.0],
            switch_list=[[0.0, 0.5, 0], [0.5, 1.0, 1]],
            output="multi.mp4",
            drifts=[0.0, 0.0],
        )
        assert cut["ok"] is True
        html = await call(c, "review_report", session_id=sid, asset="clip.mp4", output="report.html", platform="custom")
        assert html["ok"] is True and html["asset"] == "report.html"
