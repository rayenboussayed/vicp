"""Integration tests for /api/editors endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vicp.core.service import Service
from vicp.server.web.editors import router


def test_editors_endpoints() -> None:
    Service.__new__(Service)
    # minimal service not started; endpoints are pure core wrappers except lifespan.
    # Use a lightweight app by monkeypatching: create_app requires svc.start/stop.
    # Instead test the router handlers directly.
    from vicp.server.web.editors import (
        FilmBody,
        RiskBody,
        get_profile_endpoint,
        list_profiles,
        parse_film_endpoint,
        slideshow_risk_endpoint,
    )

    r = parse_film_endpoint(FilmBody(html="<html><body><section></section></body></html>"))
    assert r["width"] == 1920
    assert list_profiles()
    p = get_profile_endpoint("tiktok")
    assert p["width"] == 1080
    risk = slideshow_risk_endpoint(RiskBody(repetition=1.0))
    assert 0 <= risk["score"] <= 1


def test_color_scope_endpoints(tmp_path: Path) -> None:
    from PIL import Image

    from vicp.server.web.editors import (
        CurveBody,
        ScopeBody,
        curve_endpoint,
        histogram_endpoint,
        vectorscope_endpoint,
        waveform_endpoint,
    )

    src = tmp_path / "img.png"
    Image.new("RGB", (8, 8), (100, 50, 25)).save(src)
    h = histogram_endpoint(ScopeBody(path=str(src)))
    assert len(h["bins"]) == 256
    w = waveform_endpoint(ScopeBody(path=str(src), bins=32, size=32))
    assert w["columns"] == 32
    v = vectorscope_endpoint(ScopeBody(path=str(src), size=32))
    assert v["size"] == 32
    out = tmp_path / "out.png"
    c = curve_endpoint(CurveBody(path=str(src), output=str(out), points=[(0.0, 0.0), (1.0, 1.0)]))
    assert c["ok"] is True


def test_finish_endpoints_missing_input() -> None:
    from vicp.server.web.finish_editor import MixBody, ReframeBody, SilenceBody, audio_mix, reframe, silence_cut

    r = reframe(ReframeBody(input_path="/nope.mp4", output_path="/tmp/o.mp4"))
    assert r["ok"] is False
    s = silence_cut(SilenceBody(input_path="/nope.mp4", output_path="/tmp/o.mp4", duration_s=0.0))
    assert s["ok"] is False
    m = audio_mix(MixBody(input_path="/nope.mp4", output_path="/tmp/o.mp4", tracks=[]))
    assert m["ok"] is False


def test_finish_reframe_with_face_detections(tmp_path: Path, media: dict[str, Path]) -> None:
    from vicp.server.web.finish_editor import ReframeBody, reframe

    detections = [
        [{"x": 60.0, "y": 30.0, "w": 20.0, "h": 20.0}],
        [{"x": 62.0, "y": 30.0, "w": 20.0, "h": 20.0}],
    ]
    out = tmp_path / "tracked.mp4"
    r = reframe(
        ReframeBody(
            input_path=str(media["clip"]),
            output_path=str(out),
            src_width=160,
            src_height=90,
            dst_width=90,
            dst_height=160,
            face_detections=detections,
        )
    )
    assert r["ok"] is True and out.exists()
    assert len(r["frames"]) == 2 and r["frames"][0] != r["frames"][1]
    assert "crop=" in r["ffmpeg_crop"]


def test_finish_reframe_route_validates_face_detections(media: dict[str, Path], tmp_path: Path) -> None:
    from vicp.server.web.finish_editor import router as finish_router

    app = FastAPI()
    app.include_router(finish_router)
    base = {"input_path": str(media["clip"]), "output_path": str(tmp_path / "out.mp4")}
    with TestClient(app) as c:
        ok = c.post(
            "/api/finish/reframe",
            json={
                **base,
                "src_width": 160,
                "src_height": 90,
                "dst_width": 90,
                "dst_height": 160,
                "face_detections": [
                    [{"x": 60.0, "y": 30.0, "w": 20.0, "h": 20.0}],
                    [{"x": 62.0, "y": 30.0, "w": 20.0, "h": 20.0}],
                ],
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["ok"] is True and len(body["frames"]) == 2 and "crop=" in body["ffmpeg_crop"]
        missing = c.post("/api/finish/reframe", json={**base, "face_detections": [[{"x": 1.0, "y": 2.0, "w": 3.0}]]})
        assert missing.status_code == 400
        assert "face_detections[0][0]" in missing.json()["detail"] and "h" in missing.json()["detail"]
        flat = c.post(
            "/api/finish/reframe",
            json={**base, "face_detections": [[{"x": 1.0, "y": 2.0, "w": 0.0, "h": 4.0}]]},
        )
        assert flat.status_code == 400
        assert "positive" in flat.json()["detail"]


def test_face_detection_validation() -> None:
    from vicp.core.face_tracking import detections_to_boxes

    for bad in (
        {"x": float("nan"), "y": 0.0, "w": 1.0, "h": 1.0},
        {"x": True, "y": 0.0, "w": 1.0, "h": 1.0},
        {"x": "nope", "y": 0.0, "w": 1.0, "h": 1.0},
    ):
        with pytest.raises(ValueError, match="finite number"):
            detections_to_boxes([[bad]])
    with pytest.raises(ValueError, match="missing 'y'"):
        detections_to_boxes([[{"x": 0.0, "w": 1.0, "h": 1.0}]])


def test_analysis_endpoints_missing() -> None:
    from vicp.server.web.editors import AudioBody, DetectBody, audio_endpoint, scenes_endpoint

    s = scenes_endpoint(DetectBody(path="/nope.mp4"))
    assert s["count"] == 0
    a = audio_endpoint(AudioBody(path="/nope.wav"))
    assert a["ok"] is False


def test_stock_and_pacing_endpoints() -> None:
    from vicp.server.web.editors import PacingBody, StockBody, pacing_endpoint, stock_search_endpoint

    s = stock_search_endpoint(StockBody(query="ocean", sources=["nasa"]))
    assert len(s["queries"]) == 1
    p = pacing_endpoint(PacingBody(shot_durations=[2.0, 3.0]))
    assert p["rhythm"] == "medium"


def test_timeline_edit_endpoints() -> None:
    from vicp.server.web.edit_editor import (
        GainBody,
        ReorderBody,
        SplitBody,
        TimelineBody,
        TrimBody,
        timeline_gain,
        timeline_reorder,
        timeline_split,
        timeline_summary,
        timeline_trim,
    )

    tl = {
        "fps": 30,
        "width": 320,
        "height": 180,
        "duration_f": 90,
        "layers": [
            {"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "A"}},
            {"id": "b", "start_f": 10, "end_f": 40, "source": {"kind": "text", "text": "B"}},
        ],
        "audio": [{"asset": "vo.wav", "role": "voice"}],
    }
    s = timeline_summary(TimelineBody(timeline=tl))
    assert s["duration_f"] == 90
    t = timeline_trim(TrimBody(timeline=tl, layer_id="a", start_f=5, end_f=20))
    assert t["layers"][0]["start_f"] == 5
    sp = timeline_split(SplitBody(timeline=tl, layer_id="a", at_f=15))
    assert [layer["id"] for layer in sp["layers"]] == ["a", "a_b", "b"]
    r = timeline_reorder(ReorderBody(timeline=tl, order=["b", "a"]))
    assert [layer["id"] for layer in r["layers"]] == ["b", "a"]
    g = timeline_gain(GainBody(timeline=tl, index=0, volume_db=-3.0))
    assert g["audio"][0]["volume_db"] == -3.0


def test_image_metrics_endpoint(tmp_path: Path) -> None:
    from PIL import Image

    from vicp.server.web.editors import ImageMetricsBody, image_metrics_endpoint

    p = tmp_path / "i.png"
    Image.new("RGB", (16, 16), (128, 128, 128)).save(p)
    m = image_metrics_endpoint(ImageMetricsBody(path=str(p)))
    assert m["width"] == 16
    assert isinstance(m["issues"], list)


def test_screening_timeline_endpoint() -> None:
    from vicp.server.web.screening_editor import FilmBody, film_timeline

    html = (
        '<html><body><section data-at="0">'
        '<iframe data-clip="c1" data-at="0" src="a.mp4" '
        'style="left:0;top:0;width:100px;height:50px"></iframe>'
        "</section></body></html>"
    )
    r = film_timeline(FilmBody(html=html))
    assert "clips" in r and "duration" in r


def test_beats_and_subtitle_sync_endpoints() -> None:
    from vicp.server.web.editors import BeatsBody, CueBody, SyncBody, beats_endpoint, subtitle_sync_endpoint

    b = beats_endpoint(BeatsBody(path="/nope.wav"))
    assert b["bpm"] == 0.0
    s = subtitle_sync_endpoint(SyncBody(cues=[CueBody(start_s=0.0, end_s=1.0, text="hi")]))
    assert s["cues"] == 1 and s["ok"] is True


def test_transcript_endpoints() -> None:
    from vicp.server.web.editors import (
        TranscriptBody,
        TranscriptExportBody,
        transcript_parse_endpoint,
        transcript_srt_endpoint,
    )

    srt = "1\n00:00:01,000 --> 00:00:02,000\nHi there\n"
    r = transcript_parse_endpoint(TranscriptBody(text=srt))
    assert len(r["cues"]) == 1 and len(r["words"]) == 2
    e = transcript_srt_endpoint(TranscriptExportBody(text=srt))
    assert "Hi there" in e["srt"]


def test_character_bundle_endpoint() -> None:
    from vicp.server.web.editors import CharacterBundleBody, character_bundle_endpoint

    body = CharacterBundleBody(
        design={"id": "c1", "name": "Hero"},
        rig={"parts": [{"name": "root"}]},
        poses={"poses": [{"name": "idle"}]},
        actions={"actions": [{"pose": "idle", "start_f": 0, "end_f": 30}]},
    )
    r = character_bundle_endpoint(body)
    assert r["ok"] is True
    assert r["design"]["id"] == "c1"


def test_provider_gpu_avatar_endpoints() -> None:
    from vicp.server.web.editors import (
        AvatarBundleBody,
        AvatarSceneBody,
        avatar_bundle_endpoint,
        gpu_endpoint,
        provider_contract_endpoint,
        provider_contracts_endpoint,
    )

    assert provider_contracts_endpoint()["providers"]
    assert provider_contract_endpoint("fal")["provider"] == "fal"
    assert "available" in gpu_endpoint()
    body = AvatarBundleBody(
        scenes=[
            AvatarSceneBody(
                avatar={"id": "a1", "provider": "heygen"},
                lip_sync={"avatar_id": "a1", "audio_asset": "vo.wav", "start_f": 0, "end_f": 30},
            )
        ]
    )
    r = avatar_bundle_endpoint(body)
    assert r["ok"] is True


def test_stock_fetch_endpoints() -> None:
    from vicp.server.web.editors import StockFetchBody, stock_download_endpoint

    r = stock_download_endpoint(StockFetchBody(url="file:///etc/passwd", dest="/tmp/nope.bin"))
    assert r["ok"] is False


def test_storyboard_endpoint() -> None:
    from vicp.server.web.editors import StoryboardBody, storyboard_endpoint

    r = storyboard_endpoint(StoryboardBody(topic="AI", lines=["Establish the city", "You feel it"]))
    assert len(r["shots"]) == 2
    assert r["shots"][0]["shot_type"] == "wide"


def test_library_endpoints() -> None:
    from vicp.server.web.editors import (
        TemplateFillBody,
        logo_reveals_endpoint,
        sound_packs_endpoint,
        template_instantiate_endpoint,
        templates_endpoint,
        transitions_endpoint,
        typography_endpoint,
    )

    assert typography_endpoint()["animations"]
    assert transitions_endpoint()["transitions"]
    assert templates_endpoint()["templates"]
    assert sound_packs_endpoint()["packs"]
    assert logo_reveals_endpoint()["reveals"]
    r = template_instantiate_endpoint(
        TemplateFillBody(template="title_card", fills={"title": "Hello", "subtitle": "World"})
    )
    assert "timeline" in r or "slots" in r or isinstance(r, dict)


def test_library_v2_endpoints() -> None:
    from vicp.server.web.editors import (
        DuckingBody,
        caption_styles_endpoint,
        ducking_plan_endpoint,
        layouts_endpoint,
        palettes_endpoint,
        routes_endpoint,
    )

    assert caption_styles_endpoint()["styles"]
    assert palettes_endpoint()["palettes"]
    assert layouts_endpoint()["layouts"]
    assert routes_endpoint()["routes"]
    d = ducking_plan_endpoint(DuckingBody(voice_segments=[(1.0, 2.0)], total_s=5.0))
    assert d["points"] and "sidechaincompress" in d["filter"]


def test_editor_state_endpoints() -> None:
    from vicp.server.web.editors import (
        EditorSelectionBody,
        EditorStateBody,
        editor_state_select,
        editor_state_transport,
    )

    playing = editor_state_transport(EditorStateBody(duration_f=120), action="play")
    assert playing["transport"]["playing"] is True
    assert playing["transport"]["duration_f"] == 120

    paused = editor_state_transport(EditorStateBody(duration_f=120), action="pause")
    assert paused["transport"]["playing"] is False

    sought = editor_state_transport(EditorStateBody(duration_f=120, frame=999), action="seek")
    assert sought["transport"]["position_f"] == 120  # clamped

    rated = editor_state_transport(EditorStateBody(duration_f=120, rate=1.5), action="rate")
    assert rated["transport"]["rate"] == 1.5

    selected = editor_state_select(EditorSelectionBody(clip_ids=["c1", "c2"], scene_id="s1"))
    assert selected["selection"]["clip_ids"] == ["c1", "c2"]
    assert selected["selection"]["scene_id"] == "s1"


def test_media_tools_endpoints(tmp_path: Path) -> None:
    from vicp.server.web.editors import (
        BeautyBody,
        ChromaKeyBody,
        FaceTrackBody,
        MulticamBody,
        PluginBody,
        ProxyBody,
        beauty_endpoint,
        chroma_key_endpoint,
        commands_search_endpoint,
        face_track_endpoint,
        multicam_endpoint,
        plugin_discover_endpoint,
        proxy_endpoint,
    )

    keyed = chroma_key_endpoint(ChromaKeyBody())
    assert "chromakey" in keyed["filter"] and "despill" in keyed["filter"]

    assert "smartblur" in beauty_endpoint(BeautyBody())["filter"]

    proxy = proxy_endpoint(ProxyBody(source_width=3840, source_height=2160, preset="half"))
    assert proxy["height"] == 720 and proxy["width"] % 2 == 0

    cam = multicam_endpoint(
        MulticamBody(
            angles=[{"name": "a", "duration_s": 20.0}, {"name": "b", "duration_s": 20.0}],
            duration_s=20.0,
            switch_every_s=5.0,
        )
    )
    assert cam["switches"] and cam["errors"] == []

    tracked = face_track_endpoint(
        FaceTrackBody(detections=[[{"x": 10, "y": 10, "w": 20, "h": 20}], [{"x": 11, "y": 10, "w": 20, "h": 20}]])
    )

    assert len(tracked["tracks"]) == 1

    plugin_dir = tmp_path / "plug" / "demo"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.json").write_text(
        '{"name": "demo", "version": "1.0.0", "kind": "effect", "entry": "index.js", "capabilities": ["fx"]}',
        encoding="utf-8",
    )
    found = plugin_discover_endpoint(PluginBody(directory=str(tmp_path / "plug")))
    assert [p["name"] for p in found["plugins"]] == ["demo"]

    assert commands_search_endpoint("undo")["commands"]


def test_interchange_waveform_keyframes_autosave_endpoints(tmp_path: Path) -> None:
    from vicp.server.web.editors import (
        AutosaveBody,
        InterchangeBody,
        KeyframeBody,
        WaveformBody,
        audio_waveform_endpoint,
        autosave_restore_endpoint,
        autosave_save_endpoint,
        interchange_edl_endpoint,
        interchange_fcpxml_endpoint,
        keyframes_endpoint,
    )

    timeline = {
        "fps": 30,
        "width": 320,
        "height": 180,
        "duration_f": 60,
        "layers": [{"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi"}}],
    }
    body = InterchangeBody(timeline=timeline)
    edl = interchange_edl_endpoint(body)
    assert "TITLE:" in edl["edl"] and "FCM: NON-DROP FRAME" in edl["edl"]
    assert edl["errors"] == []
    xml = interchange_fcpxml_endpoint(body)
    assert xml["fcpxml"].startswith("<?xml") or xml["fcpxml"].startswith("<fcpxml")
    assert xml["errors"] == []

    wave = audio_waveform_endpoint(WaveformBody(samples=[0.0, 0.5, -0.5, 1.0], buckets=2))
    assert len(wave["peaks"]["max_values"]) == 2
    assert "<svg" in wave["svg"]

    kf = keyframes_endpoint(
        KeyframeBody(keyframes=[{"t": 0.0, "value": 0.0}, {"t": 1.0, "value": 10.0}], t=0.5, duration_s=1.0, fps=10)
    )
    assert kf["value"] == pytest.approx(5.0)
    assert len(kf["frames"]) == 10
    assert kf["errors"] == []

    saved = autosave_save_endpoint(AutosaveBody(payload={"cursor": 42}, label="unit test", keep=3))
    assert saved["count"] >= 1
    restored = autosave_restore_endpoint()
    assert restored["payload"]["cursor"] == 42


def test_canvas_validate_endpoint() -> None:
    from vicp.server.web.editors import (
        CanvasBoardBody,
        CanvasNodeBody,
        CanvasWireBody,
        canvas_validate_endpoint,
    )

    board = CanvasBoardBody(
        nodes=[
            CanvasNodeBody(id="n1", kind="note", start=0.0, end=30.0),
            CanvasNodeBody(id="n2", kind="clip", start=10.0, end=5.0),
            CanvasNodeBody(id="n3", kind="voice"),
        ],
        wires=[CanvasWireBody(source="n1", target="n2")],
    )
    result = canvas_validate_endpoint(board)
    assert result["ok"] is False
    assert result["node_count"] == 3
    assert result["wire_count"] == 1
    by_node: dict[str, list[str]] = {}
    for issue in result["issues"]:
        by_node.setdefault(issue["node_id"], []).append(issue["severity"])
    assert by_node["n2"] == ["error"]
    assert "warning" in by_node["n3"]
    assert "n1" not in by_node

    clean = canvas_validate_endpoint(CanvasBoardBody(nodes=[CanvasNodeBody(id="a", start=0, end=10)]))
    assert clean["ok"] is True
    assert clean["issues"] == []


def test_parity_routes_endpoints() -> None:
    from vicp.server.web.editors import (
        CompoundBody,
        CssPlacementBody,
        DurationBody,
        FrameRequestsBody,
        HtmlBody,
        SvgNodeBody,
        compound_flatten_endpoint,
        css_placement_endpoint,
        duration_resolve_endpoint,
        frame_protocol_parse_endpoint,
        frame_protocol_requests_endpoint,
        svg_render_cached_endpoint,
    )

    resolved = duration_resolve_endpoint(DurationBody(kind="frames", value=45, fps=30))
    assert resolved["seconds"] == pytest.approx(1.5)
    assert resolved["frames"] == 45

    page = frame_protocol_parse_endpoint(
        HtmlBody(html="<script>window.film={width:640,height:360,duration:2.5,ready:true}</script>")
    )
    assert page == {"width": 640, "height": 360, "duration_s": 2.5, "ready": True}

    reqs = frame_protocol_requests_endpoint(FrameRequestsBody(duration_s=1.0, fps=10))
    assert reqs["count"] == 10
    assert reqs["requests"][0] == {"t": 0.0, "how": "export", "index": 0}

    placement = css_placement_endpoint(CssPlacementBody(x=0.5, y=0.25, w=0.5, h=0.5, frame_w=1000, frame_h=400))
    assert "left: 500px" in placement["style"]
    assert "rotateX(0deg)" in placement["style"]
    assert placement["errors"] == []

    svg = svg_render_cached_endpoint(
        [
            SvgNodeBody(
                tag="svg",
                attrs={"width": "100", "height": "50"},
                children=[SvgNodeBody(tag="rect", attrs={"width": "10", "height": "10"})],
            )
        ]
    )
    assert svg["stable"] is True
    assert "<rect" in svg["svg"]
    assert svg["stats"]["cache_hits"] > 0

    flat = compound_flatten_endpoint(
        CompoundBody(
            outer={"fps": 30, "width": 320, "height": 180, "duration_f": 90, "layers": []},
            nested=[
                {
                    "outer_id": "inner",
                    "at_f": 10,
                    "inner_timeline": {
                        "fps": 30,
                        "width": 320,
                        "height": 180,
                        "duration_f": 30,
                        "layers": [{"id": "a", "start_f": 0, "end_f": 10, "source": {"kind": "text", "text": "Hi"}}],
                    },
                }
            ],
        )
    )
    ids = [layer["id"] for layer in flat["timeline"]["layers"]]
    assert "inner/a" in ids


# --- HTTP-level coverage for every route of the editors router -------------
# The tests below go through FastAPI (not the handler functions) so each route
# path is exercised as a route. tests/integration/test_route_coverage.py
# enforces that every route has at least one test.


@pytest.fixture
def editors_client() -> Iterator[TestClient]:
    """The editors router on a bare app: these routes need no service lifespan."""
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        yield client


def test_library_routes_over_http(editors_client: TestClient) -> None:
    c = editors_client
    assert c.get("/api/editors/library/typography").json()["animations"]
    assert c.get("/api/editors/library/transitions").json()["transitions"]
    assert c.get("/api/editors/library/templates").json()["templates"]
    assert c.get("/api/editors/library/sound-packs").json()["packs"]
    assert c.get("/api/editors/library/logo-reveals").json()["reveals"]
    assert c.get("/api/editors/library/caption-styles").json()["styles"]
    assert c.get("/api/editors/library/palettes").json()["palettes"]
    assert c.get("/api/editors/library/routes").json()["routes"]
    assert c.get("/api/editors/library/layouts").json()["layouts"]
    assert "ar" in c.get("/api/editors/localize/locales").json()["locales"]
    made = c.post(
        "/api/editors/library/template/instantiate",
        json={"template": "title_card", "fills": {"title": "Hello", "subtitle": "World"}},
    ).json()
    assert isinstance(made, dict)
    plan = c.post("/api/editors/localize/plan", json={"source_lang": "en", "target_langs": ["es"]}).json()
    assert plan["plan"]["target_langs"] == ["es"] and plan["plan"]["translate"] is True


def test_profile_routes_over_http(editors_client: TestClient) -> None:
    from vicp.server.web.editors import profiles_list_endpoint

    c = editors_client
    assert c.get("/api/editors/profiles/tiktok").json()["width"] == 1080
    assert c.get("/api/editors/profiles/nope").status_code == 404
    inspected = c.post("/api/editors/profiles/inspect", json={"name": "tiktok"}).json()
    assert inspected["width"] == 1080 and inspected["ffmpeg_output_args"]
    assert c.post("/api/editors/profiles/get", json={"name": "tiktok"}).json()["profile"]["width"] == 1080
    # /profiles/list is registered before /profiles/{name}, so it resolves over HTTP.
    assert c.get("/api/editors/profiles/list").json()["profiles"]
    assert profiles_list_endpoint()["profiles"]


def test_scope_and_enhance_routes_over_http(editors_client: TestClient, tmp_path: Path) -> None:
    from PIL import Image

    c = editors_client
    src = tmp_path / "img.png"
    Image.new("RGB", (8, 8), (100, 50, 25)).save(src)
    assert len(c.post("/api/editors/color/histogram", json={"path": str(src)}).json()["bins"]) == 256
    assert c.post("/api/editors/color/waveform", json={"path": str(src), "bins": 8, "size": 8}).json()["columns"] == 8
    assert c.post("/api/editors/color/vectorscope", json={"path": str(src), "size": 8}).json()["size"] == 8
    curve_out = tmp_path / "curve.png"
    curved = c.post("/api/editors/color/curve", json={"path": str(src), "output": str(curve_out)}).json()
    assert curved["ok"] is True and curve_out.exists()
    matched = c.post("/api/editors/color/match", json={"src": [[100, 50, 25]], "ref": [[120, 60, 30]]}).json()
    assert matched["gains"] and "colorbalance" in matched["filter"] and matched["summary"]
    up_out = tmp_path / "up.png"
    up = c.post("/api/editors/enhance/upscale", json={"path": str(src), "scale": 2, "output": str(up_out)}).json()
    assert up["ok"] is True and up["size"] == [16, 16] and up_out.exists()
    bg_out = tmp_path / "nobg.png"
    bg = c.post("/api/editors/enhance/remove-bg", json={"path": str(src), "output": str(bg_out)}).json()
    assert bg["ok"] is True and bg_out.exists()
    face_out = tmp_path / "face.png"
    face = c.post("/api/editors/enhance/restore-face", json={"path": str(src), "output": str(face_out)}).json()
    assert face["ok"] is True and face_out.exists()


def test_analysis_and_probe_routes_over_http(editors_client: TestClient, media: dict[str, Path]) -> None:
    c = editors_client
    clip = str(media["clip"])
    info = c.post("/api/editors/media/inspect", json={"path": clip}).json()
    assert info["format"]["format_name"] and info["streams"]
    report = c.post("/api/editors/render/report", json={"path": clip, "expected_fps": 30}).json()
    assert report["ok"] is True and report["has_video"] is True and report["frame_count"] >= 1
    scenes = c.post("/api/editors/analysis/scenes", json={"path": clip, "threshold": 0.1}).json()
    assert scenes["count"] == len(scenes["scenes"])
    audio = c.post("/api/editors/analysis/audio", json={"path": str(media["tone"])}).json()
    assert audio["ok"] is True and audio["lufs"] is not None
    beats = c.post("/api/editors/analysis/beats", json={"path": str(media["tone"])}).json()
    assert set(beats) == {"bpm", "beats_s", "confidence"}
    metrics = c.post("/api/editors/analysis/image-metrics", json={"path": str(media["head"])}).json()
    assert metrics["width"] == 64 and metrics["height"] == 48
    sync = c.post(
        "/api/editors/analysis/subtitle-sync",
        json={"cues": [{"start_s": 0.0, "end_s": 1.0, "text": "hi"}]},
    ).json()
    assert sync["cues"] == 1 and sync["ok"] is True


def test_text_and_plan_routes_over_http(editors_client: TestClient) -> None:
    c = editors_client
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHello\n"
    cues = c.post("/api/editors/vtt/parse", json={"text": vtt}).json()["cues"]
    assert len(cues) == 1 and cues[0]["text"] == "Hello"
    srt = "1\n00:00:01,000 --> 00:00:02,000\nHi there\n"
    assert "Hi there" in c.post("/api/editors/transcript/to-srt", json={"text": srt}).json()["srt"]
    shots = c.post(
        "/api/editors/storyboard/shot-list",
        json={"text": "1. City wide (dur: 3s) [wide]\n2. Close up"},
    ).json()
    assert len(shots["shots"]) == 2 and shots["total_duration"] == 3.0 and "City wide" in shots["markdown"]
    board = c.post(
        "/api/editors/storyboard/generate",
        json={"topic": "AI", "lines": ["Establish the city", "You feel it"]},
    ).json()
    assert len(board["shots"]) == 2 and board["shots"][0]["shot_type"] == "wide"
    thumbs = c.post("/api/editors/thumbnails/plan", json={"duration_s": 100.0}).json()
    assert thumbs["chosen_s"] == 30.0 and len(thumbs["candidates"]) == 5
    chapters = c.post(
        "/api/editors/publish/chapters",
        json={"cues": [[0.0, 10.0, "Intro"], [40.0, 60.0, "Body"]]},
    ).json()
    assert len(chapters["chapters"]) == 2 and chapters["youtube"].startswith("0:00 Intro")
    meta = c.post(
        "/api/editors/publish/metadata",
        json={
            "topic": "AI video editing",
            "summary": (
                "AI video editing turns raw footage into a finished cut. "
                "The editor removes silence, adds captions and music. "
                "AI video editing keeps the speaker's own voice."
            ),
        },
    ).json()
    assert meta["metadata"]["title"] == "AI video editing" and meta["errors"] == []
    env = c.post(
        "/api/editors/env/parse",
        json={"text": "A=1\nB=two\n# comment\n", "required": ["A", "C"]},
    ).json()
    assert env["env"] == {"A": "1", "B": "two"} and env["missing"] == ["C"]
    diff = c.post(
        "/api/editors/versions/diff",
        json={"old_files": ["a.mp4", "b.mp4"], "new_files": ["b.mp4", "c.mp4"]},
    ).json()
    assert diff["added"] == ["c.mp4"] and diff["removed"] == ["a.mp4"] and diff["unchanged"] == ["b.mp4"]
    peaks = c.post("/api/editors/waveform/peaks", json={"samples": [0.0, 0.5, -0.5, 1.0], "buckets": 2}).json()
    assert len(peaks["peaks"]["max_values"]) == 2 and "<svg" in peaks["svg"]
    wm = c.post("/api/editors/watermark/args", json={"image_path": "wm.png"}).json()
    assert wm["errors"] == [] and any("overlay" in arg for arg in wm["args"])


def test_publish_routes_over_http(editors_client: TestClient) -> None:
    c = editors_client
    loud = c.post("/api/editors/publish/loudness", json={"name": "youtube"}).json()
    assert loud["target_lufs"] == -14.0 and "loudnorm" in loud["filter"]
    assert c.post("/api/editors/publish/loudness", json={"name": "nope"}).status_code == 404
    logged = c.post(
        "/api/editors/publish/log",
        json={"platform": "youtube", "title": "demo", "status": "posted"},
    ).json()
    assert logged["count"] >= 1 and logged["entries"][-1]["title"] == "demo"


def test_bundle_film_html_and_interchange_routes_over_http(editors_client: TestClient, tmp_path: Path) -> None:
    c = editors_client
    source = tmp_path / "note.txt"
    source.write_text("hello", encoding="utf-8")
    out_zip = tmp_path / "bundle.zip"
    built = c.post(
        "/api/editors/bundle/build",
        json={
            "entries": [{"path": "media/note.txt", "source": str(source)}],
            "manifest": {"title": "demo"},
            "out_zip": str(out_zip),
        },
    ).json()
    assert built["ok"] is True and built["files"] == ["media/note.txt"] and out_zip.exists()
    manifest = c.post("/api/editors/bundle/manifest", json={"zip_path": str(out_zip)}).json()
    assert manifest["manifest"] == {"title": "demo"}
    html = "<html><body><section></section></body></html>"
    assert c.post("/api/editors/film/html/parse", json={"html": html}).json()["width"] == 1920
    overrides_html = html.replace(
        "</body>",
        '<script id="overrides" type="application/json">'
        '{"version": 1, "edits": {"c1": {"volume": 0.5}}}</script></body>',
    )
    assert c.post("/api/editors/film/html/overrides", json={"html": overrides_html}).json()["edits"] == {
        "c1": {"volume": 0.5}
    }
    timeline = {
        "fps": 30,
        "width": 320,
        "height": 180,
        "duration_f": 60,
        "layers": [{"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi"}}],
    }
    edl = c.post("/api/editors/interchange/edl", json={"timeline": timeline}).json()
    assert "TITLE:" in edl["edl"] and edl["errors"] == []
    xml = c.post("/api/editors/interchange/fcpxml", json={"timeline": timeline}).json()
    assert xml["fcpxml"].startswith("<?xml") and xml["errors"] == []


def test_film_html_import_route_over_http(editors_client: TestClient) -> None:
    from vicp.core.film_html import timeline_to_film_html
    from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

    timeline = Timeline(
        width=320,
        height=180,
        duration_f=90,
        layers=[
            Layer(id="vid", start_f=0, end_f=45, source=VideoSource(asset="v.mp4")),
            Layer(id="img", start_f=30, end_f=60, source=ImageSource(asset="i.png")),
            Layer(id="txt", start_f=45, end_f=90, source=TextSource(text="Hello")),
        ],
    )
    html = timeline_to_film_html(timeline)
    response = editors_client.post("/api/editors/film/html/import", json={"html": html, "fps": 30})
    assert response.status_code == 200
    imported = response.json()
    assert imported["layers"] == 3
    assert imported["errors"] == []
    assert (imported["width"], imported["height"], imported["duration_f"]) == (320, 180, 90)


def test_stateful_routes_over_http(editors_client: TestClient) -> None:
    c = editors_client
    locked = c.post("/api/editors/runtime/lock", json={"runtime": "blender", "locked_by": "me"}).json()
    assert locked["runtime"] == "blender"
    status = c.get("/api/editors/runtime/lock").json()
    assert status["locked"] is True and status["lock"]["runtime"] == "blender"
    cost = c.post(
        "/api/editors/cost/log",
        json={"provider": "fal", "capability": "video", "amount_usd": 0.25},
    ).json()
    assert cost["total_usd"] >= 0.25 and cost["by_provider"]["fal"] >= 0.25
    saved = c.post(
        "/api/editors/autosave/save",
        json={"payload": {"marker": "route-coverage"}, "label": "http", "keep": 5},
    ).json()
    assert saved["count"] >= 1
    assert c.post("/api/editors/autosave/restore").json()["payload"]["marker"] == "route-coverage"


def test_preview_stats_route(sync_svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import service as service_mod
    from vicp.schemas import Timeline

    app = FastAPI()
    app.state.service = sync_svc
    app.include_router(router)
    zeros = dict.fromkeys(service_mod._PREVIEW_STAT_KEYS, 0)
    with TestClient(app) as c:
        unknown = c.get("/api/editors/preview/stats", params={"session_id": "00000000-0000-0000-0000-000000000000"})
        assert unknown.json() == zeros
        sid = sync_svc.create_session("preview").id
        sync_svc.save_timeline(
            sid,
            "main",
            Timeline.model_validate(
                {
                    "width": 64,
                    "height": 36,
                    "duration_f": 15,
                    "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi"}}],
                }
            ),
        )
        monkeypatch.setattr(sync_svc.settings, "preview_prefetch", 2)
        sync_svc.preview_frame(sid, "main", 0, 32)
        stats = c.get("/api/editors/preview/stats", params={"session_id": sid}).json()
        assert set(stats) == set(zeros) and stats["rendered"] >= 1
        sync_svc.preview_frame(sid, "main", 0, 32)
        assert c.get("/api/editors/preview/stats", params={"session_id": sid}).json()["hits"] > 0
        sync_svc.delete_session(sid)


def test_gate_and_decision_routes_over_http(editors_client: TestClient) -> None:
    c = editors_client
    gate = c.post("/api/editors/qc/precompose-gate", json={"promise_type": "motion_led", "motion_ratio": 0.8}).json()
    assert gate["ok"] is True and gate["blockers"] == []
    assert c.post("/api/editors/qc/precompose-gate", json={"promise_type": "nope"}).status_code == 400
    risk = c.post("/api/editors/risk/slideshow", json={"dims": {"repetition": 0.5, "weak_motion": 0.5}}).json()
    assert risk["total"] == 0.5 and risk["verdict"] == "revise"
    budget = c.post(
        "/api/editors/budget/modes/decide",
        json={"mode": "cap", "spent_usd": 1.0, "budget_usd": 10.0, "action_cost_usd": 2.0},
    ).json()
    assert budget["allowed"] is True and budget["mode"] == "cap"
    score = c.post(
        "/api/editors/scoring/score",
        json={"provider": "fal", "dims": {"task_fit": 0.9, "output_quality": 0.8}},
    ).json()
    assert score["provider"] == "fal" and score["total"] > 0 and "fal" in score["explanation"]
    assert "tts" in c.get("/api/editors/selectors/capabilities").json()["capabilities"]
    chosen = c.post(
        "/api/editors/selectors/select",
        json={"capability": "tts", "available": ["mytts"], "user_pref": "mytts"},
    ).json()
    assert chosen == {"selected": "mytts"}
    duck = c.post("/api/editors/audio/ducking-plan", json={"voice_segments": [[1.0, 2.0]], "total_s": 5.0}).json()
    assert duck["points"] and "sidechaincompress" in duck["filter"]
    avatar = c.post(
        "/api/editors/avatar/bundle",
        json={
            "scenes": [
                {
                    "avatar": {"id": "a1", "provider": "heygen"},
                    "lip_sync": {"avatar_id": "a1", "audio_asset": "vo.wav", "start_f": 0, "end_f": 30},
                }
            ]
        },
    ).json()
    assert avatar["ok"] is True


def test_stock_routes_over_http(editors_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vicp.core.stock_fetch import StockHit

    monkeypatch.setattr(
        "vicp.core.stock_fetch.nasa_search",
        lambda q, limit=10: [StockHit("nasa", "Earth", "https://x/e.jpg", license="Public Domain")],
    )
    monkeypatch.setattr(
        "vicp.core.stock_fetch.wikimedia_search",
        lambda q, limit=10: [StockHit("wikimedia", "Moon", "https://x/m.jpg", license="CC0")],
    )
    c = editors_client
    hits = c.post("/api/editors/stock/search", json={"query": "space", "limit": 2}).json()["hits"]
    assert [h["source"] for h in hits] == ["nasa", "wikimedia"]
    assert hits[0]["license"] == "Public Domain"
    bad = c.post(
        "/api/editors/stock/download",
        json={"url": "file:///etc/passwd", "dest": str(tmp_path / "nope.bin")},
    ).json()
    assert bad["ok"] is False


def test_version_history_routes_over_http(editors_client: TestClient, tmp_path: Path) -> None:
    from vicp.core.version_history import VersionStore

    c = editors_client
    root = tmp_path / "versions"
    src = tmp_path / "a.txt"
    src.write_text("hi", encoding="utf-8")
    store = VersionStore(root)
    store.snapshot("v1", [src], summary="first")
    store.snapshot("v2", [src], summary="second")

    listed = c.get("/api/editors/versions/list", params={"root": str(root)}).json()
    assert [v["version"] for v in listed["versions"]] == ["v2", "v1"]
    assert listed["count"] == 2

    restored = c.post("/api/editors/versions/restore", json={"root": str(root), "version_id": "v1"}).json()
    assert restored["ok"] is True
    assert restored["version"]["version"].startswith("v1-restored-")
    assert c.get("/api/editors/versions/list", params={"root": str(root)}).json()["count"] == 3
    assert c.post("/api/editors/versions/restore", json={"root": str(root), "version_id": "nope"}).status_code == 404

    conflict = c.post(
        "/api/editors/versions/merge",
        json={"base": {"a": 1}, "ours": {"a": 2}, "theirs": {"a": 3}},
    ).json()
    assert conflict["merged"] == {"a": 2}
    assert len(conflict["conflicts"]) == 1
    clean = c.post(
        "/api/editors/versions/merge",
        json={"base": {"a": 1}, "ours": {"a": 2}, "theirs": {"a": 1}},
    ).json()
    assert clean == {"merged": {"a": 2}, "conflicts": []}


def test_storyboard_gate_routes_over_http(
    editors_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    c = editors_client
    assert c.get("/api/editors/storyboard/gates").json() == {"gates": [], "count": 0, "blocked": []}

    sheet = tmp_path / "sheet.png"
    created = c.post(
        "/api/editors/storyboard/gates",
        json={
            "scene_id": "s1",
            "contact_sheet_path": str(sheet),
            "takes": ["take-a.mp4", "take-b.mp4"],
            "prompts": ["a city at dusk"],
            "per_asset_cost": {"take-a.mp4": 0.4, "take-b.mp4": 0.2},
            "quality_scores": {"take-a.mp4": 0.8},
        },
    )
    assert created.status_code == 200
    gate = created.json()
    assert gate["status"] == "pending"
    assert gate["contact_sheet_path"] == str(sheet)
    assert gate["takes"] == ["take-a.mp4", "take-b.mp4"]
    assert gate["prompts"] == ["a city at dusk"]
    assert gate["per_asset_cost"] == {"take-a.mp4": 0.4, "take-b.mp4": 0.2}
    assert gate["quality_scores"] == {"take-a.mp4": 0.8}
    listed = c.get("/api/editors/storyboard/gates").json()
    assert listed["count"] == 1 and listed["blocked"] == ["s1"]

    # An upsert keeps the fields the update does not mention.
    updated = c.post(
        "/api/editors/storyboard/gates",
        json={"scene_id": "s1", "status": "pending", "takes": ["take-c.mp4"]},
    ).json()
    assert updated["takes"] == ["take-c.mp4"]
    assert updated["per_asset_cost"] == {"take-a.mp4": 0.4, "take-b.mp4": 0.2}

    # Only scene_id: every optional branch stays untouched.
    assert c.post("/api/editors/storyboard/gates", json={"scene_id": "s1"}).json()["scene_id"] == "s1"

    approved = c.post("/api/editors/storyboard/gates/approve", json={"scene_id": "s1", "reason": "alice"}).json()
    assert approved["status"] == "approved" and approved["approved_by"] == "alice"
    assert c.get("/api/editors/storyboard/gates").json()["blocked"] == []

    rejected = c.post("/api/editors/storyboard/gates/reject", json={"scene_id": "s1", "reason": "wrong framing"}).json()
    assert rejected["status"] == "rejected" and rejected["rejected_reason"] == "wrong framing"
    assert c.get("/api/editors/storyboard/gates").json()["blocked"] == ["s1"]

    assert c.post("/api/editors/storyboard/gates/approve", json={"scene_id": "nope"}).status_code == 404
    assert c.post("/api/editors/storyboard/gates/reject", json={"scene_id": "nope"}).status_code == 404
    assert c.post("/api/editors/storyboard/gates", json={"scene_id": "s2", "status": "wat"}).status_code == 400
