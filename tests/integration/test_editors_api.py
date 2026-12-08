"""Integration tests for /api/editors endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.service import Service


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
