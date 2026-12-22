"""Real-work pipeline handlers: no fabricated outputs, blocked stages stay blocked.

Stock searches/downloads are monkeypatched at the handlers module boundary;
renders and media analysis run real ffmpeg on tiny fixtures.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from tests.conftest import FP, ffmpeg
from vicp.core.audio_analysis import AudioAnalysis
from vicp.core.media import ffmpeg as media_ffmpeg
from vicp.core.pipelines import Checkpoint, handlers
from vicp.core.pipelines.handlers import (
    analyze_audio_handler,
    analyze_scenes_handler,
    animation_asset_gen_handler,
    animation_compose_handler,
    animation_research_handler,
    animation_storyboard_handler,
    assets_handler,
    audio_mix_handler,
    avatar_compose_handler,
    avatar_compose_handler2,
    avatar_lipsync_handler,
    avatar_lipsync_handler2,
    avatar_script_handler,
    avatar_select_handler,
    avatar_select_handler2,
    avatar_voice_handler,
    avatar_voice_handler2,
    character_animation_assets_handler,
    character_animation_compose_handler,
    character_animation_design_handler,
    character_animation_rig_handler,
    character_animation_scene_handler,
    character_qa_handler,
    cinematic_asset_gen_handler,
    cinematic_compose_handler,
    cinematic_concept_handler,
    cinematic_research_handler,
    cinematic_storyboard_handler,
    clip_caption_handler,
    clip_compose_handler,
    clip_cut_handler,
    clip_ingest_handler,
    clip_rank_handler,
    compose_handler,
    documentary_montage_compose_handler,
    documentary_montage_corpus_handler,
    documentary_montage_grade_handler,
    documentary_montage_search_handler,
    documentary_montage_select_handler,
    edit_handler,
    hybrid_compose_handler,
    hybrid_source_ingest_handler,
    hybrid_support_visuals_handler,
    localization_compose_handler,
    localization_lipsync_handler,
    localization_transcribe_handler,
    localization_translate_handler,
    localization_tts_handler,
    podcast_audiogram_handler,
    podcast_compose_handler,
    podcast_highlights_handler,
    podcast_selects_handler,
    podcast_transcribe_handler,
    proposal_handler,
    research_handler,
    scene_plan_handler,
    screen_demo_captions_handler,
    screen_demo_capture_handler,
    screen_demo_compose_handler,
    screen_demo_cut_handler,
    screen_demo_zoom_handler,
    script_handler,
    silence_cut_handler,
    talking_head_captions_handler,
    talking_head_compose_handler,
    talking_head_grade_handler,
    talking_head_selects_handler,
    talking_head_transcribe_handler,
)
from vicp.core.scene_detect import Scene, SceneDetection
from vicp.core.schemas import Timeline
from vicp.core.stock_fetch import StockHit


def _cp(stage: str = "x", **data: Any) -> Checkpoint:
    return Checkpoint(stage=stage, data=data)


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (200, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


def _fake_download(payload: bytes, *, write: bool = True) -> Callable[[str, Any], dict[str, Any]]:
    def fake(url: str, dest: Any) -> dict[str, Any]:
        target = Path(dest)
        if write:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        return {"ok": True, "path": str(target), "bytes": len(payload)}

    return fake


def _patch_searches(monkeypatch: pytest.MonkeyPatch, nasa: list[Any], wikimedia: list[Any]) -> None:
    monkeypatch.setattr(handlers, "nasa_search", lambda _q, limit=5: nasa)
    monkeypatch.setattr(handlers, "wikimedia_search", lambda _q, limit=5: wikimedia)
    monkeypatch.setattr(handlers, "archive_org_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "openverse_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "pexels_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "pixabay_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "unsplash_search", lambda _q, limit=5: [])


def _two_color_clip(path: Path) -> Path:
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:size=64x36:rate=30:duration=1",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:size=64x36:rate=30:duration=1",
        "-filter_complex",
        "[0][1]concat=n=2:v=1:a=0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    )
    return path


def _tiny_timeline(asset: str = "asset_0.png", duration_f: int = 30) -> dict[str, Any]:
    return {
        "fps": 30,
        "width": 64,
        "height": 36,
        "duration_f": duration_f,
        "layers": [
            {
                "id": "asset_0",
                "start_f": 0,
                "end_f": duration_f,
                "source": {"kind": "image", "asset": asset},
                "transform": {"width": 1.0, "height": 1.0, "fit": "cover"},
            }
        ],
    }


def _gradient_timeline(duration_f: int = 30) -> dict[str, Any]:
    return {
        "fps": 30,
        "width": 64,
        "height": 36,
        "duration_f": duration_f,
        "layers": [
            {
                "id": "bg",
                "start_f": 0,
                "end_f": duration_f,
                "source": {"kind": "gradient", "colors": ["#000000", "#ffffff"], "speed": 180},
            }
        ],
    }


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes())
    return path


# --- research / proposal / script / scene_plan ---


def test_research_real_hits_from_patched_searches(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_searches(
        monkeypatch,
        nasa=[
            StockHit(source="nasa", title="Earth", url="https://images-assets.nasa.gov/a.jpg", license="Public Domain")
        ],
        wikimedia=[
            {
                "source": "wikimedia",
                "title": "Salt flat",
                "url": "https://upload.wikimedia.org/b.png",
                "license": "CC BY",
            }
        ],
    )
    cp = _cp("research", topic="earth", source=str(media["clip"]))
    res = research_handler(cp)
    assert res.ok
    hits = cp.data["research"]["hits"]
    assert [h["url"] for h in hits] == [
        "https://images-assets.nasa.gov/a.jpg",
        "https://upload.wikimedia.org/b.png",
    ]
    assert cp.data["research"]["errors"] == []
    assert cp.data["source_media"]["streams"]  # real ffprobe of the source file


def test_research_blocked_without_topic() -> None:
    res = research_handler(_cp("research"))
    assert not res.ok and "blocked: no topic" in res.message


def test_research_search_errors_noted_never_faked(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_query: str, limit: int = 5) -> list[Any]:
        raise RuntimeError("nasa down")

    monkeypatch.setattr(handlers, "nasa_search", boom)
    monkeypatch.setattr(handlers, "wikimedia_search", lambda _q, limit=5: [object()])
    monkeypatch.setattr(handlers, "archive_org_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "openverse_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "pexels_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "pixabay_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "unsplash_search", lambda _q, limit=5: [])
    cp = _cp("research", topic="earth", search_limit="many", source="/nonexistent/source.mp4")
    res = research_handler(cp)
    assert res.ok  # research ran; downstream assets will block on zero hits
    assert cp.data["research"]["hits"] == []
    errors = cp.data["research"]["errors"]
    assert any("nasa_search failed" in e for e in errors)
    assert any("source not found" in e for e in errors)


def test_research_web_hits_when_searxng_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_searches(monkeypatch, nasa=[], wikimedia=[])
    monkeypatch.setattr(
        handlers,
        "web_research",
        lambda _q, base_url=None, limit=5, engines=None: {
            "ok": True,
            "hits": [{"title": "T", "url": "https://example.com", "snippet": "s", "engine": "bing"}],
        },
    )
    cp = _cp("research", topic="earth", searxng_url="https://search.example")
    res = research_handler(cp)
    assert res.ok and cp.data["research"]["web_hits"][0]["title"] == "T"
    assert cp.data["research"]["errors"] == []


def test_research_site_passes_when_web_sources_given(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_searches(monkeypatch, nasa=[], wikimedia=[])
    seen: dict[str, Any] = {}

    def fake_site(query: str, *, sources: list[str], limit: int) -> dict[str, Any]:
        seen.update(query=query, sources=sources, limit=limit)
        return {
            "ok": False,
            "hits": [{"title": "YT", "url": "https://youtu.be/x", "snippet": "", "engine": "youtube"}],
            "errors": ["reddit search failed: down"],
        }

    monkeypatch.setattr(handlers, "site_research", fake_site)
    monkeypatch.setattr(
        handlers,
        "web_research",
        lambda _q, base_url=None, limit=5, engines=None: {
            "ok": True,
            "hits": [{"title": "S", "url": "https://example.com", "snippet": "", "engine": "bing"}],
        },
    )
    cp = _cp(
        "research",
        topic="earth",
        web_sources=["youtube", "reddit"],
        searxng_url="https://search.example",
        search_limit=3,
    )
    res = research_handler(cp)
    assert res.ok and seen == {"query": "earth", "sources": ["youtube", "reddit"], "limit": 3}
    # Both configured sources contribute: the SearXNG hit must not replace the site ones.
    assert [hit["engine"] for hit in cp.data["research"]["web_hits"]] == ["youtube", "bing"]
    assert any("web research failed: reddit search failed" in e for e in cp.data["research"]["errors"])


def test_research_web_failure_noted_not_faked(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_searches(monkeypatch, nasa=[], wikimedia=[])
    monkeypatch.setattr(
        handlers,
        "web_research",
        lambda _q, base_url=None, limit=5, engines=None: {"ok": False, "error": "web search failed: down", "hits": []},
    )
    cp = _cp("research", topic="earth", searxng_url="https://search.example")
    res = research_handler(cp)
    assert res.ok and cp.data["research"]["web_hits"] == []
    assert any("web_research failed" in e for e in cp.data["research"]["errors"])


def test_research_web_engines_filtered_and_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(_q: str, base_url: str | None = None, limit: int = 5, engines: Any = None) -> dict[str, Any]:
        seen.update(base_url=base_url, engines=engines)
        return {"ok": True, "hits": []}

    _patch_searches(monkeypatch, nasa=[], wikimedia=[])
    monkeypatch.setattr(handlers, "archive_org_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "openverse_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "pexels_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "pixabay_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "unsplash_search", lambda _q, limit=5: [])
    monkeypatch.setattr(handlers, "web_research", fake)
    cp = _cp(
        "research",
        topic="earth",
        searxng_url="https://search.example",
        web_engines=[" bing ", "", 5, "duckduckgo"],
    )
    assert research_handler(cp).ok
    assert seen == {"base_url": "https://search.example", "engines": ["bing", "duckduckgo"]}


def test_proposal_scaffold_labeled_and_provided_concepts_used() -> None:
    cp = _cp("proposal", topic="salt")
    assert proposal_handler(cp).ok
    assert cp.data["proposal"]["scaffold"] is True
    assert "template scaffold" in cp.data["proposal"]["note"]

    cp2 = _cp("proposal", topic="salt", proposal_concepts=["Real concept"])
    proposal_handler(cp2)
    assert cp2.data["proposal"]["concepts"] == ["Real concept"]
    assert cp2.data["proposal"]["scaffold"] is False

    cp3 = _cp("proposal", topic="salt", proposal_concepts=[])
    proposal_handler(cp3)
    assert cp3.data["proposal"]["scaffold"] is True


def test_script_uses_caller_lines_verbatim_and_filters_junk() -> None:
    cp = _cp("script", script_lines=[" Real line ", "", 3, "Second line"], script="junk-not-a-dict")
    assert script_handler(cp).ok
    assert cp.data["script"]["lines"] == ["Real line", "Second line"]
    assert cp.data["script"]["scaffold"] is False
    assert cp.data["script"]["word_count"] == 4


def test_script_from_paragraph_text_segmented() -> None:
    cp = _cp("script", text="Dr. Smith arrived. He paid $5.50. Then he left!")
    assert script_handler(cp).ok
    assert cp.data["script"]["lines"] == ["Dr. Smith arrived.", "He paid $5.50.", "Then he left!"]
    assert cp.data["script"]["scaffold"] is False

    bad_lang = _cp("script", text="Hello world.", language="xx")
    assert script_handler(bad_lang).ok  # unsupported language falls back to the scaffold
    assert bad_lang.data["script"]["scaffold"] is True


def test_script_scaffold_labeled() -> None:
    cp = _cp("script", topic="salt")
    script_handler(cp)
    assert cp.data["script"]["scaffold"] is True
    assert "cp.data['script_lines']" in cp.data["script"]["note"]


def test_scene_plan_blocked_without_lines_and_risks_from_durations() -> None:
    assert not scene_plan_handler(_cp("scene_plan")).ok

    single = _cp("scene_plan", script={"lines": ["Only line"]})
    assert scene_plan_handler(single).ok
    assert single.data["scene_plan"]["scenes"] == [{"id": 0, "line": "Only line"}]

    long_scenes = _cp(
        "scene_plan",
        lines=["a", "b"],
        scene_durations_s=[10.0, "oops"],
    )
    scene_plan_handler(long_scenes)
    scenes = long_scenes.data["scene_plan"]["scenes"]
    assert scenes[0]["duration_s"] == 10.0
    assert "duration_s" not in scenes[1]  # invalid duration dropped, not invented
    assert long_scenes.data["slideshow_risk_detail"]["dimensions"]["weak_motion"] == 0.6

    short_scenes = _cp("scene_plan", lines=["a", "b", "c"], scene_durations_s=[1.0])
    scene_plan_handler(short_scenes)
    assert short_scenes.data["slideshow_risk_detail"]["dimensions"]["weak_motion"] == 0.2


# --- assets (real downloads) ---


def test_assets_downloads_real_bytes_and_records_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png_bytes()
    monkeypatch.setattr(handlers, "download", _fake_download(payload))
    cp = _cp(
        "assets",
        project_dir=str(tmp_path),
        scene_plan={"scenes": [{"id": 7}]},
        stock_hits=[
            {"url": "https://example.com/a.png", "title": "A", "source": "nasa", "license": "PD"},
            {"url": "https://example.com/clip.mp4", "title": "B", "source": "wikimedia", "license": "CC"},
            {"url": "https://example.com/noext", "title": "C", "source": "nasa", "license": ""},
        ],
    )
    res = assets_handler(cp)
    assert res.ok
    assets = cp.data["assets"]
    assert assets[0]["kind"] == "image" and assets[0]["scene"] == 7
    assert assets[1]["kind"] == "video" and assets[1]["scene"] == 1  # beyond plan entries: index fallback
    assert assets[2]["kind"] == "file"
    for asset in assets:
        written = Path(asset["path"])
        assert written.is_file() and asset["bytes"] == len(payload) == written.stat().st_size


def test_assets_partial_failure_records_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png_bytes()

    def flaky(url: str, dest: Any) -> dict[str, Any]:
        if url.endswith("bad.png"):
            return {"ok": False, "error": "boom"}
        if url.endswith("ghost.png"):
            return {"ok": True, "path": str(dest), "bytes": 0}  # claims ok, writes nothing
        return _fake_download(payload)(url, dest)

    monkeypatch.setattr(handlers, "download", flaky)
    cp = _cp(
        "assets",
        project_dir=str(tmp_path),
        research={
            "hits": [
                "not-a-dict-hit",
                {"url": "https://example.com/bad.png"},
                {"url": "https://example.com/ghost.png"},
                {"title": "no url here"},
                {"url": "https://example.com/good.png"},
            ]
        },
    )
    res = assets_handler(cp)
    assert res.ok
    assert len(cp.data["assets"]) == 1
    assert len(cp.data["asset_errors"]) == 3


def test_assets_blocked_without_project_dir_or_hits(tmp_path: Path) -> None:
    no_dir = _cp("assets", stock_hits=[{"url": "https://example.com/a.png"}])
    res = assets_handler(no_dir)
    assert not res.ok and "no project_dir" in res.message

    no_hits = _cp("assets", project_dir=str(tmp_path))
    res2 = assets_handler(no_hits)
    assert not res2.ok and "no stock hits" in res2.message


def test_assets_file_url_rejected_by_validation(tmp_path: Path) -> None:
    # Real download() is used here (unpatched): file:// must never be fetched.
    secret = tmp_path / "secret.png"
    secret.write_bytes(_png_bytes())
    cp = _cp(
        "assets",
        project_dir=str(tmp_path),
        stock_hits=[{"url": f"file://{secret}"}],
    )
    res = assets_handler(cp)
    assert not res.ok and "blocked" in res.message
    assert not (tmp_path / "assets").exists()


# --- edit (real Timeline) ---


def test_edit_builds_valid_timeline_from_asset_files(tmp_path: Path) -> None:
    png = _write_png(tmp_path / "assets" / "asset_0.png")
    cp = _cp(
        "edit",
        width=63,
        height=35,
        fps=30,
        scene_duration_s=0.5,
        assets=[{"path": str(png)}, 123, {"path": "/nonexistent/missing.png"}],
        words=[
            {"w": "Hello", "start": 0.0, "end": 0.4},
            {"text": "world", "start": 0.4, "end": 0.9},
            "junk-item",
            {"w": "bad", "start": "x", "end": 1.0},
            {"w": "backwards", "start": 2.0, "end": 1.0},
        ],
    )
    res = edit_handler(cp)
    assert res.ok
    tl = Timeline.model_validate(cp.data["timeline"])
    assert (tl.width, tl.height) == (62, 34)  # odd dims rounded down to even
    assert tl.duration_f == 15
    assert tl.captions is not None and [w.w for w in tl.captions.words] == ["Hello", "world"]  # type: ignore[union-attr]
    assert cp.data["edit"]["asset_refs"] == ["asset_0.png"]


def test_edit_video_asset_str_entry_and_bad_duration_fallback(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(media["clip"].read_bytes())
    cp = _cp(
        "edit",
        profile="no-such-profile",
        width="wide",
        scene_duration_s=0,
        assets=[str(clip)],
    )
    res = edit_handler(cp)
    assert res.ok
    tl = Timeline.model_validate(cp.data["timeline"])
    assert tl.layers[0].source.kind == "video"
    assert tl.captions is None
    assert cp.data["edit"]["profile"] is None
    assert tl.duration_f == 60  # 0s falls back to the 2.0s default at 30fps


def test_edit_blocked_without_usable_asset_files(tmp_path: Path) -> None:
    missing = _cp("edit", assets=[{"path": "/nonexistent/x.png"}])
    assert not edit_handler(missing).ok

    blob = tmp_path / "asset_0.bin"
    blob.write_bytes(b"data")
    bin_only = _cp("edit", assets=[{"path": str(blob)}])
    res = edit_handler(bin_only)
    assert not res.ok and "no downloaded asset files" in res.message

    junk = _cp("edit", assets="not-a-list")
    assert not edit_handler(junk).ok


# --- compose (real render + QC) ---


def test_compose_renders_tiny_timeline_to_real_mp4(tmp_path: Path) -> None:
    png = _write_png(tmp_path / "assets" / "asset_0.png")
    cp = _cp(
        "compose",
        project_dir=str(tmp_path),
        timeline=_tiny_timeline(),
        assets=[{"path": str(png)}],
        render_workers=1,
    )
    res = compose_handler(cp)
    assert res.ok, res.message
    out = Path(cp.data["compose"]["output"])
    assert out.is_file() and out.stat().st_size > 0
    assert out.parent.name == "renders"
    info = media_ffmpeg.probe(FP, out)
    kinds = {s["codec_type"] for s in info["streams"]}
    assert kinds == {"video", "audio"}
    qc = cp.data["qc"]
    assert isinstance(qc.get("pass"), bool)
    assert cp.data["compose"]["qc_passed"] is qc["pass"]
    assert "self_review" in cp.data["compose"]


def test_compose_blocked_paths(tmp_path: Path) -> None:
    no_tl = compose_handler(_cp("compose", project_dir=str(tmp_path)))
    assert not no_tl.ok and "no timeline" in no_tl.message

    invalid = compose_handler(_cp("compose", project_dir=str(tmp_path), timeline={"bogus": 1}))
    assert not invalid.ok and "invalid timeline" in invalid.message

    too_long = compose_handler(
        _cp("compose", project_dir=str(tmp_path), timeline=_tiny_timeline(duration_f=30), max_render_frames=10)
    )
    assert not too_long.ok and "max_render_frames" in too_long.message

    no_dir = compose_handler(_cp("compose", timeline=_tiny_timeline()))
    assert not no_dir.ok and "no project_dir" in no_dir.message

    missing_asset = compose_handler(
        _cp("compose", project_dir=str(tmp_path), timeline=_tiny_timeline("missing.png"), assets=[])
    )
    assert not missing_asset.ok and "missing on disk" in missing_asset.message


def test_precompose_gate_blocks_warns_and_ignores_unknowns() -> None:
    from vicp.core.pipelines.handlers import _precompose_check

    static = Timeline.model_validate(_tiny_timeline())
    assert _precompose_check(_cp("compose"), static) == []  # no promise declared: no gate
    blocked_cp = _cp("compose", promise_type="motion_led")
    assert _precompose_check(blocked_cp, static) == blocked_cp.data["precompose"]["blockers"]
    assert blocked_cp.data["precompose"]["ok"] is False
    unknown = _cp("compose", promise_type="not-a-promise")
    assert _precompose_check(unknown, static) == ["unknown promise_type: 'not-a-promise'"]
    assert unknown.data["precompose"]["ok"] is False

    raw = _tiny_timeline()
    raw["layers"][0]["keyframes"] = [{"f": 0, "x": 0.2}, {"f": 10, "x": 0.8}]
    passing = _cp(
        "compose",
        promise_type="source_led",
        slideshow_risk={"repetition": 1.0, "weak_motion": 1.0, "decorative_visuals": 1.0},
    )
    assert _precompose_check(passing, Timeline.model_validate(raw)) == []
    assert passing.data["precompose"]["ok"] is True and passing.data["precompose"]["warnings"]


def test_compose_blocked_by_precompose_gate(tmp_path: Path) -> None:
    png = _write_png(tmp_path / "assets" / "asset_0.png")
    cp = _cp(
        "compose",
        project_dir=str(tmp_path),
        timeline=_tiny_timeline(),
        assets=[{"path": str(png)}],
        promise_type="motion_led",  # a static image timeline cannot satisfy a motion-led promise
    )
    res = compose_handler(cp)
    assert not res.ok and "pre-compose gate" in res.message
    assert cp.data["compose"]["blockers"]
    assert not (tmp_path / "renders" / "final.mp4").exists()  # blocked before rendering


def test_compose_blocked_when_ffmpeg_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handlers.shutil, "which", lambda _name: None)
    cp = _cp("compose", project_dir=str(tmp_path), timeline=_gradient_timeline())
    res = compose_handler(cp)
    assert not res.ok and "ffmpeg/ffprobe not found" in res.message


def test_compose_render_failure_is_not_claimed_as_passed(tmp_path: Path) -> None:
    corrupt = tmp_path / "assets" / "asset_0.png"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not a png")
    cp = _cp(
        "compose",
        project_dir=str(tmp_path),
        timeline=_tiny_timeline(),
        assets=[{"path": str(corrupt)}],
        render_workers=1,
    )
    res = compose_handler(cp)
    assert not res.ok and "render failed" in res.message
    assert cp.data["compose"]["ok"] is False


def test_compose_no_output_file_is_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.media.render.render", lambda *_args, **_kwargs: {})
    cp = _cp("compose", project_dir=str(tmp_path), timeline=_gradient_timeline(), render_workers=1, encoder="libx264")
    res = compose_handler(cp)
    assert not res.ok and "no output file" in res.message


def test_compose_qc_failure_recorded_not_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    png = _write_png(tmp_path / "assets" / "asset_0.png")

    def bad_report(*_args: object) -> dict[str, Any]:
        raise RuntimeError("qc exploded")

    def bad_review(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("review exploded")

    monkeypatch.setattr("vicp.core.media.qc.report", bad_report)
    monkeypatch.setattr("vicp.core.self_review.self_review", bad_review)
    cp = _cp(
        "compose",
        project_dir=str(tmp_path),
        timeline=_tiny_timeline(),
        assets=[{"path": str(png)}],
        render_workers=1,
    )
    res = compose_handler(cp)
    # The render exists and is recorded, but QC/self-review failure fails the
    # stage (never present unreviewed output as success).
    assert not res.ok and "QC failed" in res.message
    assert Path(cp.data["compose"]["output"]).is_file()
    assert cp.data["qc"]["pass"] is False
    assert "qc report failed" in cp.data["qc"]["error"]
    assert "self-review failed" in cp.data["compose"]["self_review"]["issues"][0]


def test_compose_self_review_failure_blocks_after_qc_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    png = _write_png(tmp_path / "assets" / "asset_0.png")
    monkeypatch.setattr("vicp.core.media.qc.report", lambda *_a: {"pass": True, "gates": {}})

    def bad_review(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("review exploded")

    monkeypatch.setattr("vicp.core.self_review.self_review", bad_review)
    cp = _cp(
        "compose",
        project_dir=str(tmp_path),
        timeline=_tiny_timeline(),
        assets=[{"path": str(png)}],
        render_workers=1,
    )
    res = compose_handler(cp)
    assert not res.ok and "self-review failed" in res.message
    assert Path(cp.data["compose"]["output"]).is_file()


def test_timeline_asset_map_helper(tmp_path: Path) -> None:
    png = _write_png(tmp_path / "a.png")
    words = tmp_path / "words.json"
    words.write_text("{}", encoding="utf-8")
    tl = Timeline.model_validate(
        {
            "fps": 30,
            "width": 64,
            "height": 36,
            "duration_f": 30,
            "layers": [
                {"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "image", "asset": "a.png"}},
                {"id": "b", "start_f": 0, "end_f": 30, "source": {"kind": "image", "asset": str(png)}},
                {"id": "c", "start_f": 0, "end_f": 30, "source": {"kind": "image", "asset": "gone.png"}},
            ],
            "captions": {"words": "words.json"},
        }
    )
    cp = _cp(
        "x",
        assets=[{"path": str(words)}],
        asset_map={"a.png": str(png), "unused": "/nonexistent/x.png"},
    )
    mapping, missing = handlers._timeline_asset_map(cp, tl)
    assert mapping["a.png"] == str(png)
    assert mapping[str(png)] == str(png)
    assert mapping["words.json"] == str(words)
    assert missing == ["gone.png"]


def test_media_duration_helper_branches() -> None:
    assert handlers._media_duration_s({}) == 0.0
    assert handlers._media_duration_s({"format": "junk"}) == 0.0
    assert handlers._media_duration_s({"format": {"duration": "bad"}}) == 0.0
    assert handlers._media_duration_s({"format": {"duration": "1.5"}}) == 1.5
    assert handlers._parse_words("not-a-list") == []


# --- full explainer chain ---


def test_explainer_full_chain_real_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_searches(
        monkeypatch,
        nasa=[StockHit(source="nasa", title="One", url="https://example.com/one.png", license="PD")],
        wikimedia=[{"source": "wikimedia", "title": "Two", "url": "https://example.com/two.png", "license": "CC"}],
    )
    monkeypatch.setattr(handlers, "download", _fake_download(_png_bytes()))
    cp = _cp(
        "research",
        topic="numbers",
        project_dir=str(tmp_path),
        width=64,
        height=36,
        fps=30,
        scene_duration_s=0.5,
        script_lines=["One fish", "Two fish"],
        render_workers=1,
    )
    for handler in (
        research_handler,
        proposal_handler,
        script_handler,
        scene_plan_handler,
        assets_handler,
        edit_handler,
    ):
        res = handler(cp)
        assert res.ok, (handler.__name__, res.message)
    Timeline.model_validate(cp.data["timeline"])
    res = compose_handler(cp)
    assert res.ok, res.message
    out = Path(cp.data["compose"]["output"])
    assert out.is_file() and out.name == "final.mp4"
    assert media_ffmpeg.probe(FP, out)["streams"]


# --- clip_factory: real scene detection ---


def test_clip_ingest_real_scene_detect_and_rank_cut(tmp_path: Path) -> None:
    clip = _two_color_clip(tmp_path / "long.mp4")
    cp = _cp("ingest", source=str(clip))
    res = clip_ingest_handler(cp)
    assert res.ok, res.message
    ingest = cp.data["ingest"]
    assert ingest["duration_s"] == pytest.approx(2.0, abs=0.2)
    assert ingest["scenes"] >= 1
    # tail completion: last scene ends at the probed duration, not the last cut
    assert ingest["scene_list"][-1]["end"] == pytest.approx(ingest["duration_s"], abs=0.2)

    assert clip_rank_handler(cp).ok
    candidates = cp.data["rank"]["candidates"]
    assert candidates and all("start" in c and "end" in c for c in candidates)
    assert clip_cut_handler(cp).ok
    clips = cp.data["cut"]["clips"]
    assert clips[0]["start"] == ingest["scene_list"][candidates[0]["id"]]["start"]


def test_clip_ingest_patched_detection_tail_variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = _two_color_clip(tmp_path / "long.mp4")

    monkeypatch.setattr(
        handlers,
        "detect_scenes",
        lambda _path, _threshold=0.3: SceneDetection(scenes=[Scene(0.0, 5.0)]),
    )
    cp = _cp("ingest", source=str(clip))
    assert clip_ingest_handler(cp).ok
    assert cp.data["ingest"]["scene_list"] == [{"start": 0.0, "end": 5.0}]  # covers duration: no tail append

    monkeypatch.setattr(handlers, "detect_scenes", lambda _path, _threshold=0.3: SceneDetection(scenes=[]))
    cp2 = _cp("ingest", source=str(clip))
    assert clip_ingest_handler(cp2).ok
    assert len(cp2.data["ingest"]["scene_list"]) == 1  # whole file as one scene

    blocked = clip_ingest_handler(_cp("ingest", source=str(tmp_path / "missing.mp4")))
    assert not blocked.ok and "scene detection" in blocked.message

    rank_blocked = clip_rank_handler(_cp("rank", rank_limit=1))
    assert not rank_blocked.ok
    cut_blocked = clip_cut_handler(_cp("cut"))
    assert not cut_blocked.ok


def test_clip_caption_requires_real_words() -> None:
    blocked = clip_caption_handler(_cp("caption", cut={"clips": [{"id": 0}]}))
    assert not blocked.ok and "word timings" in blocked.message

    text_only = clip_caption_handler(
        _cp("caption", transcript=[{"text": "spoken words without timings"}], cut={"clips": [{"id": 0}]})
    )
    assert not text_only.ok  # segments without word timings are not captions

    cp = _cp(
        "caption",
        words=[{"w": "Hi", "start": 0.0, "end": 0.5}],
        cut={"clips": [{"id": 3}]},
    )
    assert clip_caption_handler(cp).ok
    assert cp.data["caption"]["words"][0]["w"] == "Hi"
    assert cp.data["caption"]["clips"] == [{"id": 3}]


# --- podcast: real audio analysis ---


def test_podcast_transcribe_real_audio_analysis(media: dict[str, Path]) -> None:
    cp = _cp("transcribe", source=str(media["tone"]))
    res = podcast_transcribe_handler(cp)
    assert res.ok, res.message
    assert cp.data["transcribe"]["lufs"] is not None
    assert cp.data["transcribe"]["duration_s"] == pytest.approx(1.0, abs=0.3)

    missing = podcast_transcribe_handler(_cp("transcribe", source="/nonexistent/pod.mp3"))
    assert not missing.ok and "audio analysis" in missing.message


def test_podcast_transcribe_corrupt_file_blocked(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"definitely not audio")
    res = podcast_transcribe_handler(_cp("transcribe", source=str(bad)))
    assert not res.ok and "audio analysis failed" in res.message
    assert cp_data_errors(res)


def cp_data_errors(res: Any) -> bool:
    return bool(res.data and res.data["transcribe"]["errors"])


def test_podcast_highlights_selects_from_real_ranges(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handlers, "detect_silence", lambda path: [])
    cp = _cp("highlights", source=str(media["tone"]))
    assert podcast_highlights_handler(cp).ok
    assert cp.data["highlights"] and cp.data["highlights"][0]["start"] == 0.0
    assert podcast_selects_handler(cp).ok
    assert cp.data["selects"][0]["id"] == cp.data["highlights"][0]["id"]

    assert not podcast_selects_handler(_cp("selects")).ok
    assert not podcast_highlights_handler(_cp("highlights", source="/nonexistent/x.mp3")).ok


# --- documentary montage ---


def test_documentary_corpus_search_select_real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    cp = _cp("corpus", corpus_dir=tmp_path)
    assert documentary_montage_corpus_handler(cp).ok
    assert cp.data["corpus"]["clips"] == 1  # only media files counted

    no_dir = documentary_montage_corpus_handler(_cp("corpus"))
    assert no_dir.ok  # listing searchable sources is planning, honestly labeled
    assert no_dir.data["corpus"]["clips"] == 0

    assert not documentary_montage_corpus_handler(_cp("corpus", corpus_dir=str(tmp_path / "missing"))).ok
    assert not documentary_montage_corpus_handler(_cp("corpus", corpus_dir=tmp_path / "a.mp4")).ok
    assert not documentary_montage_corpus_handler(_cp("corpus", corpus_dir=123)).ok

    _patch_searches(
        monkeypatch,
        nasa=[StockHit(source="nasa", title="Salt", url="https://example.com/salt.jpg", license="PD")],
        wikimedia=[],
    )
    cp2 = _cp("search", topic="salt")
    assert documentary_montage_search_handler(cp2).ok
    assert cp2.data["search"]["count"] == 1
    assert documentary_montage_select_handler(cp2).ok
    assert cp2.data["select"] == [{"id": 0, "url": "https://example.com/salt.jpg"}]

    assert not documentary_montage_search_handler(_cp("search")).ok
    empty = _cp("select", search={"hits": []})
    assert not documentary_montage_select_handler(empty).ok
    legacy = _cp("select", search={"hits": 3})
    assert documentary_montage_select_handler(legacy).ok
    assert legacy.data["select"] == [{"id": 0}, {"id": 1}, {"id": 2}]
    assert not documentary_montage_select_handler(_cp("select")).ok


# --- minimal-honesty sweep: compose never fabricates ---

_COMPOSE_HANDLERS = [
    compose_handler,
    avatar_compose_handler,
    avatar_compose_handler2,
    cinematic_compose_handler,
    clip_compose_handler,
    podcast_compose_handler,
    screen_demo_compose_handler,
    animation_compose_handler,
    hybrid_compose_handler,
    character_animation_compose_handler,
    localization_compose_handler,
    talking_head_compose_handler,
    documentary_montage_compose_handler,
]


@pytest.mark.parametrize("handler", _COMPOSE_HANDLERS)
def test_every_compose_blocks_without_timeline(handler: Callable[[Checkpoint], Any]) -> None:
    res = handler(_cp("compose", topic="x", source="whatever.mp4"))
    assert not res.ok
    assert "blocked" in res.message
    data = res.data or {}
    assert data.get("compose", {}).get("qc") != "passed"


def test_assets_and_ingest_stages_block_without_real_inputs(media: dict[str, Path]) -> None:
    # cinematic/animation asset_gen share the real-download stage
    assert not cinematic_asset_gen_handler(_cp("asset_gen", project_dir="/tmp/x")).ok
    assert not animation_asset_gen_handler(_cp("asset_gen", project_dir="/tmp/x")).ok
    # source-analysis stages block on missing files instead of inventing counts
    assert not hybrid_source_ingest_handler(_cp("source_ingest", source="/nonexistent/f.mp4")).ok
    assert not hybrid_support_visuals_handler(_cp("support_visuals")).ok
    assert not character_animation_assets_handler(_cp("assets", scene_plan={"scenes": [{"id": 1}]})).ok


def test_planning_handlers_label_scaffolds(media: dict[str, Path]) -> None:
    cases: list[tuple[Callable[[Checkpoint], Any], dict[str, Any], str]] = [
        (cinematic_concept_handler, {"topic": "waves"}, "concept"),
        (cinematic_storyboard_handler, {}, "storyboard"),
        (animation_storyboard_handler, {}, "storyboard"),
        (character_animation_rig_handler, {}, "rig_plan"),
        (character_animation_scene_handler, {}, "scene_plan"),
        (documentary_montage_grade_handler, {}, "grade"),
        (talking_head_grade_handler, {}, "grade"),
        (screen_demo_zoom_handler, {}, "zoom"),
        (podcast_audiogram_handler, {}, "audiogram"),
    ]
    for handler, data, key in cases:
        cp = _cp("x", **data)
        res = handler(cp)
        assert res.ok, handler.__name__
        assert cp.data[key]["scaffold"] is True, handler.__name__

    design = _cp("x", character="hero", style="ink")
    character_animation_design_handler(design)
    assert design.data["character_design"]["planned_sheet"] == "hero_sheet.svg"
    assert design.data["character_design"]["style"] == "ink"
    design_default = _cp("x")
    character_animation_design_handler(design_default)
    assert design_default.data["character_design"]["name"] == "hero"

    hybrid = _cp("x", source_ingest={"scenes": 3})
    assert hybrid_support_visuals_handler(hybrid).ok
    assert hybrid.data["support_visuals"][0]["planned_overlay"] == "overlay_0.png"
    assert "path" not in hybrid.data["support_visuals"][0]

    rig = _cp("x", scene_plan={"scenes": [{"id": 1}]}, rig_asset=str(media["head"]))
    assert character_animation_assets_handler(rig).ok
    assert rig.data["assets"][0]["path"] == str(media["head"])


def test_avatar_select_planning_branches() -> None:
    default = _cp("avatar_select")
    avatar_select_handler(default)
    assert default.data["avatar"]["scaffold"] is True

    by_id = _cp("avatar_select", avatar_id="a9")
    avatar_select_handler(by_id)
    assert by_id.data["avatar"]["id"] == "a9"
    assert by_id.data["avatar"]["scaffold"] is False

    provided = _cp("avatar_select", avatar={"id": "a10", "voice_id": "v2", "style": "casual"})
    avatar_select_handler(provided)
    assert provided.data["avatar"] == {
        "id": "a10",
        "voice_id": "v2",
        "style": "casual",
        "scaffold": False,
        "note": "selection plan only; no avatar provider was called",
    }

    script = _cp("script", topic="AI")
    avatar_script_handler(script)
    assert script.data["script"]["scaffold"] is True


def test_avatar_voice_lipsync_require_real_files(media: dict[str, Path]) -> None:
    voice = _cp("voice", voice_clips=[str(media["tone"]), "/nonexistent/skipped.wav"])
    assert avatar_voice_handler(voice).ok
    assert voice.data["voice"]["clips"] == [str(media["tone"])]

    assert not avatar_voice_handler(_cp("voice")).ok
    assert not avatar_voice_handler(_cp("voice", voice_clips=["/nonexistent/only.wav"])).ok

    lips = _cp("lip_sync", avatar_video=str(media["clip"]))
    assert avatar_lipsync_handler(lips).ok
    assert lips.data["lip_sync"]["video"] == str(media["clip"])
    assert "not rendered" in lips.data["lip_sync"]["note"]
    assert not avatar_lipsync_handler(_cp("lip_sync")).ok


def test_avatar_artifact_handlers_real_plan_validation(media: dict[str, Path]) -> None:
    select = _cp("avatar_select")
    assert avatar_select_handler2(select).ok
    assert select.data["avatar"]["provider"] == "unspecified"
    assert select.data["avatar"]["scaffold"] is True

    voice = _cp("voice", tts_clips=[str(media["tone"])])
    assert avatar_voice_handler2(voice).ok

    clips_cp = _cp(
        "lip_sync",
        voice={"clips": [str(media["tone"])]},
        avatar={"id": "a1"},
        duration_f=60,
    )
    res = avatar_lipsync_handler2(clips_cp)
    assert res.ok, res.message
    assert clips_cp.data["lip_sync"]["valid"] is True
    assert clips_cp.data["lip_sync"]["audio_asset"] == str(media["tone"])

    assert not avatar_lipsync_handler2(_cp("lip_sync")).ok
    stale = _cp("lip_sync", voice={"clips": ["/nonexistent/vo.wav"]})
    assert not avatar_lipsync_handler2(stale).ok


def test_character_qa_derived_from_stage_validity() -> None:
    passing = _cp(
        "qa",
        character_design={"id": "c1", "valid": True},
        rig={"valid": True},
        actions={"valid": True},
    )
    res = character_qa_handler(passing)
    assert res.ok and passing.data["character_qa"]["verdict"] == "pass"

    failing = _cp(
        "qa",
        character_design={"id": "c1", "valid": True},
        actions={"valid": False},
    )
    res2 = character_qa_handler(failing)
    assert not res2.ok and failing.data["character_qa"]["verdict"] == "fail"

    empty = character_qa_handler(_cp("qa"))
    assert empty.ok  # no recorded stage results to contradict


# --- localization / talking head / screen demo ---


def test_localization_transcript_translate_tts_lipsync(media: dict[str, Path]) -> None:
    provided = _cp("transcribe", transcript=[{"text": "hola", "start": 0.0, "end": 1.0}])
    assert localization_transcribe_handler(provided).ok
    assert provided.data["transcribe"]["count"] == 1

    analyzed = _cp("transcribe", source=str(media["tone"]))
    res = localization_transcribe_handler(analyzed)
    assert not res.ok and "STT not run" in res.message
    assert analyzed.data["transcribe"]["audio_analysis"]["lufs"] is not None

    assert not localization_transcribe_handler(_cp("transcribe")).ok

    translate = _cp(
        "translate",
        transcript={"segments": [{"text": "hola"}]},
        translations=["hello"],
        target_language="en",
    )
    assert localization_translate_handler(translate).ok
    assert translate.data["translate"]["segments"] == 1
    assert not localization_translate_handler(_cp("translate")).ok

    tts = _cp("tts", tts_clips=[str(media["tone"])])
    assert localization_tts_handler(tts).ok
    assert tts.data["tts"]["clips"] == [str(media["tone"])]
    assert not localization_tts_handler(_cp("tts")).ok

    lips = _cp("lipsync", dubbed_video=str(media["clip"]))
    assert localization_lipsync_handler(lips).ok
    assert lips.data["lipsync"]["video"] == str(media["clip"])


def test_localization_lipsync_renders_locally(tmp_path: Path, media: dict[str, Path]) -> None:
    cp = _cp(
        "lipsync",
        avatar_image=str(media["head"]),
        dubbed_audio=str(media["tone"]),
        project_dir=str(tmp_path),
        fps=12,
    )
    assert localization_lipsync_handler(cp).ok
    assert cp.data["lipsync"]["model"] == "lipsync-2d" and cp.data["lipsync"]["frames"] >= 12
    out = Path(cp.data["lipsync"]["video"])
    assert out.is_file() and out.stat().st_size > 0
    # Without a destination the local engine blocks instead of guessing one.
    no_dir = _cp("lipsync", avatar_image=str(media["head"]), dubbed_audio=str(media["tone"]))
    assert not localization_lipsync_handler(no_dir).ok


def test_localization_lipsync_blocks_without_ffmpeg(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    cp = _cp("lipsync", avatar_image=str(media["head"]), dubbed_audio=str(media["tone"]), project_dir=str(tmp_path))
    assert not localization_lipsync_handler(cp).ok


def test_localization_lipsync_reports_render_errors(tmp_path: Path, media: dict[str, Path]) -> None:
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    cp = _cp("lipsync", avatar_image=str(bad), dubbed_audio=str(media["tone"]), project_dir=str(tmp_path))
    result = localization_lipsync_handler(cp)
    assert not result.ok and "local lip-sync failed" in result.message


def test_localization_mt_runs_when_engine_available(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_translate(texts: list[str], source: str, target: str) -> list[str]:
        seen.update(texts=texts, source=source, target=target)
        return [f"[{target}] {text}" for text in texts]

    monkeypatch.setattr(handlers, "translate_segments", fake_translate)
    cp = _cp(
        "translate",
        transcript={"segments": [{"text": "hola"}, {"text": "mundo"}, "junk", {"start": 1}]},
        source_language="es",
        target_language="en",
    )
    res = localization_translate_handler(cp)
    assert res.ok and seen == {"texts": ["hola", "mundo"], "source": "es", "target": "en"}
    assert cp.data["translate"]["translations"] == ["[en] hola", "[en] mundo"]
    assert cp.data["translate"]["segments"] == 4  # segment count is the transcript's, not the texts'


def test_localization_mt_unavailable_blocks_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handlers, "translate_segments", lambda texts, source, target: None)
    cp = _cp("translate", transcript=[{"text": "hola"}], target_language="en")
    res = localization_translate_handler(cp)
    assert not res.ok and "no MT engine/language pair available" in res.message
    assert "translate" not in cp.data


def test_talking_head_selects_and_captions(media: dict[str, Path]) -> None:
    cp = _cp(
        "transcribe",
        transcript=[
            {"text": "first point", "start": 0.0, "end": 2.0, "words": [{"w": "first", "start": 0.0, "end": 0.5}]},
            "second point as plain text",
        ],
    )
    assert talking_head_transcribe_handler(cp).ok
    assert talking_head_selects_handler(cp).ok
    selects = cp.data["selects"]
    assert selects[0]["text"] == "first point" and selects[1]["text"] == "second point as plain text"
    assert not talking_head_selects_handler(_cp("selects")).ok

    assert talking_head_captions_handler(cp).ok
    assert cp.data["captions"]["words"][0]["w"] == "first"
    assert not talking_head_captions_handler(_cp("captions")).ok

    grade = _cp("grade", grade_look="warm", lut="warm.ctf")
    talking_head_grade_handler(grade)
    assert grade.data["grade"]["look"] == "warm" and grade.data["grade"]["lut"] == "warm.ctf"


def test_screen_demo_capture_cut_captions(media: dict[str, Path]) -> None:
    blocked = screen_demo_capture_handler(_cp("capture", url="https://example.com"))
    assert not blocked.ok and "capture is not executed" in blocked.message

    captured = _cp("capture", source=str(media["clip"]))
    assert screen_demo_capture_handler(captured).ok
    assert captured.data["capture"]["duration_s"] == pytest.approx(1.0, abs=0.3)
    assert captured.data["capture"]["frames"] == 30

    via_file = _cp("capture", capture_file=str(media["tone"]))
    assert screen_demo_capture_handler(via_file).ok

    cut = _cp("cut", source=str(media["clip"]))
    assert screen_demo_cut_handler(cut).ok
    assert cut.data["cut"]["kept_s"] > 0
    assert not screen_demo_cut_handler(_cp("cut")).ok

    captions = _cp("captions", words=[{"w": "Click", "start": 0.0, "end": 0.4}])
    assert screen_demo_captions_handler(captions).ok
    assert captions.data["captions"]["style"] == "step_chips"
    assert not screen_demo_captions_handler(_cp("captions")).ok


def test_cinematic_and_animation_research_real(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_searches(
        monkeypatch,
        nasa=[StockHit(source="nasa", title="Wave", url="https://example.com/w.jpg", license="PD")],
        wikimedia=[],
    )
    cinematic = _cp("research", topic="waves")
    assert cinematic_research_handler(cinematic).ok
    assert cinematic.data["research"]["references"][0]["title"] == "Wave"
    assert not cinematic_research_handler(_cp("research")).ok

    animation = _cp("research", topic="waves")
    assert animation_research_handler(animation).ok
    assert animation.data["research"]["scaffold"] is True
    assert animation.data["research"]["hits"][0]["url"].endswith("w.jpg")
    assert not animation_research_handler(_cp("research")).ok


def test_podcast_audiogram_format_override() -> None:
    cp = _cp("audiogram", audiogram_format="9:16")
    podcast_audiogram_handler(cp)
    assert cp.data["audiogram"]["format"] == "9:16"


# --- polish / analysis honesty on missing sources ---


def test_polish_audio_mix_provided_tracks_not_scaffold() -> None:
    cp = _cp("audio_mix", audio_tracks=[{"path": "real.wav", "gain_db": -3.0}])
    assert audio_mix_handler(cp).ok
    assert cp.data["audio_mix"]["scaffold"] is False
    assert "amix" in cp.data["audio_mix"]["filter"]


def test_silence_cut_real_source_and_missing_blocked(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handlers, "detect_silence", lambda path: [{"start": 0.1, "end": 0.2}])
    cp = _cp("silence_cut", source=str(media["tone"]), duration_s=1.0)
    assert silence_cut_handler(cp).ok
    kept = cp.data["silence_cut"]["kept_ranges"]
    assert kept[0][0] == 0.0 and kept[0][1] == pytest.approx(0.1)

    blocked = silence_cut_handler(_cp("silence_cut", source="/nonexistent/x.wav", duration_s=1.0))
    assert not blocked.ok and "source not found" in blocked.message


def test_analysis_handlers_block_on_missing_source(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        handlers,
        "detect_scenes",
        lambda _path, _threshold=0.3: SceneDetection(scenes=[Scene(0.0, 1.0), Scene(1.0, 2.0)]),
    )
    monkeypatch.setattr(
        handlers,
        "analyze_audio",
        lambda path: AudioAnalysis(
            lufs=-14.0, true_peak_db=-1.5, lra=0.0, clipping=False, silence_ratio=0.0, errors=[], ok=True
        ),
    )
    scenes_cp = _cp("scenes", source=str(media["clip"]))
    assert analyze_scenes_handler(scenes_cp).ok
    assert scenes_cp.data["scenes"]["count"] == 2

    audio_cp = _cp("audio_analysis", source=str(media["tone"]))
    assert analyze_audio_handler(audio_cp).ok
    assert audio_cp.data["audio_analysis"]["lufs"] == -14.0

    assert not analyze_scenes_handler(_cp("scenes", source="/nonexistent/x.mp4")).ok
    missing_audio = analyze_audio_handler(_cp("audio_analysis", source="/nonexistent/x.mp3"))
    assert not missing_audio.ok
    assert missing_audio.data["audio_analysis"]["ok"] is False


def test_research_web_hits_are_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_searches(monkeypatch, nasa=[], wikimedia=[])
    seen: list[list[str]] = []

    def fake_site(_query: str, *, sources: list[str], limit: int) -> dict[str, Any]:
        seen.append(list(sources))
        return {
            "ok": True,
            "hits": [
                {"title": "A", "url": "https://same.example", "snippet": "", "engine": "youtube"},
                {"title": "B", "url": "https://other.example", "snippet": "", "engine": "reddit"},
            ],
        }

    monkeypatch.setattr(handlers, "site_research", fake_site)
    monkeypatch.setattr(
        handlers,
        "web_research",
        lambda _q, base_url=None, limit=5, engines=None: {
            "ok": True,
            "hits": [{"title": "A again", "url": "https://same.example", "snippet": "", "engine": "bing"}],
        },
    )
    cp = _cp("research", topic="earth", web_sources=["youtube", "youtube", "reddit"], searxng_url="https://s.example")
    assert research_handler(cp).ok
    assert seen == [["youtube", "reddit"]]  # duplicate source names collapse
    assert [hit["url"] for hit in cp.data["research"]["web_hits"]] == ["https://same.example", "https://other.example"]


def test_grade_handlers_apply_color_grade() -> None:
    from vicp.core.pipelines.handlers import documentary_montage_grade_handler, talking_head_grade_handler
    from vicp.core.schemas import Timeline

    cp = _cp(
        "grade",
        timeline={
            "duration_f": 10,
            "layers": [{"id": "a", "start_f": 0, "end_f": 10, "source": {"kind": "text", "text": "x"}}],
        },
    )
    result = documentary_montage_grade_handler(cp)
    assert result.ok and cp.data["grade"]["scaffold"] is False and cp.data["grade"]["layers"] == 1
    Timeline.model_validate(cp.data["timeline"])  # the graded timeline stays valid
    effect = cp.data["timeline"]["layers"][0]["effects"][0]
    assert effect["name"] == "color_grade" and effect["params"]["gamma"] == 1.1

    overridden = _cp(
        "grade",
        grade_gamma=2.0,
        timeline={
            "duration_f": 5,
            "layers": [{"id": "b", "start_f": 0, "end_f": 5, "source": {"kind": "text", "text": "y"}}],
        },
    )
    documentary_montage_grade_handler(overridden)
    assert overridden.data["timeline"]["layers"][0]["effects"][0]["params"]["gamma"] == 2.0

    plan = talking_head_grade_handler(_cp("grade"))
    assert plan.ok and plan.data["grade"]["scaffold"] is True and plan.data["grade"]["look"] == "cinematic"

    # Malformed timeline entries are skipped, never crash the stage.
    garbage = _cp(
        "grade",
        timeline={"duration_f": 5, "layers": ["x", {"id": "c", "start_f": 0, "end_f": 5, "effects": "bad"}]},
    )
    documentary_montage_grade_handler(garbage)
    assert garbage.data["grade"]["layers"] == 0 and garbage.data["grade"]["scaffold"] is True
