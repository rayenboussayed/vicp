"""Film <-> timeline bridge, disabled clips, reverse playback, overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.film.convert import film_to_timeline
from vicp.core.film.models import Clip, Film, MediaFragment, Track
from vicp.core.film.parser import parse_film
from vicp.core.film.writer import timeline_to_film
from vicp.core.media import audio as audio_mod
from vicp.core.media.compositor import Compositor, _source_time
from vicp.core.overrides import OverrideStore
from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource
from vicp.core.timeline_edit import set_enabled, summary

FILM_HTML = """<!doctype html><html><head>
<meta name="viewport" content="width=640, height=360"><style></style></head><body>
<section>
<video id="v" src="assets/clip.mp4#t=2,5" at="1" speed="2" reverse="1" volume="0.5"
 style="left:64; top:36; width:320; height:180"></video>
<img id="poster" src="poster.png#t=0,3" at="0" style="left:0; top:0; width:640; height:360">
<audio id="song" src="song.wav#t=1,4" at="2" volume="0.25"></audio>
</section>
<section hidden>
<video id="hiddenv" src="h.mp4#t=0,2" at="0"></video>
<audio id="amb" src="amb.wav#t=0,2" at="0" muted></audio>
</section>
<section>
<iframe id="capt" src="" at="0.5" title="Hello"></iframe>
<iframe id="page" src="page.html" at="0"></iframe>
</section>
</body></html>"""


def test_film_to_timeline_fixture() -> None:
    tl = film_to_timeline(parse_film(FILM_HTML))
    assert (tl.fps, tl.width, tl.height) == (30, 640, 360)
    by_id = {layer.id: layer for layer in tl.layers}
    assert set(by_id) == {"v", "poster", "hiddenv", "capt"}  # iframe page without text is skipped
    video = by_id["v"]
    assert (video.start_f, video.end_f) == (30, 75)  # 1s in, (5-2)/2 s long
    assert isinstance(video.source, VideoSource)
    assert (video.source.start_s, video.source.end_s, video.source.speed, video.source.reverse) == (2.0, 5.0, 2.0, True)
    assert video.source.volume_db == pytest.approx(20 * np.log10(0.5), abs=0.01)
    assert (video.transform.x, video.transform.y) == (0.35, 0.35)
    assert (video.transform.width, video.transform.height) == (0.5, 0.5)
    assert video.enabled is True and video.z == 0
    poster = by_id["poster"]
    assert (poster.start_f, poster.end_f) == (0, 90)
    assert isinstance(poster.source, ImageSource) and poster.source.asset == "poster.png"
    assert by_id["hiddenv"].enabled is False and by_id["hiddenv"].z == 1
    capt = by_id["capt"]
    assert (capt.start_f, capt.end_f) == (15, 45)
    assert isinstance(capt.source, TextSource) and capt.source.text == "Hello"
    tracks = {track.asset: track for track in tl.audio}
    # amb.wav sits in a hidden section: disabled/hidden audio stays silent
    # (no track at all), matching disabled video layers.
    assert set(tracks) == {"song.wav"}
    song = tracks["song.wav"]
    assert (song.start_f, song.trim_start_s, song.duration_s) == (60, 1.0, 3.0)
    assert song.volume_db == pytest.approx(20 * np.log10(0.25), abs=0.01)
    assert tl.duration_f >= 90


def test_film_to_timeline_total_on_odd_input() -> None:
    long_src = "dir/" + "a" * 250
    odd_text = Clip(tag="iframe", src="", clip_id="dyn")
    odd_text.text = "dynamic"  # type: ignore[attr-defined]
    film = Film(
        width=641,
        height=359,
        tracks=[
            Track(
                clips=[
                    Clip(tag="video", src=long_src, clip_id="v", speed=100, volume=0.0, fragment=MediaFragment(0, 2)),
                    Clip(tag="audio", src="", clip_id="noasset"),
                    Clip(tag="div", src="x", clip_id="unk"),
                    Clip(tag="img", src="a.png", clip_id="dup"),
                    Clip(tag="img", src="b.png", clip_id="dup", at=2.0, width=0.0, fragment=MediaFragment(0, 2)),
                    odd_text,
                ]
            ),
            Track(clips=[Clip(tag="video", src="bad.mp4", clip_id="bad", at="bad")]),  # type: ignore[arg-type]
        ],
    )
    tl = film_to_timeline(film, assets={})
    assert (tl.width, tl.height) == (640, 358)
    by_id = {layer.id: layer for layer in tl.layers}
    assert "bad" not in by_id and "unk" not in by_id  # skipped, conversion did not raise
    assert "dup" in by_id and "dup_2" in by_id
    video = by_id["v"]
    assert isinstance(video.source, VideoSource)
    assert video.source.speed == 16.0 and video.source.volume_db == -60.0  # clamped speed, zero volume is mute
    assert len(video.source.asset) == 200
    assert isinstance(by_id["dyn"].source, TextSource) and by_id["dyn"].source.text == "dynamic"
    # Fragment-less still fills the rest of its track (later clip ends at 4s), then 1s at the end.
    assert by_id["dup"].end_f == 120
    assert tl.audio == []


def test_film_to_timeline_asset_mapping_and_defaults() -> None:
    film = parse_film('<section><video id="v" src="assets/clip.mp4#t=0,1" at="0"></video></section>')
    tl = film_to_timeline(film, assets={"assets/clip.mp4": "clip"})
    source = tl.layers[0].source
    assert isinstance(source, VideoSource) and source.asset == "clip"
    lone = film_to_timeline(Film(tracks=[Track(clips=[Clip(tag="img", src="a.png", clip_id="")])]))
    assert lone.layers[0].id.startswith("clip") and lone.layers[0].end_f == 30


def test_video_source_range_validation_and_old_payloads() -> None:
    with pytest.raises(ValidationError):
        VideoSource(asset="a.mp4", start_s=5.0, end_s=5.0)
    with pytest.raises(ValidationError):
        VideoSource(asset="a.mp4", start_s=5.0, end_s=4.0)
    assert VideoSource(asset="a.mp4", start_s=1.0, end_s=2.0).end_s == 2.0
    tl = Timeline.model_validate(
        {
            "duration_f": 30,
            "layers": [
                {"id": "v", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "a.mp4", "start_s": 1}}
            ],
        }
    )
    source = tl.layers[0].source
    assert isinstance(source, VideoSource) and source.end_s is None and source.reverse is False
    assert tl.layers[0].enabled is True


@pytest.mark.parametrize(
    ("kwargs", "t", "duration_s", "frame_s", "expected"),
    [
        ({"start_s": 2.0, "end_s": 5.0}, 0.0, 10.0, 0.0, 2.0),
        ({"start_s": 2.0, "end_s": 5.0}, 1.0, 10.0, 0.0, 3.0),
        ({"start_s": 2.0, "end_s": 5.0}, 99.0, 10.0, 0.0, 5.0),  # freezes at the range end
        ({"start_s": 2.0, "end_s": 5.0, "reverse": True}, 0.0, 10.0, 0.0, 5.0),
        ({"start_s": 2.0, "end_s": 5.0, "reverse": True}, 1.0, 10.0, 0.0, 4.0),
        ({"start_s": 2.0, "end_s": 5.0, "reverse": True}, 99.0, 10.0, 0.0, 2.0),  # freezes at the range start
        ({"start_s": 2.0, "end_s": 5.0, "reverse": True, "speed": 2.0}, 1.0, 10.0, 0.0, 3.0),
        ({"reverse": True}, 3.0, 10.0, 0.0, 7.0),
        ({}, 99.0, 10.0, 0.5, 9.5),  # asset-end freeze stays half a frame inside
        ({"start_s": 2.0, "end_s": 5.0, "loop": True}, 4.0, 10.0, 0.0, 3.0),
        ({"start_s": 2.0, "end_s": 5.0, "loop": True, "reverse": True}, 4.0, 10.0, 0.0, 4.0),
        ({"start_s": 2.0, "end_s": 3.0, "loop": True}, 1.0, 1.0, 0.0, 1.0),  # empty span: freeze at asset end
        ({"start_s": 2.0, "loop": True}, 4.0, 10.0, 0.0, 6.0),  # legacy whole-asset wrap, no drift
        ({"start_s": 2.0, "loop": True}, 8.0, 10.0, 0.0, 0.0),  # legacy wrap point is exact
        ({"start_s": 12.0}, 0.0, 10.0, 0.5, 9.5),  # start past EOF freezes inside the asset
        ({"reverse": True, "loop": True}, 3.0, 10.0, 0.5, 6.5),  # reverse loop wraps from asset end
        ({"reverse": True, "loop": True}, 0.0, 0.4, 0.5, 0.0),  # degenerate asset: top <= 0
        ({"loop": True}, 1.0, 0.0, 0.0, 0.0),  # zero-duration asset
    ],
)
def test_source_time_mapping(
    kwargs: dict[str, Any], t: float, duration_s: float, frame_s: float, expected: float
) -> None:
    src = VideoSource(asset="a.mp4", **kwargs)
    assert _source_time(t, src, duration_s, frame_s) == pytest.approx(expected)


def _shape_layer(**extra: Any) -> dict[str, Any]:
    return {
        "id": "sq",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "shape", "shape": "rect", "width": 0.5, "height": 0.5, "color": "#ffffff"},
    } | extra


def test_disabled_layer_renders_as_background_only() -> None:
    def no_assets(ref: str) -> Path:
        raise KeyError(ref)

    base = {"width": 320, "height": 180, "duration_f": 30, "background": "#000000"}
    disabled = Timeline.model_validate({**base, "layers": [_shape_layer(enabled=False)]})
    enabled_tl = Timeline.model_validate({**base, "layers": [_shape_layer()]})
    plain = Timeline.model_validate({**base, "layers": []})
    off = Compositor(disabled, no_assets).frame(10)
    on = Compositor(enabled_tl, no_assets).frame(10)
    assert np.array_equal(off, Compositor(plain, no_assets).frame(10)) and not off.any()
    assert on.any()
    re_enabled = set_enabled(disabled, "sq", True)
    assert re_enabled.layers[0].enabled is True and re_enabled.layers[0].z == 0
    assert summary(set_enabled(disabled, "sq", False))["layers"][0]["enabled"] is False


def _ramp() -> np.ndarray:
    return np.stack([np.linspace(0, 1, 1000, dtype=np.float32)] * 2, axis=1)


@pytest.fixture
def fake_decode(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {"calls": []}

    def decode(_ff: str, _path: Path, **kwargs: Any) -> np.ndarray:
        calls["calls"].append(kwargs)
        return _ramp()

    monkeypatch.setattr(audio_mod.ffmpeg, "decode_audio", decode)
    monkeypatch.setattr(audio_mod.ffmpeg, "has_audio", lambda *a, **k: True)
    monkeypatch.setattr(audio_mod.ffmpeg, "probe", lambda *a, **k: {"format": {"duration": "12.0"}})
    return calls


def _video_layer_tl(end_f: int = 60, **source: Any) -> Timeline:
    layer = {"id": "v", "start_f": 0, "end_f": end_f, "source": {"kind": "video", "asset": "c.mp4", **source}}
    return Timeline.model_validate({"fps": 30, "width": 64, "height": 36, "duration_f": 60, "layers": [layer]})


def test_video_layer_audio_reverse_within_range(fake_decode: dict[str, Any]) -> None:
    tl = _video_layer_tl(start_s=1.0, end_s=3.0, reverse=True)
    rendered = audio_mod.render_video_layer_audio(tl, tl.layers[0], lambda r: Path("/x"), "ffmpeg", "ffprobe")
    assert rendered is not None
    samples, _start = rendered
    assert np.array_equal(samples, _ramp()[::-1])
    assert fake_decode["calls"][0]["start_s"] == 1.0 and fake_decode["calls"][0]["duration_s"] == 2.0


def test_video_layer_audio_reverse_without_end_and_speed(fake_decode: dict[str, Any]) -> None:
    resolve = lambda r: Path("/x")
    tl = _video_layer_tl(start_s=0.5, reverse=True, end_f=30)
    rendered = audio_mod.render_video_layer_audio(tl, tl.layers[0], resolve, "ffmpeg", "ffprobe")
    assert rendered is not None
    samples, _ = rendered
    assert np.array_equal(samples, _ramp()[::-1])
    # Reverse without end_s plays the asset tail (probed 12 s) backwards:
    # decode [11, 12] for a 1 s request, not [0.5, 1.5] forwards flipped.
    assert fake_decode["calls"][0]["start_s"] == 11.0 and fake_decode["calls"][0]["duration_s"] == 1.0
    fast = _video_layer_tl(start_s=1.0, end_s=3.0, reverse=True, speed=2.0, end_f=30)
    rendered_fast = audio_mod.render_video_layer_audio(fast, fast.layers[0], resolve, "ffmpeg", "ffprobe")
    assert rendered_fast is not None
    sped, _ = rendered_fast
    assert sped is not None and len(sped) == 500 and sped[-1, 0] < sped[0, 0]


def test_video_layer_audio_forward_caps_at_range_end(fake_decode: dict[str, Any]) -> None:
    # 10 s layer over a [1, 3] source range: decode only the 2 s range (the
    # picture freezes at the range end; the tail stays silent).
    tl = _video_layer_tl(start_s=1.0, end_s=3.0, end_f=300)
    rendered = audio_mod.render_video_layer_audio(tl, tl.layers[0], lambda r: Path("/x"), "ffmpeg", "ffprobe")
    assert rendered is not None
    assert fake_decode["calls"][0]["start_s"] == 1.0 and fake_decode["calls"][0]["duration_s"] == 2.0


def test_disabled_video_layer_has_no_audio(fake_decode: dict[str, Any]) -> None:
    tl = _video_layer_tl()
    tl = tl.model_copy(update={"layers": [tl.layers[0].model_copy(update={"enabled": False})]})
    assert audio_mod.render_video_layer_audio(tl, tl.layers[0], lambda r: Path("/x"), "ffmpeg", "ffprobe") is None
    assert fake_decode["calls"] == []
    mixed = audio_mod.mix(tl, lambda r: Path("/x"), "ffmpeg", "ffprobe")
    assert mixed.shape == (2 * audio_mod.SR, 2) and not np.abs(mixed).any()


def _roundtrip_timeline() -> Timeline:
    return Timeline.model_validate(
        {
            "fps": 30,
            "width": 640,
            "height": 360,
            "duration_f": 90,
            "layers": [
                {
                    "id": "v",
                    "start_f": 30,
                    "end_f": 75,
                    "z": 2,
                    "source": {
                        "kind": "video",
                        "asset": "clip.mp4",
                        "start_s": 2,
                        "end_s": 5,
                        "speed": 2,
                        "reverse": True,
                        "volume_db": -6,
                    },
                    "transform": {"x": 0.35, "y": 0.35, "width": 0.5, "height": 0.5, "rotation": 15},
                },
                {
                    "id": "vid2",
                    "start_f": 0,
                    "end_f": 30,
                    "z": 1,
                    "source": {"kind": "video", "asset": "plain.mp4", "audio": False},
                },
                {
                    "id": "poster",
                    "start_f": 0,
                    "end_f": 90,
                    "z": 3,
                    "source": {"kind": "image", "asset": "poster.png"},
                    "transform": {"width": 1.0, "height": 1.0},
                },
                {"id": "capt", "start_f": 15, "end_f": 45, "source": {"kind": "text", "text": "Hello <World>"}},
                {
                    "id": "off",
                    "start_f": 0,
                    "end_f": 30,
                    "enabled": False,
                    "source": {"kind": "image", "asset": "off.png"},
                },
                {"id": "colr", "start_f": 0, "end_f": 30, "source": {"kind": "color", "color": "#ff0000"}},
            ],
            "audio": [
                {"asset": "song.wav", "start_f": 60, "trim_start_s": 1, "duration_s": 3, "volume_db": -12},
                {"asset": "amb.wav", "start_f": 0, "duration_s": 2, "volume_db": -60},
                {"asset": "bed.wav", "start_f": 0},
            ],
        }
    )


def test_timeline_film_round_trip() -> None:
    tl = _roundtrip_timeline()
    html = timeline_to_film(tl)
    assert html == timeline_to_film(tl)  # deterministic
    # Colour layers have no film representation: skipped, but the drop leaves a trace.
    assert "<!-- vicp: skipped color layer colr -->" in html
    assert 'id="off"' in html and "disabled" in html
    back = film_to_timeline(parse_film(html))
    by_id = {layer.id: layer for layer in back.layers}
    assert set(by_id) == {"v", "vid2", "poster", "capt", "off"}
    video = by_id["v"]
    assert (video.start_f, video.end_f) == (30, 75)
    assert isinstance(video.source, VideoSource)
    assert (video.source.start_s, video.source.end_s, video.source.speed, video.source.reverse) == (2.0, 5.0, 2.0, True)
    assert video.source.volume_db == pytest.approx(-6, abs=0.1)
    assert (video.transform.x, video.transform.y) == (0.35, 0.35)
    assert (video.transform.width, video.transform.height) == (0.5, 0.5)
    assert video.transform.rotation == 15
    plain = by_id["vid2"]
    assert isinstance(plain.source, VideoSource) and plain.source.audio is False and plain.source.end_s == 1.0
    assert (by_id["poster"].start_f, by_id["poster"].end_f) == (0, 90)
    assert by_id["off"].enabled is False
    capt = by_id["capt"]
    assert isinstance(capt.source, TextSource) and capt.source.text == "Hello <World>"
    audio = {track.asset: track for track in back.audio}
    assert set(audio) == {"song.wav", "amb.wav", "bed.wav"}
    assert audio["song.wav"].start_f == 60 and audio["song.wav"].volume_db == pytest.approx(-12, abs=0.1)
    assert audio["amb.wav"].volume_db == -60.0  # muted survives as -60 dB
    assert audio["bed.wav"].start_f == 0


def test_overrides_apply_to_timeline_model_and_dict(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "ov.json")
    store.set(
        "t",
        {"x": 0.25, "translate": [0.1, 0.9], "scale": -1.0, "opacity": 2.0, "text": "new", "enabled": False},
    )
    store.set("s", {"transform": {"scale": 2.0, "rotation": 30.0, "y": True, "bogus": "x"}, "text": 5, "enabled": "no"})
    tl = Timeline.model_validate(
        {
            "duration_f": 30,
            "layers": [
                {"id": "t", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "old"}},
                {
                    "id": "s",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "shape", "shape": "rect", "width": 0.2, "height": 0.2, "color": "#ffffff"},
                },
            ],
        }
    )
    applied = store.apply(tl)
    assert isinstance(applied, Timeline) and tl.layers[0].transform.x == 0.5  # base untouched
    text_layer, shape_layer = applied.layers
    assert text_layer.enabled is False and text_layer.transform.scale == 0.0 and text_layer.transform.opacity == 1.0
    assert (text_layer.transform.x, text_layer.transform.y) == (0.1, 0.9)
    assert isinstance(text_layer.source, TextSource) and text_layer.source.text == "new"
    assert shape_layer.enabled is True  # non-bool enabled ignored
    assert (shape_layer.transform.scale, shape_layer.transform.rotation, shape_layer.transform.y) == (2.0, 30.0, 0.5)
    as_dict = store.apply(tl.model_dump())
    assert isinstance(as_dict, dict) and as_dict["layers"][0]["enabled"] is False
    legacy = store.apply({"clips": {"t": {"volume": 1.0}}})
    assert isinstance(legacy, dict) and legacy["clips"]["t"]["text"] == "new"  # legacy clips merge is unchanged
    assert store.apply({"clips": {"t": 5}}) == {"clips": {"t": 5}}
    assert store.apply({"other": 1}) == {"other": 1}


def test_overrides_tolerate_malformed_store(tmp_path: Path) -> None:
    path = tmp_path / "ov.json"
    store = OverrideStore(path)
    layer = {"id": "t", "start_f": 0, "end_f": 30, "source": {"kind": "color", "color": "#ff0000"}}
    tl = Timeline.model_validate({"duration_f": 30, "layers": [layer]})
    path.write_text(json.dumps({"t": 5}), encoding="utf-8")
    assert store.get("t") == {}
    assert store.apply(tl).layers[0].id == "t"  # non-mapping override entry is ignored
    path.write_text("[1, 2]", encoding="utf-8")
    assert store.read() == {}
    path.write_text("not json", encoding="utf-8")
    assert store.apply(tl).layers[0].id == "t"
    path.write_text(json.dumps({"t": {"transform": "bad", "translate": "bad"}}), encoding="utf-8")
    applied = store.apply(tl)
    assert applied.layers[0].transform.x == 0.5


def test_layer_defaults() -> None:
    layer = Layer(id="a", start_f=0, end_f=10, source=ImageSource(asset="a.png"))
    assert layer.enabled is True


def test_round_trip_preserves_loop_and_text_durations() -> None:
    # dur= carries the layer length the source fragment cannot express:
    # a 20 s looping layer over a 2 s range, and a 10 s text layer.
    tl = Timeline.model_validate(
        {
            "fps": 30,
            "width": 640,
            "height": 360,
            "duration_f": 600,
            "layers": [
                {
                    "id": "loopv",
                    "start_f": 0,
                    "end_f": 600,
                    "source": {"kind": "video", "asset": "c.mp4", "start_s": 0, "end_s": 2, "loop": True},
                },
                {"id": "cap", "start_f": 0, "end_f": 300, "source": {"kind": "text", "text": "long caption"}},
            ],
        }
    )
    back = film_to_timeline(parse_film(timeline_to_film(tl)))
    by_id = {layer.id: layer for layer in back.layers}
    assert by_id["loopv"].end_f - by_id["loopv"].start_f == 600
    assert isinstance(by_id["loopv"].source, VideoSource) and by_id["loopv"].source.loop is True
    assert by_id["cap"].end_f - by_id["cap"].start_f == 300


def test_convert_skips_disabled_audio_track() -> None:
    html = (
        '<html><head><meta name="viewport" content="width=640, height=360"></head><body><section>'
        '<audio id="off" src="off.wav#t=0,4" at="0" disabled></audio>'
        '<audio id="on" src="on.wav#t=0,2" at="1"></audio>'
        "</section></body></html>"
    )
    tl = film_to_timeline(parse_film(html))
    assert [track.asset for track in tl.audio] == ["on.wav"]
    assert tl.duration_f == 120  # disabled clip still occupies its time


def test_overrides_ignore_empty_or_overlong_text(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "ov.json")
    store.set("t", {"text": ""})
    store.set("u", {"text": "x" * 5000})
    tl = Timeline.model_validate(
        {
            "duration_f": 30,
            "layers": [
                {"id": "t", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "keep"}},
                {"id": "u", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "also keep"}},
            ],
        }
    )
    applied = store.apply(tl)
    assert isinstance(applied, Timeline)
    first, second = applied.layers
    assert isinstance(first.source, TextSource) and first.source.text == "keep"
    assert isinstance(second.source, TextSource) and second.source.text == "also keep"
