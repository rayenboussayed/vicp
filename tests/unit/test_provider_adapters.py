"""Tests for provider adapters."""

from __future__ import annotations

from vicp.core.providers import ProviderSpec, select_provider
from vicp.core.providers.adapters import VIDEO_PROVIDERS, all_providers, providers_for


def test_all_providers() -> None:
    ps = all_providers()
    assert len(ps) >= 20
    assert all(isinstance(p, ProviderSpec) for p in ps)
    names = [p.name for p in ps]
    assert len(names) == len(set(names))


def test_video_provider_catalog_reaches_the_openmontage_target() -> None:
    """#51 asks for 20+ video-generation providers; each is a distinct, sane descriptor."""
    assert len(VIDEO_PROVIDERS) >= 20
    names = [p.name for p in VIDEO_PROVIDERS]
    assert len(names) == len(set(names))
    assert {
        "luma",
        "pika",
        "sora",
        "vidu",
        "hunyuan",
        "cogvideo",
        "ltx",
        "mochi",
        "wan",
    } <= set(names)
    for spec in VIDEO_PROVIDERS:
        assert "video_gen" in spec.capabilities
        assert 0.0 <= spec.quality <= 1.0
        assert 0.0 <= spec.continuity <= 1.0
        assert spec.cost_per_unit >= 0.0
        assert spec.latency_ms > 0


def test_providers_for_video() -> None:
    cands = providers_for("video_gen")
    assert len(cands) >= 5
    r = select_provider("video_gen", cands, required_capabilities={"video_gen"})
    assert r is not None
    assert r.provider in {p.name for p in cands}


def test_image_provider_catalog_expanded() -> None:
    cands = providers_for("image_gen")
    assert len(cands) >= 13
    names = {p.name for p in cands}
    assert {
        "bfl_flux",
        "grok_imagine",
        "nano_banana",
        "ideogram_v3",
        "qwen_image",
        "luma_photon",
        "stability_sd3",
        "hidream_i1",
    } <= names
    r = select_provider("image_gen", cands, required_capabilities={"image_gen"})
    assert r is not None
    assert r.provider in names


def test_tts_provider_catalog_expanded() -> None:
    cands = providers_for("tts")
    assert len(cands) >= 11
    names = {p.name for p in cands}
    assert {"cartesia", "playht", "amazon_polly", "kokoro"} <= names
    r = select_provider("tts", cands, required_capabilities={"tts"})
    assert r is not None
    assert r.provider in names


def test_music_and_sfx_provider_catalog_expanded() -> None:
    music = providers_for("music")
    assert len(music) >= 6
    names = {p.name for p in music}
    assert {"stable_audio", "lyria"} <= names
    sfx = providers_for("sfx")
    assert len(sfx) >= 2
    assert "stable_audio" in {p.name for p in sfx}
