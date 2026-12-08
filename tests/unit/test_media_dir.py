"""Media directory: extension classification, lookups, manifests, embed and decode plans."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from vicp.core.media_dir import (
    AUDIO_EXT,
    FONT_EXT,
    KINDS,
    MediaDirectory,
    MediaEntry,
    RegisteredFont,
    decode_audio,
    embed_markup,
    embed_plan,
    register_fonts,
    stereo_decode_plan,
    to_dict,
)

#: Files of the fixture tree and their sizes: every kind plus an unknown extension.
TREE: dict[str, int] = {
    "images/logo.PNG": 10,
    "images/photo.jpg": 5,
    "audio/voice.mp3": 7,
    "clips/intro.mp4": 3,
    "fonts/Inter.woff2": 4,
    "subs/en.vtt": 2,
    "anim/spin.json": 6,
    "notes.txt": 1,
}


def make_tree(root: Path) -> None:
    """Write :data:`TREE` under ``root`` (nested folders created as needed)."""
    for name, size in TREE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)


def make_symlink(link: Path, target: Path) -> None:
    """Create ``link -> target`` or skip the test where symlinks need privileges (Windows)."""
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not available")


def test_scan_classifies_by_extension(tmp_path: Path) -> None:
    make_tree(tmp_path)
    entries = MediaDirectory(tmp_path).scan()
    assert [entry.name for entry in entries] == sorted(entry.name for entry in entries)
    assert {entry.name: entry.kind for entry in entries} == {
        "anim/spin.json": "lottie",
        "audio/voice.mp3": "audio",
        "clips/intro.mp4": "video",
        "fonts/Inter.woff2": "font",
        "images/logo.PNG": "image",  # extension matching is case-insensitive
        "images/photo.jpg": "image",
        "subs/en.vtt": "subtitles",
    }  # notes.txt is skipped: unknown extension
    logo = next(entry for entry in entries if entry.name == "images/logo.PNG")
    assert logo == MediaEntry("images/logo.PNG", str((tmp_path / "images/logo.PNG").resolve()), "image", 10)


def test_missing_root_scans_empty(tmp_path: Path) -> None:
    media = MediaDirectory(tmp_path / "not-yet")
    assert media.scan() == []
    assert media.manifest() == {}
    assert media.get("anything.png") is None


def test_by_kind_filters_and_unknown_kind_is_empty(tmp_path: Path) -> None:
    make_tree(tmp_path)
    media = MediaDirectory(tmp_path)
    assert [entry.name for entry in media.by_kind("image")] == ["images/logo.PNG", "images/photo.jpg"]
    assert [entry.name for entry in media.by_kind("audio")] == ["audio/voice.mp3"]
    assert media.by_kind("hologram") == []


def test_manifest_groups_names_by_kind(tmp_path: Path) -> None:
    make_tree(tmp_path)
    assert MediaDirectory(tmp_path).manifest() == {
        "image": ["images/logo.PNG", "images/photo.jpg"],
        "audio": ["audio/voice.mp3"],
        "video": ["clips/intro.mp4"],
        "font": ["fonts/Inter.woff2"],
        "subtitles": ["subs/en.vtt"],
        "lottie": ["anim/spin.json"],
    }


def test_register_fonts_infers_family_and_style() -> None:
    entries = [
        MediaEntry("fonts/Inter.ttf", "/media/fonts/Inter.ttf", "font", 1),
        MediaEntry("fonts/Inter-Bold.woff2", "/media/fonts/Inter-Bold.woff2", "font", 2),
        MediaEntry("fonts/Space Grotesk-Medium.otf", "/media/fonts/Space Grotesk-Medium.otf", "font", 3),
        MediaEntry("audio/voice.mp3", "/media/audio/voice.mp3", "audio", 4),
    ]
    fonts = register_fonts(entries)
    assert fonts["Inter"] == RegisteredFont("Inter", "/media/fonts/Inter.ttf")
    assert fonts["Inter"].style == "regular"  # the dataclass default
    assert fonts["Inter-bold"] == RegisteredFont("Inter", "/media/fonts/Inter-Bold.woff2", "bold")
    assert fonts["Space Grotesk-medium"] == RegisteredFont(
        "Space Grotesk", "/media/fonts/Space Grotesk-Medium.otf", "medium"
    )
    assert len(fonts) == 3  # the audio entry is not a font


def test_register_fonts_first_wins_per_family_and_style() -> None:
    entries = [
        MediaEntry("a/Inter-Bold.ttf", "/a/Inter-Bold.ttf", "font", 1),
        MediaEntry("b/Inter-Bold.otf", "/b/Inter-Bold.otf", "font", 2),  # same family+style: dropped
        MediaEntry("c/Inter.ttf", "/c/Inter.ttf", "font", 3),
        MediaEntry("d/Inter-Regular.woff2", "/d/Inter-Regular.woff2", "font", 4),  # regular: dropped
    ]
    assert register_fonts(entries) == {
        "Inter-bold": RegisteredFont("Inter", "/a/Inter-Bold.ttf", "bold"),
        "Inter": RegisteredFont("Inter", "/c/Inter.ttf"),
    }


def test_fonts_registers_the_tree(tmp_path: Path) -> None:
    root = tmp_path / "media"
    (root / "fonts").mkdir(parents=True)
    (root / "fonts" / "Inter-Bold.ttf").write_bytes(b"x")
    (root / "fonts" / "Inter.ttf").write_bytes(b"x")
    (root / "voice.mp3").write_bytes(b"x")
    fonts = MediaDirectory(root).fonts()
    assert sorted(fonts) == ["Inter", "Inter-bold"]
    assert fonts["Inter-bold"].path == str((root / "fonts" / "Inter-Bold.ttf").resolve())
    assert MediaDirectory(tmp_path / "missing").fonts() == {}


def test_get_returns_entry_or_none(tmp_path: Path) -> None:
    make_tree(tmp_path)
    media = MediaDirectory(tmp_path)
    entry = media.get("audio/voice.mp3")
    assert entry == MediaEntry("audio/voice.mp3", str((tmp_path / "audio/voice.mp3").resolve()), "audio", 7)
    assert media.get("./audio//voice.mp3") == entry  # the name is canonicalised
    assert media.get("images/logo.PNG") is not None
    assert media.get("images") is None  # a directory is not media
    assert media.get("notes.txt") is None  # unknown extension
    assert media.get("missing.png") is None
    assert media.get("") is None
    assert media.get("bad\x00name.png") is None


def test_get_rejects_traversal_and_absolute_names(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.mp3"
    outside.write_bytes(b"secret")
    media = MediaDirectory(root)
    assert media.get("../outside.mp3") is None
    assert media.get("a/../../outside.mp3") is None
    assert media.get(str(outside)) is None  # absolute
    assert media.get(".") is None


def test_get_rejects_symlinks_that_escape_the_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.mp3"
    outside.write_bytes(b"secret")
    make_symlink(root / "link.mp3", outside)
    media = MediaDirectory(root)
    assert media.get("link.mp3") is None
    assert media.scan() == []


def test_broken_symlink_and_loop_are_skipped(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    make_symlink(root / "broken.png", root / "missing.png")
    make_symlink(root / "loop.png", root / "loop.png")
    media = MediaDirectory(root)
    assert media.get("broken.png") is None
    assert media.get("loop.png") is None
    assert media.scan() == []


def test_embed_plan_counts_and_bytes_per_kind(tmp_path: Path) -> None:
    make_tree(tmp_path)
    plan = embed_plan(MediaDirectory(tmp_path).scan())
    assert plan == {
        "image_count": 2,
        "image_bytes": 15,
        "audio_count": 1,
        "audio_bytes": 7,
        "video_count": 1,
        "video_bytes": 3,
        "font_count": 1,
        "font_bytes": 4,
        "subtitles_count": 1,
        "subtitles_bytes": 2,
        "lottie_count": 1,
        "lottie_bytes": 6,
        "total_count": 7,
        "total_bytes": 37,
    }


def test_embed_plan_empty_and_invalid_kind() -> None:
    plan = embed_plan([])
    assert set(plan) == {f"{kind}_{unit}" for kind in KINDS for unit in ("count", "bytes")} | {
        "total_count",
        "total_bytes",
    }
    assert not any(plan.values())
    with pytest.raises(ValueError, match="unknown media kind 'hologram'"):
        embed_plan([MediaEntry("x", "x", "hologram", 1)])


def test_embed_markup_registers_fonts_and_lists_assets(tmp_path: Path) -> None:
    make_tree(tmp_path)
    markup = embed_markup(MediaDirectory(tmp_path).scan())
    assert "@font-face" in markup
    assert 'font-family: "Inter"' in markup
    assert "fonts/Inter.woff2" in markup  # the font's real path is the @font-face source
    assert 'format("woff2")' in markup
    assert "font-weight: 400" in markup
    assert "font-style: normal" in markup
    assert '<ul class="vicp-media">' in markup
    assert 'data-kind="audio"' in markup
    assert ">audio/voice.mp3</li>" in markup


def test_embed_markup_maps_style_and_escapes_names() -> None:
    entries = [
        MediaEntry("fonts/Inter-Bold.ttf", "/m/fonts/Inter-Bold.ttf", "font", 1),
        MediaEntry("fonts/Inter-Italic.woff2", "/m/fonts/Inter-Italic.woff2", "font", 2),
        MediaEntry("images/a&b.png", "/m/images/a&b.png", "image", 3),
    ]
    markup = embed_markup(entries)
    assert markup.count("@font-face") == 2
    assert "font-weight: 700" in markup
    assert "font-style: italic" in markup
    assert "a&amp;b.png" in markup
    assert "a&b.png" not in markup  # listed names are escaped
    assert embed_markup([]) == ""


def test_stereo_decode_plan_builds_ffmpeg_args(tmp_path: Path) -> None:
    make_tree(tmp_path)
    entry = MediaDirectory(tmp_path).get("audio/voice.mp3")
    assert entry is not None
    assert stereo_decode_plan(entry) == [
        "-i",
        entry.path,
        "-vn",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "-",
    ]
    stereo = stereo_decode_plan(entry, stereo=True)
    assert stereo[stereo.index("-ac") + 1] == "2"


def test_stereo_decode_plan_requires_audio() -> None:
    with pytest.raises(ValueError, match=r"'logo\.png' is 'image', not audio"):
        stereo_decode_plan(MediaEntry("logo.png", "logo.png", "image", 1))


def test_decode_audio_requires_ffmpeg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry = MediaEntry("voice.mp3", "/media/voice.mp3", "audio", 7)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg not found"):
        decode_audio(entry, str(tmp_path / "voice.wav"))


def test_decode_audio_reports_ffmpeg_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry = MediaEntry("voice.mp3", "/media/voice.mp3", "audio", 7)
    monkeypatch.setattr(shutil, "which", lambda name: name)
    calls: list[list[str]] = []

    def fake_run(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", "boom: bad input")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = str(tmp_path / "voice.wav")
    with pytest.raises(RuntimeError, match="boom: bad input"):
        decode_audio(entry, out, stereo=True)
    assert calls[0][:2] == ["ffmpeg", "-y"]
    assert calls[0][calls[0].index("-ac") + 1] == "2"
    assert calls[0][-1] == out


def test_decode_audio_reports_unrunnable_ffmpeg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry = MediaEntry("voice.mp3", "/media/voice.mp3", "audio", 7)
    monkeypatch.setattr(shutil, "which", lambda name: name)

    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("permission denied")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="permission denied"):
        decode_audio(entry, str(tmp_path / "voice.wav"))


def test_decode_audio_requires_audio(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not audio"):
        decode_audio(MediaEntry("logo.png", "logo.png", "image", 1), str(tmp_path / "out.wav"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_decode_audio_writes_a_wav(tmp_path: Path) -> None:
    source = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2", str(source)],
        check=True,
    )
    entry = MediaDirectory(tmp_path).get("tone.wav")
    assert entry is not None
    out = tmp_path / "decoded.wav"
    assert decode_audio(entry, str(out)) == str(out)
    assert out.read_bytes()[:4] == b"RIFF"


def test_to_dict_is_plain_data() -> None:
    entry = MediaEntry("a/b.png", "/media/a/b.png", "image", 12)
    assert to_dict(entry) == {"name": "a/b.png", "path": "/media/a/b.png", "kind": "image", "size_bytes": 12}


def test_extension_sets_are_exposed() -> None:
    expected_fonts = {".ttf", ".otf", ".woff", ".woff2"}
    assert expected_fonts == FONT_EXT
    assert ".mp3" in AUDIO_EXT
