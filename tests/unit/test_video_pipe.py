"""VideoFrameReader / RawVideoWriter: ffmpeg pipe machinery replacing MoviePy."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import vicp.core.media.ffmpeg as ffmpeg_mod
from tests.conftest import FF, FP
from vicp.core.media.ffmpeg import FFmpegError, RawVideoWriter, VideoFrameReader, _fps_from_rate


def test_fps_from_rate() -> None:
    assert _fps_from_rate("30/1") == 30.0
    assert _fps_from_rate("30000/1001") == pytest.approx(29.97, abs=0.01)
    assert _fps_from_rate("0/0") == 0.0
    assert _fps_from_rate("garbage") == 0.0
    assert _fps_from_rate("") == 0.0


def test_reader_sequential_seek_and_backward(media: dict[str, Path]) -> None:
    reader = VideoFrameReader(FF, FP, media["clip"])
    try:
        assert (reader.width, reader.height) == (160, 90)
        assert reader.fps == 30.0 and reader.duration == pytest.approx(1.0, abs=0.1)
        first = reader.frame_at(0.0)
        mid = reader.frame_at(0.5)
        assert first.shape == (90, 160, 3) and mid.shape == (90, 160, 3)
        assert not np.array_equal(first, mid)  # testsrc2 pattern moves
        back = reader.frame_at(0.0)  # backward seek restarts the pipe accurately
        assert np.array_equal(back, first)
        far = reader.frame_at(0.9)  # forward jump within the skip window
        assert far.shape == (90, 160, 3)
        beyond = reader.frame_at(99.0)  # past EOF: freeze on the last frame
        assert beyond.shape == (90, 160, 3)
    finally:
        reader.close()
    reader.close()  # idempotent


def test_reader_iter_frames(media: dict[str, Path]) -> None:
    with VideoFrameReader(FF, FP, media["clip"]) as reader:
        frames = list(reader.iter_frames())
    assert len(frames) == 30
    assert all(frame.shape == (90, 160, 3) for frame in frames)


def test_reader_iter_frames_continues_open_pipe(media: dict[str, Path]) -> None:
    reader = VideoFrameReader(FF, FP, media["clip"])
    try:
        reader.frame_at(0.0)  # opens the pipe and consumes frame 0
        rest = list(reader.iter_frames())  # continues the already-open pipe
        assert len(rest) == 29
    finally:
        reader.close()


def test_reader_no_video_stream(tmp_path: Path) -> None:
    audio = tmp_path / "tone.wav"
    subprocess.run(
        [FF, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(audio)],
        check=True,
    )
    with pytest.raises(FFmpegError, match="no video stream"):
        VideoFrameReader(FF, FP, audio)


def test_reader_unknown_fps_raises(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    real_probe = ffmpeg_mod.probe

    def fake_probe(ffprobe: str, path: Path) -> dict[str, Any]:
        import copy

        info = copy.deepcopy(real_probe(ffprobe, path))  # probe() is cached; never mutate its dict
        for stream in info.get("streams", []):
            if stream.get("codec_type") == "video":
                stream["avg_frame_rate"] = "0/0"
                stream.pop("r_frame_rate", None)
        return info

    monkeypatch.setattr(ffmpeg_mod, "probe", fake_probe)
    reader = VideoFrameReader(FF, FP, media["clip"])
    try:
        with pytest.raises(FFmpegError, match="unknown frame rate"):
            reader.frame_at(0.0)
    finally:
        reader.close()


def test_reader_beyond_eof_on_fresh_pipe_raises(media: dict[str, Path]) -> None:
    reader = VideoFrameReader(FF, FP, media["clip"])
    try:
        with pytest.raises(FFmpegError, match="no frame at"):
            reader.frame_at(99.0)
    finally:
        reader.close()


def test_raw_video_writer_round_trip(tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    frame = np.zeros((24, 32, 4), np.uint8)
    frame[..., 0] = 200  # RGBA input: writer slices to RGB
    with RawVideoWriter(FF, out, (32, 24), 10, "libx264", 18, "veryfast", threads=1) as writer:
        for _ in range(5):
            writer.write_frame(frame)
    writer.close()  # idempotent after __exit__
    assert out.is_file() and out.stat().st_size > 0
    info = ffmpeg_mod.probe(FP, out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (32, 24)
    pixel = Image.open(io.BytesIO(ffmpeg_mod.frame_png(FF, out, 0.0))).getpixel((2, 2))[:3]
    assert pixel[0] >= 198 and pixel[1:] == (0, 0)  # yuv420p rounding may shave 1-2 levels


def test_raw_video_writer_bad_encoder_raises_on_close(tmp_path: Path) -> None:
    writer = RawVideoWriter(FF, tmp_path / "x.mp4", (16, 16), 10, "no_such_encoder", 18, "veryfast")
    writer.write_frame(np.zeros((16, 16, 3), np.uint8))
    with pytest.raises(FFmpegError, match="encode failed"):
        writer.close()
