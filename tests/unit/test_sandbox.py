"""Custom functions: static checks, isolated execution, limits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.conftest import FF
from vicp import sandbox, sandbox_worker
from vicp.sandbox import SourceError

FRAME = "def run(frame, t, params):\n    out = frame.copy()\n    out[..., 0] = 255\n    return out\n"
IMAGE = "import numpy as np\ndef run(params):\n    return np.zeros((params['h'], 8, 3), np.uint8)\n"
PIL_IMAGE = "from PIL import Image\ndef run(params):\n    return Image.new('RGB', (4, 4))\n"
AUDIO = "def run(samples, sr, params):\n    return samples[:, 0] * params['g']\n"
DATA = "import math\ndef run(params):\n    return {'pi': round(math.pi, 2), 'n': params['n']}\n"


def run(
    kind: str,
    source: str,
    params: dict[str, object],
    inp: Path | None = None,
    out: Path | None = None,
    timeout: float = 60,
) -> object:
    # Prod default is eval_memory_mb=2048; 1024 starves the moviepy+ffmpeg
    # worker under RLIMIT_AS in containers (0 bytes read at frame 0).
    return sandbox.execute(
        kind, source, params, input_path=inp, output_path=out, ffmpeg=FF, timeout_s=timeout, memory_mb=2048
    )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("import os\ndef run(p): pass", "import of 'os'"),
        ("from os import path\ndef run(p): pass", "import from 'os'"),
        ("from . import x\ndef run(p): pass", "import from None"),
        ("def run(p): return ().__class__", "attribute '__class__'"),
        ("def run(p): return __builtins__", "name '__builtins__'"),
        ("def run(p): return eval('1')", "name 'eval'"),
        ("import numpy as np\ndef run(p): return np.load('x')", "attribute 'load'"),
        ("def run(p): return '{0.x}'.format(p)", "attribute 'format'"),
        ("def run(p):\n    global x\n    return 1", "global/nonlocal"),
        ("x = 1", "define a top-level function named run"),
        ("def run(p) return", "syntax error"),
        # H1/H2: string-smuggled attributes and over-permissive from-imports.
        ("import operator\ndef run(p):\n    return operator.attrgetter('__class__')(p)", "string"),
        ("def run(p):\n    return '{0.__class__}'.format(p)", "string"),
        ("from PIL.Image import open\ndef run(p): pass", "import of 'open'"),
        ("from math import *\ndef run(p): pass", "star import"),
        ("import operator\ndef run(p):\n    return operator.itemgetter('x')", "attribute 'itemgetter'"),
    ],
)
def test_static_check_blocks_escapes(source: str, message: str) -> None:
    with pytest.raises(SourceError, match=message):
        sandbox.validate("my_fn", source)


def test_static_check_limits() -> None:
    with pytest.raises(SourceError, match="name must be"):
        sandbox.validate("Bad-Name", DATA)
    with pytest.raises(SourceError, match="64 KiB"):
        sandbox.validate("big_fn", DATA + "#" * 70_000)
    sandbox.validate("ok_fn", DATA)
    sandbox.validate("pil_fn", PIL_IMAGE)  # an allowed from-import
    assert sandbox.digest("a") == sandbox.digest("a") != sandbox.digest("b")


def test_every_kind_runs_isolated(tmp_path: Path, media: dict[str, Path]) -> None:
    assert run("data", DATA, {"n": 2}) == {"pi": 3.14, "n": 2}
    assert run("image", IMAGE, {"h": 6}, out=tmp_path / "i.png") == {"width": 8, "height": 6}
    assert run("image", PIL_IMAGE, {}, out=tmp_path / "p.png") == {"width": 4, "height": 4}
    assert run("frame", FRAME, {}, media["head"], tmp_path / "f.png") == {"frames": 1}
    assert Image.open(tmp_path / "f.png").getpixel((0, 0))[0] == 255
    video = run("frame", FRAME, {}, media["clip"], tmp_path / "f.mp4")
    assert video == {"frames": 30, "fps": 30.0}
    result = run("audio", AUDIO, {"g": 0.5}, media["tone"], tmp_path / "a.wav")
    assert result == {"seconds": 1.0, "channels": 1}


@pytest.mark.parametrize(
    ("kind", "source", "message"),
    [
        ("data", "def run(p):\n    raise ValueError('nope')", "nope"),
        ("image", "def run(p):\n    return [1, 2]", "an image must be"),
        ("frame", "import numpy as np\ndef run(f, t, p):\n    return np.zeros((2, 2), np.uint8)", "run must return"),
    ],
)
def test_failures_are_reported(tmp_path: Path, media: dict[str, Path], kind: str, source: str, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        run(kind, source, {}, media["head"], tmp_path / "o.png")


def test_runtime_import_guard_without_static_check() -> None:
    """The worker's guarded __import__ is defense in depth behind validate()."""
    from vicp import sandbox_worker

    with pytest.raises(ImportError, match="not allowed"):
        sandbox_worker.guarded_import("os")


def test_timeout_and_memory_limits() -> None:
    with pytest.raises(TimeoutError):
        run("data", "def run(p):\n    while True:\n        pass", {}, timeout=1.5)
    with pytest.raises(RuntimeError, match=r"MemoryError|Unable to allocate"):
        run("data", "import numpy as np\ndef run(p):\n    return int(np.ones((30000, 30000)).sum())", {})


def test_no_network_prefix_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox._no_network_prefix.cache_clear()
    monkeypatch.setattr(sandbox.shutil, "which", lambda _n: None)
    assert sandbox._no_network_prefix() == ()
    sandbox._no_network_prefix.cache_clear()


def test_worker_helpers_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ImportError, match="not allowed"):
        sandbox_worker.guarded_import("socket")
    with pytest.raises(ImportError):
        sandbox_worker.guarded_import("math", level=1)
    assert sandbox_worker.guarded_import("math").pi > 3
    monkeypatch.setitem(sys.modules, "resource", None)  # as on Windows
    assert sandbox_worker.limit_resources(512, 5) is False
    assert sandbox_worker.run_job({"kind": "data", "source": DATA, "params": {"n": 1}}) == {"pi": 3.14, "n": 1}
    with pytest.raises(TypeError, match="uint8"):
        sandbox_worker._as_image(np.zeros((2, 2), np.float32))


@pytest.mark.parametrize(
    "source",
    [
        "def run(p): return p.a.b.c",  # attribute chain deeper than 2 levels
        "def run(p): return [__import__('os') for _ in [1]]",  # comprehension importing
        "def run(p): return ().__class__.__mro__",  # nested dunder access
        "def run(p): return p.__dict__.__class__",  # nested dunder access
    ],
)
def test_attack_vectors_blocked(source: str) -> None:
    with pytest.raises(SourceError):
        sandbox.validate("atk_fn", source)
