"""Custom functions: static checks, isolated execution, limits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import vicp.core.sandbox as sandbox
import vicp.core.sandbox_worker as sandbox_worker
from tests.conftest import FF
from vicp.core.sandbox import SourceError


@pytest.fixture(autouse=True)
def _allow_networked_sandbox_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI containers usually lack unshare -rn; opt in unless a test overrides it."""
    monkeypatch.setenv("VICP_ALLOW_NETWORKED_SANDBOX", "1")
    sandbox._no_network_prefix.cache_clear()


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
    import vicp.core.sandbox_worker as sandbox_worker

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
    monkeypatch.delenv("VICP_ALLOW_NETWORKED_SANDBOX", raising=False)
    with pytest.raises(RuntimeError, match="VICP_ALLOW_NETWORKED_SANDBOX"):
        sandbox._no_network_prefix()
    monkeypatch.setenv("VICP_ALLOW_NETWORKED_SANDBOX", "1")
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


@pytest.mark.parametrize(
    ("source", "message"),
    [
        # string.Formatter.get_field performs trusted getattr traversal.
        (
            "import string\ndef run(p):\n    return string.Formatter().get_field(p, (), {})",
            "attribute 'Formatter'",
        ),
        ("import string\ndef run(p):\n    return string.Formatter", "attribute 'Formatter'"),
        ("from string import Formatter\ndef run(p):\n    return Formatter()", "import of 'Formatter'"),
        ("def run(p):\n    return p.get_field(p, (), {})", "attribute 'get_field'"),
        (
            "import string\ndef run(p):\n    return string.Formatter().vformat('{0.x}', (p,), {})",
            "attribute 'vformat'",
        ),
        # Split fragments must not reassemble a dunder name at runtime.
        (
            "import string\ndef run(p):\n    return string.Formatter().get_field('__cl' + 'ass__', (), {})",
            "get_field",
        ),
        ("def run(p):\n    return '__cl' + 'ass__'", "string"),
        ("def run(p):\n    return 'a__b'", "string"),
        # Bare scipy exposes scipy.io file I/O; explicit submodules stay allowed below.
        ("import scipy\ndef run(p):\n    pass", "import of 'scipy'"),
        ("import scipy.io\ndef run(p):\n    pass", "import of 'scipy.io'"),
        ("from scipy.io import wavfile\ndef run(p):\n    pass", "import from 'scipy.io'"),
        ("from scipy import io\ndef run(p):\n    pass", "import from 'scipy'"),
        ("import numpy as np\ndef run(p):\n    return np.loadmat('x')", "attribute 'loadmat'"),
        ("import numpy as np\ndef run(p):\n    return np.savemat('x', {})", "attribute 'savemat'"),
        # Pre-existing escapes stay blocked.
        ("import operator\ndef run(p):\n    return operator.attrgetter('__class__')(p)", "string"),
        ("def run(p):\n    return '{0.x}'.format(p)", "attribute 'format'"),
    ],
)
def test_traversal_and_file_primitives_blocked(source: str, message: str) -> None:
    with pytest.raises(SourceError, match=message):
        sandbox.validate("atk_fn", source)


def test_string_and_scipy_submodule_legit_use_validates() -> None:
    sandbox.validate("str_fn", "import string\ndef run(p):\n    return string.ascii_letters\n")
    sandbox.validate("sig_fn", "import scipy.signal\ndef run(p):\n    return scipy.signal.lfilter([1], [1], p)\n")


def test_worker_guard_blocks_denied_from_imports() -> None:
    with pytest.raises(ImportError, match="not allowed"):
        sandbox_worker.guarded_import("string", fromlist=("Formatter",))
    with pytest.raises(ImportError, match="not allowed"):
        sandbox_worker.guarded_import("scipy")
    assert sandbox_worker.guarded_import("string", fromlist=("ascii_letters",)).ascii_letters


def test_assignment_walk_to_scipy_io_blocked_statically() -> None:
    # s = scipy; s.io... splits the chain the depth check cannot see, but the
    # io attribute itself is denied.
    src = "import scipy.signal\ndef run(p):\n    s = scipy\n    return s.io.wavfile\n"
    with pytest.raises(SourceError, match="attribute 'io'"):
        sandbox.validate("walk_fn", src)


def test_worker_module_proxy_blocks_lazy_submodules() -> None:
    # import scipy.signal binds the scipy package; its lazy io submodule
    # (wavfile/matlab file I/O) must not be reachable through the proxy.
    scipy = sandbox_worker.guarded_import("scipy.signal")
    assert scipy.signal.lfilter is not None  # allowlisted submodule delegates
    with pytest.raises(AttributeError):
        _ = scipy.io
    # Denied attributes are refused even though the real module has them.
    np_proxy = sandbox_worker.guarded_import("numpy")
    with pytest.raises(AttributeError):
        _ = np_proxy.load
    assert np_proxy.array is np.array
    assert sandbox_worker.guarded_import("numpy") is np_proxy  # identity cached
    assert "string" in repr(sandbox_worker.guarded_import("string"))
    # From-imports may not smuggle non-allowlisted submodules.
    with pytest.raises(ImportError, match="not allowed"):
        sandbox_worker.guarded_import("PIL", fromlist=("ImageFont",))
    with pytest.raises(ImportError, match="not allowed"):
        sandbox_worker.guarded_import("numpy", fromlist=("random",))
    assert sandbox_worker.guarded_import("PIL", fromlist=("Image",)).Image is Image
    # Attribute writes delegate to the real module.
    string_proxy = sandbox_worker.guarded_import("string")
    try:
        string_proxy._vicp_test_marker = 1
        assert string_proxy._vicp_test_marker == 1
    finally:
        import string as _real_string

        delattr(_real_string, "_vicp_test_marker")


def test_print_flood_is_capped_in_worker() -> None:
    src = (
        "def run(p):\n"
        "    print('start', flush=True)\n"
        "    for _ in range(40):\n"
        "        print(p['s'])\n"
        "    return {'ok': True}\n"
    )
    assert run("data", src, {"s": "x" * 1_000_000}) == {"ok": True}
