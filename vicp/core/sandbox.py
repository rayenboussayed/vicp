"""Custom functions written by the AI: validated, stored, and executed out of process.

An agent that hits an edge case the catalog does not cover can register a small Python function (a frame
effect, an audio process, an image generator or a data helper) under a unique name and description, and reuse
it in later sessions. Defence in depth, in this order:

1. Static check of the source (AST): only allow-listed imports; no dunder names or attributes; no file,
   process, introspection or eval-style names; a top-level ``def run(...)`` is required.
2. Execution in a separate ``python -I`` process with restricted builtins, a guarded ``__import__``, rlimits
   on memory, CPU time and file size, a wall-clock timeout, an empty working directory, and no network
   namespace when ``unshare`` is available.

Python cannot be sandboxed perfectly in-process; this blocks the known escape routes, but on a shared host turn
``eval_enabled`` off or run the server in a container.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

FunctionKind = Literal["frame", "audio", "image", "data"]
# String-based attribute access (operator.attrgetter, format strings) can smuggle
# dunder/file/process names past the AST Name/Attribute checks, so string
# literals are scanned too. Keep in sync with DENIED_NAMES/DENIED_ATTRS.
# Any "__" is rejected, not only whole dunder names, so fragments such as
# "__cl" + "ass__" cannot be concatenated into a dunder name at runtime.
# This is a tripwire only: chr()/bytes()/caller params can still build such
# strings dynamically, which is why every dynamic-attribute sink stays denied
# and imported modules are mediated at runtime (sandbox_worker._ModuleProxy).
# operator.attrgetter/itemgetter/methodcaller turn strings into attribute access.
DYNAMIC_ATTR_FNS = frozenset({"attrgetter", "itemgetter", "methodcaller"})
SIGNATURES: dict[str, str] = {
    "frame": "def run(frame: np.ndarray, t: float, params: dict) -> np.ndarray  # HxWx3|4 uint8 in and out, same size",
    "audio": "def run(samples: np.ndarray, sr: int, params: dict) -> np.ndarray  # (n, channels) float32",
    "image": "def run(params: dict) -> np.ndarray | PIL.Image.Image  # generates a still",
    "data": "def run(params: dict) -> JSON value  # timings, layouts, maths",
}
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,62}$")
MAX_SOURCE = 64 * 1024
ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "cmath",
        "random",
        "statistics",
        "itertools",
        "functools",
        "operator",
        "collections",
        "colorsys",
        "bisect",
        "heapq",
        "string",
        "re",
        "json",
        "fractions",
        "decimal",
        "numpy",
        # No bare "scipy": the package exposes scipy.io (wavfile/matlab file
        # I/O) as an attribute; only the explicit DSP submodules are allowed.
        "scipy.signal",
        "scipy.ndimage",
        "scipy.interpolate",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "PIL.ImageFilter",
        "PIL.ImageOps",
        "PIL.ImageChops",
        "PIL.ImageEnhance",
    }
)
DENIED_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "memoryview",
        "dir",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
    }
)
# Attributes that reach files, processes, raw memory or interpreter internals through allowed modules.
DENIED_ATTRS = frozenset(
    {
        "open",
        "save",
        "load",
        "loads",
        "loadtxt",
        "savetxt",
        "savez",
        "savez_compressed",
        # scipy.io file I/O, reachable if a scipy submodule leaks it. The
        # runtime module proxy blocks the submodule itself; these names are
        # the static layer of the same defence.
        "loadmat",
        "savemat",
        "io",
        "wavfile",
        "mmread",
        "mmwrite",
        "loadarff",
        "netcdf_file",
        "hb_read",
        "hb_write",
        "fromfile",
        "tofile",
        "memmap",
        "genfromtxt",
        "fromregex",
        "ctypeslib",
        "ctypes",
        "lib",
        "f2py",
        "testing",
        "os",
        "sys",
        "system",
        "popen",
        "subprocess",
        "format",
        "format_map",
        # string.Formatter.get_field does trusted getattr traversal on
        # format-field strings, so the class and its traversal entry points
        # are denied like str.format itself.
        "Formatter",
        "get_field",
        "vformat",
        "mro",
        "show",
        "DataSource",
        "dump",
        "dumps_file",
        "frame",
        "gi_frame",
        "gi_code",
        "f_globals",
        "f_locals",
        "f_back",
        "f_builtins",
        "tb_frame",
        "cr_frame",
        "ag_frame",
        "co_code",
        "func_globals",
        "builtins",
        "importlib",
        "set_printoptions",
        "seterrcall",
        "Path",
        "core",
        # operator.attrgetter/itemgetter/methodcaller turn string literals into
        # attribute access, defeating the AST Attribute check (H1).
        "attrgetter",
        "itemgetter",
        "methodcaller",
    }
)


class SourceError(ValueError):
    """The function source fails the static checks."""


def validate(name: str, source: str) -> None:
    errors: list[str] = []
    if not NAME_RE.fullmatch(name):
        errors.append("name must be 3-63 chars of lowercase letters, digits and '_' and start with a letter")
    if len(source.encode()) > MAX_SOURCE:
        errors.append("source is larger than 64 KiB")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise SourceError(f"syntax error line {exc.lineno}: {exc.msg}") from exc
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                errors += [f"import of {a.name!r} is not allowed" for a in names if a.name not in ALLOWED_IMPORTS]
            case ast.ImportFrom(module=module, level=level, names=names):
                if level or module not in ALLOWED_IMPORTS:
                    errors.append(f"import from {module!r} is not allowed")
                else:
                    # H2: the module check is not enough; `from PIL.Image import open`
                    # binds a file primitive under a non-denied name.
                    for alias in names:
                        if alias.name == "*":
                            errors.append(f"line {node.lineno}: star import is not allowed")
                        elif (
                            alias.name.startswith("_")
                            or "__" in alias.name
                            or alias.name in DENIED_NAMES
                            or alias.name in DENIED_ATTRS
                        ):
                            errors.append(f"line {node.lineno}: import of {alias.name!r} is not allowed")
            case ast.Name(id=ident) if ident.startswith("__") or ident in DENIED_NAMES:
                errors.append(f"line {node.lineno}: name {ident!r} is not allowed")
            case ast.Attribute(attr=attr) if attr.startswith("_") or attr in DENIED_ATTRS:
                errors.append(f"line {node.lineno}: attribute {attr!r} is not allowed")
            case ast.Attribute() as attr_node if isinstance(attr_node.value, ast.Attribute) and isinstance(
                attr_node.value.value, ast.Attribute
            ):
                errors.append(f"line {node.lineno}: attribute chain deeper than 2 levels is not allowed")
            case ast.Global() | ast.Nonlocal():
                errors.append(f"line {node.lineno}: global/nonlocal is not allowed")
            case ast.Constant(value=value) if isinstance(value, str):
                # H1: operator.attrgetter("__class__") and "{0.__class__}".format
                # reach attributes through string literals, not AST names. Any "__"
                # is rejected so split fragments cannot reassemble a dunder name.
                if "__" in value or value in DENIED_ATTRS or value in DENIED_NAMES:
                    errors.append(f"line {node.lineno}: string {value!r} is not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        errors.append("define a top-level function named run")
    if errors:
        raise SourceError("; ".join(dict.fromkeys(errors)))


def digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


_UNSHARE_WARNED = [False]


@functools.cache
def _no_network_prefix() -> tuple[str, ...]:
    """``unshare -rn`` gives the child an empty network namespace where user namespaces are permitted.

    When it is unavailable we fail loud (a single stderr warning per process) instead of silently
    running the child with full network access.
    """
    unshare = shutil.which("unshare")
    if unshare and subprocess.run([unshare, "-rn", "true"], capture_output=True, check=False).returncode == 0:
        return (unshare, "-rn")
    # Fail closed: networked sandbox execution requires an explicit opt-in.
    if os.environ.get("VICP_ALLOW_NETWORKED_SANDBOX", "").strip().lower() not in ("1", "true", "yes"):
        raise RuntimeError("unshare -rn unavailable; set VICP_ALLOW_NETWORKED_SANDBOX=1 to opt in")
    if not _UNSHARE_WARNED[0]:
        _UNSHARE_WARNED[0] = True
        sys.stderr.write("WARNING: unshare -rn is unavailable; sandboxed custom functions run WITH network access\\n")
    return ()


def execute(
    kind: str,
    source: str,
    params: dict[str, Any],
    *,
    input_path: Path | None,
    output_path: Path | None,
    ffmpeg: str,
    timeout_s: float,
    memory_mb: int,
    ffprobe: str = "ffprobe",
) -> Any:
    """Run a validated function in a child process; returns its JSON result (data) or output metadata."""
    # Defense in depth: stored functions are validated at create_function time,
    # but execute() is also called directly, so re-check here and fail closed.
    validate("tmpfn", source)
    job = {
        "kind": kind,
        "source": source,
        "params": params,
        "input": str(input_path) if input_path else None,
        "output": str(output_path) if output_path else None,
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "memory_mb": memory_mb,
        "cpu_s": int(timeout_s) + 1,
    }
    env = {
        "PATH": os.environ.get("PATH", ""),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **{k: v for k, v in os.environ.items() if k.startswith("COVERAGE_")},
    }
    with tempfile.TemporaryDirectory(prefix="vicp-sandbox-") as cwd:
        cmd = [*_no_network_prefix(), sys.executable, "-I", "-m", "vicp.core.sandbox_worker"]
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(job).encode(),
                capture_output=True,
                timeout=timeout_s,
                cwd=cwd,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"custom function exceeded {timeout_s:.0f} s") from exc
    lines = proc.stdout.decode(errors="replace").splitlines()
    if proc.returncode or not lines:
        raise RuntimeError(f"custom function failed: {proc.stderr.decode(errors='replace')[-1200:]}")
    return json.loads(lines[-1])
