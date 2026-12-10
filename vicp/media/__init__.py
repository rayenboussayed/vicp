# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.media.
import sys

import vicp.core.media as _impl

sys.modules[__name__] = _impl

_SUBMODULES = [
    "audio",
    "captions",
    "colors",
    "compositor",
    "easing",
    "ffmpeg",
    "fx",
    "lut",
    "qc",
    "registry",
    "render",
    "skia_canvas",
    "text",
    "transitions",
]
for _name in _SUBMODULES:
    _mod = __import__(f"vicp.core.media.{_name}", fromlist=[_name])
    sys.modules[f"vicp.media.{_name}"] = _mod
    setattr(_impl, _name, _mod)
