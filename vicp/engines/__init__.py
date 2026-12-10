# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.engines.
import sys

import vicp.core.engines as _impl

sys.modules[__name__] = _impl

_SUBMODULES = ["blender", "blender_worker", "models", "speech"]
for _name in _SUBMODULES:
    _mod = __import__(f"vicp.core.engines.{_name}", fromlist=[_name])
    sys.modules[f"vicp.engines.{_name}"] = _mod
    setattr(_impl, _name, _mod)
