# Backward-compat shim (remove in v0.5.0): re-exports vicp.server.web.
import sys

import vicp.server.web as _impl

sys.modules[__name__] = _impl

_SUBMODULES = ["app"]
for _name in _SUBMODULES:
    _mod = __import__(f"vicp.server.web.{_name}", fromlist=[_name])
    sys.modules[f"vicp.web.{_name}"] = _mod
    setattr(_impl, _name, _mod)
