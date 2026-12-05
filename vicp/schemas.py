# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.schemas.
import sys

import vicp.core.schemas as _impl

sys.modules[__name__] = _impl
