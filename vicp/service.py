# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.service.
import sys

import vicp.core.service as _impl

sys.modules[__name__] = _impl
