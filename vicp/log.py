# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.log.
import sys

import vicp.core.log as _impl

sys.modules[__name__] = _impl
