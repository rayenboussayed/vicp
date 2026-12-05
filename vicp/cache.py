# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.cache.
import sys

import vicp.core.cache as _impl

sys.modules[__name__] = _impl
