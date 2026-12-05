# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.assets.
import sys

import vicp.core.assets as _impl

sys.modules[__name__] = _impl
