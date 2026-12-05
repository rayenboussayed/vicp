# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.sandbox.
import sys

import vicp.core.sandbox as _impl

sys.modules[__name__] = _impl
