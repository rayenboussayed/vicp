# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.db.
import sys

import vicp.core.db as _impl

sys.modules[__name__] = _impl
