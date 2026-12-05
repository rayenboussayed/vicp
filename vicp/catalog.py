# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.catalog.
import sys

import vicp.core.catalog as _impl

sys.modules[__name__] = _impl
