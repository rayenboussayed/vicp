# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.fonts.
import sys

import vicp.core.fonts as _impl

sys.modules[__name__] = _impl
