# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.voices.
import sys

import vicp.core.voices as _impl

sys.modules[__name__] = _impl
