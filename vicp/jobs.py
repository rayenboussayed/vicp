# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.jobs.
import sys

import vicp.core.jobs as _impl

sys.modules[__name__] = _impl
