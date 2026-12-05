# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.media.skia_canvas.
import sys

import vicp.core.media.skia_canvas as _impl

sys.modules[__name__] = _impl
