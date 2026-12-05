# Backward-compat shim (remove in v0.5.0): re-exports vicp.server.mcp_server.
import sys

import vicp.server.mcp_server as _impl

sys.modules[__name__] = _impl
