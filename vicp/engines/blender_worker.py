# Backward-compat shim (remove in v0.5.0): re-exports vicp.core.engines.blender_worker.
import sys

import vicp.core.engines.blender_worker as _impl

sys.modules[__name__] = _impl

main = _impl.main


if __name__ == "__main__":
    main(sys.argv)
