# Backward-compat shim (remove in v0.5.0): delegates to vicp.server.__main__.
from vicp.server.__main__ import main

if __name__ == "__main__":
    main()
