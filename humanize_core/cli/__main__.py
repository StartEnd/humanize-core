"""Allow ``python -m humanize_core.cli`` to launch the CLI."""
from __future__ import annotations

import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
