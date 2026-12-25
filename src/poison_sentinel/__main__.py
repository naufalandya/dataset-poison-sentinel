"""Allow invoking the CLI via `python -m poison_sentinel`."""

from __future__ import annotations

import sys

from poison_sentinel.interfaces.cli import main

if __name__ == "__main__":
    sys.exit(main())
