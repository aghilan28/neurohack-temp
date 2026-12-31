"""Module entry point for ``python -m emolab``."""

from __future__ import annotations

import sys

from emolab.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
