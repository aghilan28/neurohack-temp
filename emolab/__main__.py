"""Module entry point for ``python -m emolab``."""

from __future__ import annotations

import sys

from emolab.cli import main
from emolab.config import configure_logging, get_settings

if __name__ == "__main__":
    configure_logging(get_settings().log_level)
    raise SystemExit(main(sys.argv[1:]))
