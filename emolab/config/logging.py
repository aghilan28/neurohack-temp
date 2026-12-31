"""Centralised logging configuration for emolab (no import-time side effects)."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "emolab") -> logging.Logger:
    """Return a module-aware logger under the ``emolab`` namespace."""
    if name == "emolab" or name.startswith("emolab."):
        return logging.getLogger(name)
    return logging.getLogger(f"emolab.{name}")


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure deterministic console logging for ``emolab``."""
    logger = logging.getLogger("emolab")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
