"""CLI entry points for emolab."""

from __future__ import annotations

from .commands import (
    build_parser,
    cmd_compare,
    cmd_evaluate,
    cmd_export_predictions,
    cmd_inspect,
    cmd_predict,
    cmd_report,
    cmd_run,
    cmd_validate,
    main,
)

__all__ = [
    "build_parser",
    "cmd_compare",
    "cmd_evaluate",
    "cmd_export_predictions",
    "cmd_inspect",
    "cmd_predict",
    "cmd_report",
    "cmd_run",
    "cmd_validate",
    "main",
]
