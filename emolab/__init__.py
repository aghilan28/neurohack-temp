"""emolab — NeuroHack 2027 (BioGen) modular-monolith EEG emotion-classification package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
import re

from .pipeline import NeuroVisionPipeline, RunResult  # noqa: E402


def _resolve_version() -> str:
    try:
        return _pkg_version("neurohack-emolab")
    except PackageNotFoundError:
        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        if pyproject.exists():
            m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
            if m:
                return m.group(1)
        return "0.2.0rc3"


__version__ = _resolve_version()
__all__ = ["NeuroVisionPipeline", "RunResult", "__version__"]
