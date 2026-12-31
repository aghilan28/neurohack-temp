"""emolab — NeuroHack 2027 (BioGen) modular-monolith EEG emotion-classification package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
import re

from ._compat import install_foundation_shims

install_foundation_shims()

from .pipeline import NeuroVisionPipeline, RunResult  # noqa: E402


def _resolve_version() -> str:
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.exists():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
        if m:
            return m.group(1)
    try:
        return _pkg_version("neurohack-emolab")
    except PackageNotFoundError:
        return "0.2.0rc1"


__version__ = _resolve_version()
__all__ = ["NeuroVisionPipeline", "RunResult", "__version__", "install_foundation_shims"]
