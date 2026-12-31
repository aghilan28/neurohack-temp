"""emolab — NeuroHack 2027 (BioGen) modular-monolith EEG emotion-classification package."""

from __future__ import annotations

from ._compat import install_foundation_shims

install_foundation_shims()

from .pipeline import NeuroVisionPipeline, RunResult  # noqa: E402

__version__ = "0.1.0"
__all__ = ["NeuroVisionPipeline", "RunResult", "__version__", "install_foundation_shims"]
