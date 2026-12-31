"""emolab — NeuroHack 2027 (BioGen) modular-monolith EEG emotion-classification package.

Phase 4 prepares the package boundaries and foundation compatibility layer.
Feature extraction, models, and evaluation pipelines are implemented in Phase 5+.
"""

from __future__ import annotations

from ._compat import install_foundation_shims

install_foundation_shims()

__version__ = "0.1.0"
__all__ = ["__version__", "install_foundation_shims"]
