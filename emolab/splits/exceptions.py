"""Domain-specific exceptions for emolab.splits."""

from __future__ import annotations


class SplitError(Exception):
    """Base exception for all Phase 6 evaluation protocol and leakage errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context = context or {}
        super().__init__(message)


class SplitEligibilityError(SplitError):
    """Raised when a dataset cannot satisfy a requested evaluation protocol."""


class LeakageError(SplitError):
    """Raised when a data-leakage or boundary violation is detected."""


class SplitManifestError(SplitError):
    """Raised when a split manifest fails serialization or fingerprint validation."""


class FitAuthorizationError(LeakageError):
    """Raised when a stateful fit operation is attempted without valid FoldContext authorization."""


class ClaimGovernanceError(SplitError):
    """Raised when a requested evaluation claim exceeds verified split guarantees."""
