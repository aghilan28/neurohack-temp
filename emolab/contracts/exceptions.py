"""Domain-specific exceptions for emolab canonical contracts."""

from __future__ import annotations


class ContractError(ValueError):
    """Base exception for all canonical contract violations."""


class ContractValidationError(ContractError):
    """Raised when a contract fails structural, numerical, or semantic validation."""

    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        self.reason = reason
        super().__init__(f"Contract validation failed on '{field}': {reason}")


class RepresentationError(ContractError):
    """Raised on invalid or mismatched EEG representation shapes/axes."""


class MetadataIdentityError(ContractError):
    """Raised on duplicate composite identities or invalid parent-child nesting."""


class LabelSpecError(ContractError):
    """Raised on inconsistent, unmapped, or invalid label specifications."""


class PreprocessingStateError(ContractError):
    """Raised on contradictory or duplicate preprocessing state records."""
