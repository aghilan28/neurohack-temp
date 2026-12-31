"""Domain-specific exceptions for emolab.features."""

from __future__ import annotations


class FeatureEngineeringError(Exception):
    """Base exception for all Phase 5 feature extraction and representation errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context = context or {}
        super().__init__(message)


class FeatureExtractionError(FeatureEngineeringError):
    """Raised when feature extraction fails due to incompatible input or invalid config."""


class FeatureValidationError(FeatureEngineeringError):
    """Raised when extracted or pre-extracted features fail structural/numerical validation."""


class CovarianceValidationError(FeatureEngineeringError):
    """Raised when covariance estimation or SPD validation fails."""


class TensorPreparationError(FeatureEngineeringError):
    """Raised when raw EEG tensor preparation fails shape, axis, or representation checks."""
