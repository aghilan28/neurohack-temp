"""Domain-specific exceptions for emolab.models."""

from __future__ import annotations


class ModelError(Exception):
    """Base exception for all Phase 7 model training, prediction, and registry errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context = context or {}
        super().__init__(message)


class ModelValidationError(ModelError):
    """Raised when model hyperparameters or input shapes/values are invalid."""


class ModelNotFittedError(ModelError):
    """Raised when predict/predict_proba is called before fit."""


class ModelCompatibilityError(ModelError):
    """Raised when a model is incompatible with the supplied representation."""


class ModelUnavailableError(ModelError):
    """Raised when an optional model dependency is not installed."""


class TrainingError(ModelError):
    """Raised when model fitting fails."""


class TrainingBudgetExceeded(TrainingError):
    """Raised when fold training exceeds configured max_train_seconds."""


class RiemannianNumericalError(ModelError):
    """Raised when SPD covariance matrices fail symmetry, finiteness, or PD checks."""


class ArtifactSecurityError(ModelError, ValueError):
    """Raised when an untrusted, tampered, or checksumless model artifact is rejected."""
