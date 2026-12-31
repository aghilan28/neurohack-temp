"""Domain-specific exceptions for emolab.eval."""

from __future__ import annotations


class EvaluationError(Exception):
    """Base exception for Phase 9 evaluation and statistical analysis errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context = context or {}
        super().__init__(message)


class MetricValidationError(EvaluationError):
    """Raised when labels, predictions, or probabilities are misaligned or invalid."""


class StatisticalValidityError(EvaluationError):
    """Raised when a statistical test or bootstrap violates independence assumptions."""


class InsufficientDataError(EvaluationError):
    """Raised when sample or independent-unit counts are too small for inference."""


class IncompatibleComparisonError(EvaluationError):
    """Raised when comparing models evaluated on incompatible datasets, splits, or protocols."""
