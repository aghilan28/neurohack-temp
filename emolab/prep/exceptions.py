"""Domain-specific exceptions for emolab.prep."""

from __future__ import annotations


class PreprocessingError(Exception):
    """Base exception for all Phase 4 preprocessing, QC, and windowing errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context = context or {}
        super().__init__(message)


class PolicyError(PreprocessingError):
    """Raised when a preprocessing plan violates representation or policy rules."""


class SignalValidationError(PreprocessingError):
    """Raised when signal data or metadata fails numerical/structural validation."""


class UnitConversionError(PreprocessingError):
    """Raised when physical unit conversion is requested with unknown or incompatible units."""


class FilteringValidationError(PreprocessingError):
    """Raised when filter parameters violate Nyquist, sfreq, or representation rules."""


class ReferencingError(PreprocessingError):
    """Raised when EEG referencing cannot be applied due to missing channels or scheme."""


class ResamplingError(PreprocessingError):
    """Raised when resampling cannot be applied due to invalid sfreq or representation."""


class QualityControlError(PreprocessingError):
    """Raised when QC fails with a blocking policy."""


class WindowingError(PreprocessingError):
    """Raised when windowing parameters or parent-identity constraints are invalid."""
