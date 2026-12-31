"""Public API for Phase 4 EEG Preprocessing, Quality Control & Windowing."""

from __future__ import annotations

from .engine import PreprocessingEngine, PreprocessingResult
from .exceptions import (
    FilteringValidationError,
    PolicyError,
    PreprocessingError,
    QualityControlError,
    ReferencingError,
    ResamplingError,
    SignalValidationError,
    UnitConversionError,
    WindowingError,
)
from .filtering import FilterResult, apply_filter
from .policy import (
    OperationDisposition,
    PlannedOperation,
    PreprocessingPlan,
    PreprocessingProfile,
    plan_preprocessing,
)
from .qc import ExclusionRecord, QCReport, QCResult, QCSeverity, QCStatus, QualityControlEngine
from .referencing import ReferenceResult, apply_reference
from .resampling import ResampleResult, apply_resampling
from .units import UnitConversionResult, convert_units
from .validation import validate_for_preprocessing
from .windowing import WindowingConfig, WindowingEngine, WindowingResult

__all__ = [
    "ExclusionRecord",
    "FilterResult",
    "FilteringValidationError",
    "OperationDisposition",
    "PlannedOperation",
    "PolicyError",
    "PreprocessingEngine",
    "PreprocessingError",
    "PreprocessingPlan",
    "PreprocessingProfile",
    "PreprocessingResult",
    "QCReport",
    "QCResult",
    "QCSeverity",
    "QCStatus",
    "QualityControlEngine",
    "QualityControlError",
    "ReferenceResult",
    "ReferencingError",
    "ResampleResult",
    "ResamplingError",
    "SignalValidationError",
    "UnitConversionError",
    "UnitConversionResult",
    "WindowingConfig",
    "WindowingEngine",
    "WindowingResult",
    "WindowingError",
    "apply_filter",
    "apply_reference",
    "apply_resampling",
    "convert_units",
    "plan_preprocessing",
    "validate_for_preprocessing",
]
