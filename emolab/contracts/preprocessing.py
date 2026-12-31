"""Preprocessing state contract recording already-applied signal operations."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, model_validator

from .exceptions import PreprocessingStateError
from .field_state import Field


class OperationStatus(str, Enum):
    NOT_PERFORMED = "not_performed"
    PERFORMED = "performed"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"
    FAILED = "failed"


class PreprocessingStepRecord(BaseModel):
    """Audit record for a single preprocessing operation."""

    model_config = ConfigDict(frozen=True)

    operation: str
    status: OperationStatus
    order: int
    params: dict[str, Any] = {}
    before_sfreq: Optional[float] = None
    after_sfreq: Optional[float] = None
    source: str = ""
    provenance_hash: str = ""

    @model_validator(mode="after")
    def _validate_step(self) -> "PreprocessingStepRecord":
        if self.order < 0:
            raise PreprocessingStateError(f"Step order must be >= 0, got {self.order}")
        if not self.operation.strip():
            raise PreprocessingStateError("Step operation name must be non-empty")
        return self


class PreprocessingState(BaseModel):
    """Tracks preprocessing already applied to a dataset (state contract only)."""

    model_config = ConfigDict(frozen=True)

    original_sfreq: Field[float] = Field.unknown("original_sfreq not specified")
    current_sfreq: Field[float] = Field.unknown("current_sfreq not specified")
    highpass_status: OperationStatus = OperationStatus.NOT_PERFORMED
    lowpass_status: OperationStatus = OperationStatus.NOT_PERFORMED
    bandpass_status: OperationStatus = OperationStatus.NOT_PERFORMED
    notch_status: OperationStatus = OperationStatus.NOT_PERFORMED
    reference_status: OperationStatus = OperationStatus.NOT_PERFORMED
    reference_scheme: Optional[str] = None
    resampling_status: OperationStatus = OperationStatus.NOT_PERFORMED
    baseline_status: OperationStatus = OperationStatus.NOT_PERFORMED
    artifact_status: OperationStatus = OperationStatus.NOT_PERFORMED
    normalization_status: OperationStatus = OperationStatus.NOT_PERFORMED
    steps: tuple[PreprocessingStepRecord, ...] = ()

    @model_validator(mode="after")
    def _validate_state_consistency(self) -> "PreprocessingState":
        orders = [s.order for s in self.steps]
        if len(orders) != len(set(orders)):
            raise PreprocessingStateError("Duplicate step order indices in PreprocessingState.steps")
        if (
            self.original_sfreq.value is not None
            and self.current_sfreq.value is not None
            and self.original_sfreq.value != self.current_sfreq.value
            and self.resampling_status != OperationStatus.PERFORMED
        ):
            raise PreprocessingStateError(
                "current_sfreq differs from original_sfreq but resampling_status is not PERFORMED"
            )
        if self.reference_status == OperationStatus.PERFORMED and not self.reference_scheme:
            raise PreprocessingStateError("reference_status=PERFORMED requires reference_scheme")
        return self
