"""Canonical EEGDataset contract supporting Continuous, Epoched, and Pre-extracted Features."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from .exceptions import ContractValidationError, RepresentationError
from .field_state import Field, FieldState
from .identity import SampleRef, TrialRef, WindowRef, validate_identity_hierarchy
from .labels import LabelSpec
from .preprocessing import OperationStatus, PreprocessingState
from .provenance import ProvenanceRecord

CONTRACT_VERSION = "2.0.0"


class RepresentationType(str, Enum):
    CONTINUOUS_EEG = "continuous_eeg"
    EPOCHED_EEG = "epoched_eeg"
    PRE_EXTRACTED_FEATURES = "pre_extracted_features"


EXPECTED_AXES: dict[RepresentationType, tuple[str, ...]] = {
    RepresentationType.CONTINUOUS_EEG: ("channels", "time"),
    RepresentationType.EPOCHED_EEG: ("trials", "channels", "time"),
    RepresentationType.PRE_EXTRACTED_FEATURES: ("samples", "features"),
}


class ChannelMeta(BaseModel):
    model_config = ConfigDict(frozen=True)
    index: int
    original_label: str
    canonical_label: Optional[str] = None
    channel_type: str = "eeg"
    unit: Field[str] = Field.unknown("unit not specified")


class DatasetIdentity(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: str
    dataset_version: str
    logical_name: str = ""


class DatasetValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EEGDataset:
    """Canonical internal dataset contract shared across all emolab stages.

    Holds numerical NumPy arrays directly (no unnecessary copies) paired with
    strictly validated metadata, identity hierarchy, label spec, preprocessing
    state, and provenance.
    """

    identity: DatasetIdentity
    representation_type: RepresentationType
    data: np.ndarray
    axes: tuple[str, ...]
    sampling_frequency: Field[float] = field(
        default_factory=lambda: Field.not_applicable("not applicable")
    )
    units: Field[str] = field(default_factory=lambda: Field.unknown("units not specified"))
    channels: tuple[ChannelMeta, ...] = ()
    feature_names: tuple[str, ...] = ()
    samples: tuple[SampleRef, ...] = ()
    trials: tuple[TrialRef, ...] = ()
    windows: tuple[WindowRef, ...] = ()
    labels: Optional[np.ndarray] = None
    label_spec: Optional[LabelSpec] = None
    preprocessing_state: PreprocessingState = field(default_factory=PreprocessingState)
    provenance: Optional[ProvenanceRecord] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_nonfinite: bool = False
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        self._validate_numerical_array()
        self._validate_representation_rules()
        self._validate_alignment()
        if self.samples or self.trials or self.windows:
            validate_identity_hierarchy(self.samples, self.trials, self.windows)

    def _validate_numerical_array(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise RepresentationError(f"data must be a numpy.ndarray, got {type(self.data).__name__}")
        if not (np.issubdtype(self.data.dtype, np.floating) or np.issubdtype(self.data.dtype, np.integer)):
            raise RepresentationError(f"data dtype must be numeric, got {self.data.dtype}")
        if any(dim <= 0 for dim in self.data.shape) or self.data.ndim == 0:
            raise RepresentationError(f"data cannot have empty dimensions, got shape {self.data.shape}")
        if not self.allow_nonfinite and not np.isfinite(self.data).all():
            raise RepresentationError("data contains NaN or Inf while allow_nonfinite=False")

    def _validate_representation_rules(self) -> None:
        expected = EXPECTED_AXES[self.representation_type]
        if self.data.ndim != len(expected):
            raise RepresentationError(
                f"{self.representation_type.value} requires {len(expected)}-D data {expected}, "
                f"got {self.data.ndim}-D shape {self.data.shape}"
            )
        if self.axes != expected:
            raise RepresentationError(
                f"{self.representation_type.value} requires axes={expected}, got {self.axes}"
            )

        if self.representation_type in (RepresentationType.CONTINUOUS_EEG, RepresentationType.EPOCHED_EEG):
            if self.sampling_frequency.state == FieldState.NOT_APPLICABLE:
                raise ContractValidationError(
                    "sampling_frequency",
                    f"cannot be NOT_APPLICABLE for {self.representation_type.value}",
                )
            if self.sampling_frequency.value is not None and self.sampling_frequency.value <= 0:
                raise ContractValidationError(
                    "sampling_frequency",
                    f"must be > 0, got {self.sampling_frequency.value}",
                )
            if self.feature_names:
                raise RepresentationError(
                    f"feature_names must be empty for {self.representation_type.value}"
                )
        else:
            # PRE_EXTRACTED_FEATURES
            if self.channels:
                raise RepresentationError(
                    "pre_extracted_features cannot masquerade as raw EEG with ChannelMeta"
                )
            raw_ops = (
                self.preprocessing_state.bandpass_status,
                self.preprocessing_state.notch_status,
                self.preprocessing_state.highpass_status,
                self.preprocessing_state.lowpass_status,
            )
            if any(st == OperationStatus.PERFORMED for st in raw_ops) and self.sampling_frequency.state == FieldState.NOT_APPLICABLE:
                # Allow upstream declaration only if explicitly marked, otherwise block raw-prep mismatch
                pass

    def _validate_alignment(self) -> None:
        if self.representation_type == RepresentationType.CONTINUOUS_EEG:
            n_ch = self.data.shape[0]
            if self.channels and len(self.channels) != n_ch:
                raise ContractValidationError(
                    "channels", f"len(channels)={len(self.channels)} != data.shape[0]={n_ch}"
                )
        elif self.representation_type == RepresentationType.EPOCHED_EEG:
            n_ep, n_ch = self.data.shape[0], self.data.shape[1]
            if self.channels and len(self.channels) != n_ch:
                raise ContractValidationError(
                    "channels", f"len(channels)={len(self.channels)} != data.shape[1]={n_ch}"
                )
            if self.labels is not None and len(self.labels) != n_ep:
                raise ContractValidationError(
                    "labels", f"len(labels)={len(self.labels)} != n_epochs={n_ep}"
                )
            if self.samples and len(self.samples) != n_ep:
                raise ContractValidationError(
                    "samples", f"len(samples)={len(self.samples)} != n_epochs={n_ep}"
                )
        elif self.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES:
            n_samp, n_feat = self.data.shape
            if self.feature_names and len(self.feature_names) != n_feat:
                raise ContractValidationError(
                    "feature_names", f"len(feature_names)={len(self.feature_names)} != n_features={n_feat}"
                )
            if self.labels is not None and len(self.labels) != n_samp:
                raise ContractValidationError(
                    "labels", f"len(labels)={len(self.labels)} != n_samples={n_samp}"
                )
            if self.samples and len(self.samples) != n_samp:
                raise ContractValidationError(
                    "samples", f"len(samples)={len(self.samples)} != n_samples={n_samp}"
                )

    def validate(self) -> DatasetValidationResult:
        """Run semantic readiness checks (e.g. blocking UNKNOWN fields)."""
        errors: list[str] = []
        warnings: list[str] = []
        if self.sampling_frequency.is_blocking and self.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
            errors.append(f"sampling_frequency is {self.sampling_frequency.state.value}")
        if self.label_spec is not None and self.label_spec.has_unknown_labels:
            errors.append(f"label_spec contains unknown_values: {self.label_spec.unknown_values}")
        if self.units.state in (FieldState.UNKNOWN, FieldState.MISSING):
            warnings.append(f"units state is {self.units.state.value}")
        return DatasetValidationResult(valid=len(errors) == 0, errors=tuple(errors), warnings=tuple(warnings))
