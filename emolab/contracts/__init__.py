"""Public API for emolab canonical data contracts."""

from __future__ import annotations

from .dataset import (
    CONTRACT_VERSION,
    EXPECTED_AXES,
    ChannelMeta,
    DatasetIdentity,
    DatasetValidationResult,
    EEGDataset,
    RepresentationType,
)
from .exceptions import (
    ContractError,
    ContractValidationError,
    LabelSpecError,
    MetadataIdentityError,
    PreprocessingStateError,
    RepresentationError,
)
from .field_state import Field, FieldState
from .identity import (
    SampleRef,
    SessionRef,
    StimulusRef,
    TrialRef,
    WindowRef,
    validate_identity_hierarchy,
)
from .labels import LabelSpec, MissingLabelPolicy, TaskType
from .models import ModelInputSpec
from .preprocessing import OperationStatus, PreprocessingState, PreprocessingStepRecord
from .provenance import ProvenanceRecord

__all__ = [
    "CONTRACT_VERSION",
    "EXPECTED_AXES",
    "ChannelMeta",
    "ContractError",
    "ContractValidationError",
    "DatasetIdentity",
    "DatasetValidationResult",
    "EEGDataset",
    "Field",
    "FieldState",
    "LabelSpec",
    "LabelSpecError",
    "MetadataIdentityError",
    "MissingLabelPolicy",
    "ModelInputSpec",
    "OperationStatus",
    "PreprocessingState",
    "PreprocessingStateError",
    "PreprocessingStepRecord",
    "ProvenanceRecord",
    "RepresentationError",
    "RepresentationType",
    "SampleRef",
    "SessionRef",
    "StimulusRef",
    "TaskType",
    "TrialRef",
    "WindowRef",
    "validate_identity_hierarchy",
]
