"""Phase 1 Adaptability Foundation: 5-stage boundary contracts, ABCs, and provenance helpers.

Intended adaptability flow into the existing canonical ``EEGDataset`` contract:
    Unknown EEG dataset
    -> DiscoveryBoundary (Phase 2 extends)
    -> DatasetInterpreter (Phase 3 extends)
    -> MetadataLabelResolver (Phase 4 extends)
    -> CompatibilityValidator (Phase 4 extends)
    -> CanonicalNormalizer -> EEGDataset -> Existing NeuroVision Intelligence Engine
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.config import EmolabConfig
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    DatasetValidationResult,
    EEGDataset,
    Field,
    FieldState,
    LabelSpec,
    PreprocessingState,
    ProvenanceRecord,
    RepresentationType,
    SampleRef,
)

from .adapters.base import SemanticMapping
from .discovery import DatasetDiscoveryResult, discover_dataset
from .exceptions import CompatibilityValidationError
from .payload import RawPayload


def append_provenance_step(
    provenance: Optional[ProvenanceRecord],
    *,
    component: str,
    step: str,
    source_id: str = "",
    source_path: str = "",
    dataset_id: str = "",
    config_fingerprint: str = "",
) -> ProvenanceRecord:
    """Return an updated ``ProvenanceRecord`` preserving source identity and transformation history."""
    if provenance is None:
        return ProvenanceRecord(
            source_id=source_id or component,
            source_path=source_path,
            dataset_id=dataset_id,
            component=component,
            transformation_history=(step,),
            config_fingerprint=config_fingerprint,
        )
    updates: dict[str, Any] = {
        "component": component,
        "transformation_history": (*provenance.transformation_history, step),
    }
    if dataset_id:
        updates["dataset_id"] = dataset_id
    if config_fingerprint:
        updates["config_fingerprint"] = config_fingerprint
    return provenance.model_copy(update=updates)


@dataclass(frozen=True)
class InterpretationResult:
    """Output of DatasetInterpreter: raw payloads plus structural observations and certainty."""

    discovery: DatasetDiscoveryResult
    payloads: tuple[RawPayload, ...]
    proposed_representation: Optional[RepresentationType] = None
    structural_notes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: Optional[ProvenanceRecord] = None


@dataclass(frozen=True)
class ResolutionResult:
    """Output of MetadataLabelResolver: arrays, identities, labels, and channel metadata ready for validation."""

    identity: DatasetIdentity
    representation_type: RepresentationType
    data: np.ndarray
    axes: tuple[str, ...]
    sampling_frequency: Field[float] = field(default_factory=lambda: Field.unknown("not resolved"))
    units: Field[str] = field(default_factory=lambda: Field.unknown("not resolved"))
    channels: tuple[ChannelMeta, ...] = ()
    feature_names: tuple[str, ...] = ()
    samples: tuple[SampleRef, ...] = ()
    labels: Optional[np.ndarray] = None
    label_spec: Optional[LabelSpec] = None
    preprocessing_state: PreprocessingState = field(default_factory=PreprocessingState)
    allow_nonfinite: bool = False
    require_labels: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: Optional[ProvenanceRecord] = None


class CompatibilityReport(BaseModel):
    """Structured pre-normalization compatibility assessment."""

    model_config = ConfigDict(frozen=True)

    compatible: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    checks: dict[str, str] = {}


@dataclass(frozen=True)
class NormalizationResult:
    """Output of CanonicalNormalizer wrapping the canonical ``EEGDataset`` and validation."""

    dataset: EEGDataset
    compatibility: CompatibilityReport
    validation: DatasetValidationResult
    provenance: Optional[ProvenanceRecord] = None


class DiscoveryBoundary(ABC):
    """Stage A boundary: locate and inventory available dataset inputs."""

    @abstractmethod
    def discover(self, source: str | Path) -> DatasetDiscoveryResult:
        """Discover candidate files under ``source`` without mutating them."""


class DatasetInterpreter(ABC):
    """Stage B boundary: translate physical dataset structures into ``InterpretationResult``."""

    @abstractmethod
    def interpret(
        self,
        discovery: DatasetDiscoveryResult,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
    ) -> InterpretationResult:
        """Inspect and read discovered files into structured ``RawPayload``s."""


class MetadataLabelResolver(ABC):
    """Stage C boundary: resolve identities, labels, units, and channel metadata."""

    @abstractmethod
    def resolve(
        self,
        interpretation: InterpretationResult,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
    ) -> ResolutionResult:
        """Resolve dataset-specific metadata and labels into canonical structures."""


class CompatibilityValidator(ABC):
    """Stage D boundary: verify resolved data satisfies canonical and engine preconditions."""

    @abstractmethod
    def validate(
        self,
        resolved: ResolutionResult,
        *,
        raise_on_error: bool = True,
    ) -> CompatibilityReport:
        """Validate ``resolved`` and return a ``CompatibilityReport``."""


class CanonicalNormalizer(ABC):
    """Stage E boundary: emit a validated canonical ``EEGDataset``."""

    @abstractmethod
    def normalize(
        self,
        resolved: ResolutionResult,
        compatibility: CompatibilityReport,
    ) -> NormalizationResult:
        """Construct and validate ``EEGDataset`` without altering data semantics."""


class DefaultDiscoveryBoundary(DiscoveryBoundary):
    """Default discovery implementation delegating to ``discover_dataset``."""

    def discover(self, source: str | Path) -> DatasetDiscoveryResult:
        return discover_dataset(source)


class DefaultCompatibilityValidator(CompatibilityValidator):
    """Foundational pre-normalization compatibility validator."""

    def validate(
        self,
        resolved: ResolutionResult,
        *,
        raise_on_error: bool = True,
    ) -> CompatibilityReport:
        errors: list[str] = []
        warnings: list[str] = []
        checks: dict[str, str] = {}

        if not isinstance(resolved.data, np.ndarray) or resolved.data.size == 0:
            errors.append("Resolved data array must be a non-empty numpy.ndarray")
            checks["data"] = "FAIL"
        else:
            checks["data"] = "PASS"

        if resolved.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
            if resolved.sampling_frequency.state not in {FieldState.KNOWN, FieldState.DECLARED} or not resolved.sampling_frequency.value:
                errors.append("Signal EEG requires known or declared sampling_frequency")
                checks["sampling_frequency"] = "FAIL"
            else:
                checks["sampling_frequency"] = "PASS"
        else:
            checks["sampling_frequency"] = "NOT_APPLICABLE"

        if resolved.require_labels and resolved.labels is None:
            errors.append("Supervised run requires labels (require_labels=True), but labels are None")
            checks["labels"] = "FAIL"
        elif resolved.labels is None:
            warnings.append("Labels are absent (inference-only / unsupervised mode)")
            checks["labels"] = "WARNING"
        else:
            checks["labels"] = "PASS"

        if resolved.channels and resolved.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
            ch_axis = 0 if resolved.representation_type == RepresentationType.CONTINUOUS_EEG else 1
            if isinstance(resolved.data, np.ndarray) and resolved.data.ndim > ch_axis and len(resolved.channels) != resolved.data.shape[ch_axis]:
                errors.append(
                    f"Channel metadata count ({len(resolved.channels)}) != data channel dimension ({resolved.data.shape[ch_axis]})"
                )
                checks["channels"] = "FAIL"
            else:
                checks["channels"] = "PASS"

        report = CompatibilityReport(
            compatible=not errors,
            errors=tuple(errors),
            warnings=tuple(warnings),
            checks=checks,
        )
        if not report.compatible and raise_on_error:
            raise CompatibilityValidationError(
                f"Compatibility validation failed: {list(report.errors)}",
                context={"errors": list(report.errors), "checks": report.checks},
            )
        return report
