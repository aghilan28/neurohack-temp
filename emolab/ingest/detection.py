"""Representation detection with explicit ambiguity and confidence reporting."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from emolab.contracts import RepresentationType

from .payload import RawPayload


class RepresentationConfidence(str, Enum):
    CONFIRMED = "confirmed"
    HIGH_CONFIDENCE_CANDIDATE = "high_confidence_candidate"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"
    INCOMPATIBLE = "incompatible"


@dataclass(frozen=True)
class RepresentationDetectionResult:
    representation: Optional[RepresentationType]
    confidence: RepresentationConfidence
    candidates: tuple[RepresentationType, ...]
    reason: str
    requires_confirmation: bool = False


def detect_representation(
    payload: RawPayload,
    *,
    declared_representation: Optional[RepresentationType] = None,
) -> RepresentationDetectionResult:
    """Determine or propose canonical representation from ``RawPayload`` evidence.

    Never forces an ambiguous 2D matrix into continuous_eeg or pre_extracted_features
    without explicit declaration or supporting metadata.
    """
    if declared_representation is not None:
        # Verify compatibility with data dimensions when loaded
        if payload.data is not None:
            ndim = payload.data.ndim
            expected = {
                RepresentationType.CONTINUOUS_EEG: 2,
                RepresentationType.EPOCHED_EEG: 3,
                RepresentationType.PRE_EXTRACTED_FEATURES: 2,
            }[declared_representation]
            if ndim != expected:
                return RepresentationDetectionResult(
                    representation=None,
                    confidence=RepresentationConfidence.INCOMPATIBLE,
                    candidates=(),
                    reason=f"Declared {declared_representation.value} requires {expected}-D data, got {ndim}-D",
                    requires_confirmation=True,
                )
        return RepresentationDetectionResult(
            representation=declared_representation,
            confidence=RepresentationConfidence.CONFIRMED,
            candidates=(declared_representation,),
            reason="Explicitly declared by configuration",
            requires_confirmation=False,
        )

    # Container EEG formats (EDF/BDF/FIF/SET) with sfreq + channels
    if payload.physical_format in {"EDF", "EDF+", "BDF", "BDF+", "FIF", "SET"}:
        if payload.data is not None and payload.data.ndim == 3:
            return RepresentationDetectionResult(
                RepresentationType.EPOCHED_EEG,
                RepresentationConfidence.CONFIRMED,
                (RepresentationType.EPOCHED_EEG,),
                f"{payload.physical_format} 3D epoched container",
            )
        return RepresentationDetectionResult(
            RepresentationType.CONTINUOUS_EEG,
            RepresentationConfidence.CONFIRMED,
            (RepresentationType.CONTINUOUS_EEG,),
            f"{payload.physical_format} container with verified channels and sampling frequency",
        )

    # CSV tabular
    if payload.physical_format == "CSV":
        return RepresentationDetectionResult(
            RepresentationType.PRE_EXTRACTED_FEATURES,
            RepresentationConfidence.HIGH_CONFIDENCE_CANDIDATE,
            (RepresentationType.PRE_EXTRACTED_FEATURES,),
            "Tabular CSV with named columns (requires explicit feature/label column mapping)",
            requires_confirmation=True,
        )

    # Raw array containers (NPY / NPZ / MAT / HDF5)
    shape: Optional[tuple[int, ...]] = None
    if payload.data is not None:
        shape = tuple(payload.data.shape)
    elif len(payload.array_inventory) == 1:
        shape = next(iter(payload.array_inventory.values()))[0]

    if shape is not None:
        if len(shape) == 3:
            return RepresentationDetectionResult(
                RepresentationType.EPOCHED_EEG,
                RepresentationConfidence.HIGH_CONFIDENCE_CANDIDATE,
                (RepresentationType.EPOCHED_EEG,),
                f"3D array shape {shape} (requires explicit axis/sfreq/channel confirmation)",
                requires_confirmation=True,
            )
        if len(shape) == 2:
            return RepresentationDetectionResult(
                representation=None,
                confidence=RepresentationConfidence.AMBIGUOUS,
                candidates=(RepresentationType.CONTINUOUS_EEG, RepresentationType.PRE_EXTRACTED_FEATURES),
                reason=f"2D array shape {shape} is ambiguous (could be channels x time or samples x features)",
                requires_confirmation=True,
            )
        return RepresentationDetectionResult(
            representation=None,
            confidence=RepresentationConfidence.INCOMPATIBLE,
            candidates=(),
            reason=f"Unsupported array dimensionality {len(shape)}-D (shape={shape})",
            requires_confirmation=True,
        )

    return RepresentationDetectionResult(
        representation=None,
        confidence=RepresentationConfidence.UNKNOWN,
        candidates=(),
        reason="Insufficient structural evidence to determine representation",
        requires_confirmation=True,
    )
