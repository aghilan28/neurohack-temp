"""Preprocessing policy engine and configurable profiles (P0, P1, P2)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from emolab.config import EmolabConfig
from emolab.contracts import EEGDataset, FieldState, RepresentationType


class PreprocessingProfile(str, Enum):
    """Policy groupings (not universal EEG standards)."""

    P0_PRESERVE_VALIDATE = "P0"
    P1_STANDARD_CONFIGURED = "P1"
    P2_EXTENDED_QC = "P2"


class OperationDisposition(str, Enum):
    REQUIRED = "required"
    OPTIONAL = "optional"
    ALREADY_APPLIED = "already_applied"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"
    NEEDS_CONFIRMATION = "needs_confirmation"
    NOT_APPLICABLE = "not_applicable"


class PlannedOperation(BaseModel):
    model_config = ConfigDict(frozen=True)

    operation: str
    disposition: OperationDisposition
    reason: str
    params: dict[str, Any] = {}


class PreprocessingPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile: PreprocessingProfile
    representation: RepresentationType
    operations: tuple[PlannedOperation, ...]
    can_execute: bool
    blocking_reasons: tuple[str, ...] = ()


def plan_preprocessing(
    dataset: EEGDataset,
    config: Optional[EmolabConfig] = None,
    *,
    profile: PreprocessingProfile = PreprocessingProfile.P1_STANDARD_CONFIGURED,
    target_unit: Optional[str] = None,
    target_sfreq: Optional[float] = None,
) -> PreprocessingPlan:
    """Build an explicit preprocessing plan without mutating or executing."""
    ops: list[PlannedOperation] = []
    blockers: list[str] = []
    rep = dataset.representation_type
    prep_cfg = config.preprocessing if config else None
    sig_cfg = config.signal if config else None

    # 1. Validation is always required
    ops.append(PlannedOperation(
        operation="validate",
        disposition=OperationDisposition.REQUIRED,
        reason="Numerical and metadata validation",
    ))

    # Pre-extracted features: raw signal ops are NOT_APPLICABLE
    if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
        for raw_op in ("unit_conversion", "bandpass", "notch", "reference", "resample", "window"):
            ops.append(PlannedOperation(
                operation=raw_op,
                disposition=OperationDisposition.NOT_APPLICABLE,
                reason="Raw EEG operation is not applicable to pre_extracted_features",
            ))
        if profile == PreprocessingProfile.P2_EXTENDED_QC or (prep_cfg and prep_cfg.qc_enabled):
            ops.append(PlannedOperation(
                operation="qc",
                disposition=OperationDisposition.REQUIRED,
                reason="Feature-level QC",
            ))
        return PreprocessingPlan(
            profile=profile,
            representation=rep,
            operations=tuple(ops),
            can_execute=True,
        )

    # Raw / Epoched EEG
    if profile == PreprocessingProfile.P0_PRESERVE_VALIDATE:
        ops.append(PlannedOperation(
            operation="qc",
            disposition=OperationDisposition.OPTIONAL,
            reason="P0 preserves raw values; optional non-mutating QC",
        ))
        return PreprocessingPlan(profile=profile, representation=rep, operations=tuple(ops), can_execute=True)

    # Check sampling frequency availability for P1/P2 signal transforms
    sfreq_known = dataset.sampling_frequency.state in {FieldState.KNOWN, FieldState.DECLARED}

    # Unit conversion
    if target_unit is not None:
        if dataset.units.state not in {FieldState.KNOWN, FieldState.DECLARED}:
            ops.append(PlannedOperation(
                operation="unit_conversion",
                disposition=OperationDisposition.NEEDS_CONFIRMATION,
                reason="Source unit is unknown/missing; cannot guess conversion factor",
                params={"target_unit": target_unit},
            ))
            blockers.append("Cannot convert units when source unit is unknown")
        elif dataset.units.value == target_unit:
            ops.append(PlannedOperation(
                operation="unit_conversion",
                disposition=OperationDisposition.ALREADY_APPLIED,
                reason=f"Units already in {target_unit}",
            ))
        else:
            ops.append(PlannedOperation(
                operation="unit_conversion",
                disposition=OperationDisposition.REQUIRED,
                reason=f"Convert {dataset.units.value} -> {target_unit}",
                params={"target_unit": target_unit},
            ))

    # Bandpass
    if prep_cfg and prep_cfg.band_hz is not None:
        if dataset.preprocessing_state.bandpass_status.value == "performed":
            ops.append(PlannedOperation(
                operation="bandpass",
                disposition=OperationDisposition.ALREADY_APPLIED,
                reason="Bandpass already recorded in PreprocessingState",
            ))
        elif not sfreq_known:
            ops.append(PlannedOperation(
                operation="bandpass",
                disposition=OperationDisposition.INVALID,
                reason="Cannot bandpass filter without known/declared sampling_frequency",
            ))
            blockers.append("sampling_frequency required for bandpass")
        else:
            ops.append(PlannedOperation(
                operation="bandpass",
                disposition=OperationDisposition.REQUIRED,
                reason="Configured bandpass filter",
                params={"low_hz": prep_cfg.band_hz[0], "high_hz": prep_cfg.band_hz[1]},
            ))

    # Notch
    notch_hz = (prep_cfg.notch_hz if prep_cfg and prep_cfg.notch_hz else None) or (sig_cfg.powerline_hz if sig_cfg else None)
    if notch_hz is not None:
        if dataset.preprocessing_state.notch_status.value == "performed":
            ops.append(PlannedOperation(
                operation="notch",
                disposition=OperationDisposition.ALREADY_APPLIED,
                reason="Notch already recorded in PreprocessingState",
            ))
        elif not sfreq_known:
            ops.append(PlannedOperation(
                operation="notch",
                disposition=OperationDisposition.INVALID,
                reason="Cannot notch filter without known/declared sampling_frequency",
            ))
            blockers.append("sampling_frequency required for notch")
        else:
            ops.append(PlannedOperation(
                operation="notch",
                disposition=OperationDisposition.REQUIRED,
                reason=f"Configured powerline notch at {notch_hz} Hz",
                params={"freq_hz": notch_hz},
            ))

    # Reference
    if prep_cfg and prep_cfg.reference is not None:
        if dataset.preprocessing_state.reference_status.value == "performed":
            ops.append(PlannedOperation(
                operation="reference",
                disposition=OperationDisposition.ALREADY_APPLIED,
                reason="Reference already recorded in PreprocessingState",
            ))
        else:
            ops.append(PlannedOperation(
                operation="reference",
                disposition=OperationDisposition.REQUIRED,
                reason=f"Configured reference scheme: {prep_cfg.reference}",
                params={"scheme": prep_cfg.reference},
            ))

    # Resample
    eff_target_sfreq = target_sfreq or (prep_cfg.resample_hz if prep_cfg else None)
    if eff_target_sfreq is not None:
        if not sfreq_known:
            ops.append(PlannedOperation(
                operation="resample",
                disposition=OperationDisposition.INVALID,
                reason="Cannot resample without known/declared sampling_frequency",
            ))
            blockers.append("sampling_frequency required for resampling")
        elif float(dataset.sampling_frequency.value) == float(eff_target_sfreq):
            ops.append(PlannedOperation(
                operation="resample",
                disposition=OperationDisposition.ALREADY_APPLIED,
                reason=f"Sampling frequency already matches {eff_target_sfreq} Hz",
            ))
        else:
            ops.append(PlannedOperation(
                operation="resample",
                disposition=OperationDisposition.REQUIRED,
                reason=f"Resample {dataset.sampling_frequency.value} -> {eff_target_sfreq} Hz",
                params={"target_sfreq": eff_target_sfreq},
            ))

    # QC
    if profile == PreprocessingProfile.P2_EXTENDED_QC or (prep_cfg and prep_cfg.qc_enabled):
        ops.append(PlannedOperation(
            operation="qc",
            disposition=OperationDisposition.REQUIRED,
            reason="Signal/epoch quality control",
        ))

    return PreprocessingPlan(
        profile=profile,
        representation=rep,
        operations=tuple(ops),
        can_execute=len(blockers) == 0,
        blocking_reasons=tuple(blockers),
    )
