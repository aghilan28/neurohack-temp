"""Phase 2 unit tests for emolab.contracts (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from emolab.contracts import (
    ChannelMeta,
    ContractValidationError,
    DatasetIdentity,
    EEGDataset,
    Field,
    FieldState,
    LabelSpec,
    LabelSpecError,
    MetadataIdentityError,
    ModelInputSpec,
    OperationStatus,
    PreprocessingState,
    PreprocessingStateError,
    PreprocessingStepRecord,
    RepresentationError,
    RepresentationType,
    SampleRef,
    TaskType,
    TrialRef,
    WindowRef,
    validate_identity_hierarchy,
)


def _ident() -> DatasetIdentity:
    return DatasetIdentity(dataset_id="synth_ds", dataset_version="v1", logical_name="synth")


def test_field_state_valid_and_contradictory():
    f_known = Field.known(256.0, source="edf_header")
    assert f_known.is_observed_or_declared and not f_known.is_blocking
    f_decl = Field.declared(50.0, source="config")
    assert f_decl.is_observed_or_declared
    f_inf = Field.inferred("uV", inference_rule="amplitude_range")
    assert not f_inf.is_observed_or_declared
    assert Field.unknown().is_blocking
    assert Field.missing().state == FieldState.MISSING
    assert Field.not_applicable().state == FieldState.NOT_APPLICABLE
    assert Field.invalid("bad header").is_blocking

    with pytest.raises(ValidationError):
        Field(state=FieldState.KNOWN, value=None)
    with pytest.raises(ValidationError):
        Field(state=FieldState.UNKNOWN, value=123)
    with pytest.raises(ValidationError):
        Field(state=FieldState.INFERRED, value=123, inference_rule="")


def test_eeg_dataset_three_representations():
    # 1. Continuous EEG (no labels required)
    cont = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.zeros((2, 128), dtype=np.float64),
        axes=("channels", "time"),
        sampling_frequency=Field.known(256.0),
        channels=(ChannelMeta(index=0, original_label="Fp1"), ChannelMeta(index=1, original_label="Fp2")),
    )
    assert cont.validate().valid

    # 2. Epoched EEG
    ep = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.ones((4, 2, 64), dtype=np.float64),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.declared(128.0),
        labels=np.array([0, 1, 0, 1]),
    )
    assert ep.validate().valid

    # 3. Pre-extracted features (sfreq NOT_APPLICABLE)
    feat = EEGDataset(
        identity=_ident(),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((5, 3), dtype=np.float64),
        axes=("samples", "features"),
        feature_names=("f1", "f2", "f3"),
        labels=np.array([0, 1, 0, 1, 0]),
    )
    assert feat.validate().valid


def test_eeg_dataset_validation_rejects_bad_inputs():
    # Empty array
    with pytest.raises(RepresentationError):
        EEGDataset(
            identity=_ident(),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=np.zeros((2, 0), dtype=np.float64),
            axes=("channels", "time"),
            sampling_frequency=Field.known(256.0),
        )
    # NaN rejected by default
    arr = np.ones((2, 16), dtype=np.float64)
    arr[0, 3] = np.nan
    with pytest.raises(RepresentationError):
        EEGDataset(
            identity=_ident(),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=arr,
            axes=("channels", "time"),
            sampling_frequency=Field.known(256.0),
        )
    # Features masquerading with ChannelMeta
    with pytest.raises(RepresentationError):
        EEGDataset(
            identity=_ident(),
            representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
            data=np.ones((3, 2), dtype=np.float64),
            axes=("samples", "features"),
            channels=(ChannelMeta(index=0, original_label="Fp1"),),
        )
    # Label length mismatch
    with pytest.raises(ContractValidationError):
        EEGDataset(
            identity=_ident(),
            representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
            data=np.ones((3, 2), dtype=np.float64),
            axes=("samples", "features"),
            labels=np.array([0, 1]),
        )


def test_identity_hierarchy_composite_and_nesting():
    t1 = TrialRef(trial_id=Field.known("t1"), subject_id=Field.known("s1"), session_id=Field.known("ses1"))
    t2 = TrialRef(trial_id=Field.known("t1"), subject_id=Field.known("s2"), session_id=Field.known("ses1"))
    s1 = SampleRef(sample_id="smp1", subject_id=Field.known("s1"), session_id=Field.known("ses1"), trial_id=Field.known("t1"))
    w1 = WindowRef(window_id="w1", parent_trial_key=t1.composite_key, start_sample=0, end_sample=64)
    validate_identity_hierarchy((s1,), (t1, t2), (w1,))

    # Duplicate composite trial key
    with pytest.raises(MetadataIdentityError):
        validate_identity_hierarchy((s1,), (t1, t1))

    # Broken parent reference
    s_bad = SampleRef(sample_id="smp_bad", subject_id=Field.known("s9"), session_id=Field.known("ses1"), trial_id=Field.known("t1"))
    with pytest.raises(MetadataIdentityError):
        validate_identity_hierarchy((s_bad,), (t1,))


def test_label_spec_and_preprocessing_state_and_model_spec():
    ls = LabelSpec(
        target_name="valence",
        task_type=TaskType.BINARY_CLASSIFICATION,
        canonical_mapping={"low": 0, "high": 1},
        class_names=("low", "high"),
        class_ids=(0, 1),
    )
    assert not ls.has_unknown_labels

    # Silent binarization of continuous ratings rejected
    with pytest.raises((LabelSpecError, ValidationError)):
        LabelSpec(
            target_name="valence_cont",
            task_type=TaskType.CONTINUOUS_REGRESSION,
            class_names=("low", "high"),
            class_ids=(0, 1),
        )

    ps = PreprocessingState(
        original_sfreq=Field.known(256.0),
        current_sfreq=Field.known(256.0),
        bandpass_status=OperationStatus.PERFORMED,
        steps=(PreprocessingStepRecord(operation="bandpass", status=OperationStatus.PERFORMED, order=0),),
    )
    assert len(ps.steps) == 1

    # Duplicate order rejected
    with pytest.raises((PreprocessingStateError, ValidationError)):
        PreprocessingState(
            steps=(
                PreprocessingStepRecord(operation="bandpass", status=OperationStatus.PERFORMED, order=0),
                PreprocessingStepRecord(operation="notch", status=OperationStatus.PERFORMED, order=0),
            )
        )

    ms = ModelInputSpec(
        model_id="L1",
        supported_representations=(RepresentationType.PRE_EXTRACTED_FEATURES,),
        expected_ndim=2,
        required_axes=("samples", "features"),
    )
    assert ms.expected_ndim == 2
