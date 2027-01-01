"""Phase 4 synthetic tests: Identity resolution, metadata joins, targets, channels, and canonical normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from emolab.contracts import (
    ChannelMeta,
    Field,
    FieldState,
    OperationStatus,
    RepresentationType,
    TaskType,
)
from emolab.features import FeatureEngine
from emolab.ingest import (
    ChannelCompatibilityError,
    CompatibilityValidationError,
    DatasetProfileConfig,
    DefaultCompatibilityValidator,
    IdentityConflictError,
    IdentityOverride,
    InterpretationResult,
    JoinSpec,
    MappingValidationError,
    MetadataJoinError,
    RawPayload,
    SemanticMapping,
    TargetTransformSpec,
    UniversalCanonicalNormalizer,
    UniversalMetadataLabelResolver,
    apply_target_transform,
    build_preprocessing_state_from_profile,
    discover_dataset,
    execute_metadata_join,
    harmonize_channels,
    resolve_identities,
    resolve_labels_and_targets,
)
from emolab.ingest.profile import PreprocessingHistorySection


def test_identity_precedence_conflicts_and_overrides():
    # Consistent sources resolve cleanly
    ids, audit = resolve_identities(
        [("recording", {"subject_id": "S01", "session_id": "ses1"}), ("sidecar", {"subject_id": "S01"}), ("positional", {"trial_id": "p0"})],
        record_ref="rec0",
        allow_positional_identity=False,
    )
    assert ids["subject_id"].value == "S01"
    assert ids["trial_id"].state == FieldState.MISSING  # positional blocked when flag is False

    # Positional enabled when explicitly declared
    ids_pos, _ = resolve_identities(
        [("positional", {"trial_id": "p0"})],
        record_ref="rec0",
        allow_positional_identity=True,
    )
    assert ids_pos["trial_id"].value == "p0"

    # Conflicting sources raise IdentityConflictError
    with pytest.raises(IdentityConflictError, match="Conflicting 'subject_id'"):
        resolve_identities(
            [("recording", {"subject_id": "S01"}), ("metadata_table", {"subject_id": "S02"})],
            record_ref="rec0",
        )

    # Explicit override with reason resolves conflict traceably
    ids_ov, audit_ov = resolve_identities(
        [("recording", {"subject_id": "S01"}), ("metadata_table", {"subject_id": "S02"})],
        record_ref="rec0",
        overrides=(IdentityOverride(field="subject_id", value="S01_canon", reason="recording header authoritative"),),
    )
    assert ids_ov["subject_id"].value == "S01_canon"
    assert audit_ov["overrides"]["subject_id"]["reason"] == "recording header authoritative"


def test_metadata_joins_validation_and_cardinality():
    meta_df = pd.DataFrame({"subj": ["S1", "S2", "S3"], "age": [22, 25, 30]})
    recs = [{"sid": "S1"}, {"sid": "S2"}]

    # Valid 1:1 join with unused metadata row allowed
    joined, rep = execute_metadata_join(recs, meta_df, JoinSpec(recording_key="sid", metadata_key="subj", cardinality="one_to_one"))
    assert rep.matched_count == 2
    assert rep.unused_metadata_rows == 1
    assert joined[0]["age"] == 22

    # Valid 1:N join
    recs_many = [{"sid": "S1"}, {"sid": "S1"}, {"sid": "S2"}]
    joined_m, rep_m = execute_metadata_join(recs_many, meta_df, JoinSpec(recording_key="sid", metadata_key="subj", cardinality="one_to_many"))
    assert len(joined_m) == 3
    assert rep_m.cardinality == "one_to_many"

    # 1:1 violated by duplicate recording keys
    with pytest.raises(MetadataJoinError, match="one_to_one join violated"):
        execute_metadata_join(recs_many, meta_df, JoinSpec(recording_key="sid", metadata_key="subj", cardinality="one_to_one"))

    # Duplicate metadata keys rejected
    dup_df = pd.DataFrame({"subj": ["S1", "S1"], "age": [22, 23]})
    with pytest.raises(MetadataJoinError, match="Duplicate keys"):
        execute_metadata_join([{"sid": "S1"}], dup_df, JoinSpec(recording_key="sid", metadata_key="subj"))

    # Key type mismatch rejected
    with pytest.raises(MetadataJoinError, match="type mismatch"):
        execute_metadata_join([{"sid": 1}], meta_df, JoinSpec(recording_key="sid", metadata_key="subj"))

    # Unmatched recording rejected
    with pytest.raises(MetadataJoinError, match="Unmatched recording"):
        execute_metadata_join([{"sid": "S99"}], meta_df, JoinSpec(recording_key="sid", metadata_key="subj"))


def test_labels_continuous_ratings_and_target_transforms():
    # Non-zero-indexed integer labels re-encoded deterministically with original_values preserved
    arr, lspec, _ = resolve_labels_and_targets([1, 3, 1, 3])
    assert arr.tolist() == [0, 1, 0, 1]
    assert lspec.original_values == (1, 3)

    # Inference without labels allowed when require_labels=False
    arr_inf, lspec_inf, _ = resolve_labels_and_targets(None, require_labels=False)
    assert arr_inf is None and lspec_inf is None

    # Continuous ratings preserved without automatic binarization
    valence = np.array([3.5, 5.0, 7.8])
    arr_c, lspec_c, ratings_c = resolve_labels_and_targets(
        None,
        continuous_ratings={"valence": valence},
        require_labels=False,
    )
    assert arr_c is None
    assert lspec_c.task_type == TaskType.CONTINUOUS_REGRESSION
    assert np.array_equal(ratings_c["valence"], valence)

    # Explicit threshold transform (>= 5.0)
    spec_t = TargetTransformSpec(source_dimension="valence", transform_type="threshold", threshold=5.0, operator=">=")
    derived, lspec_t = apply_target_transform(valence, spec_t)
    assert derived.tolist() == [0, 1, 1]
    assert lspec_t.transform_params["threshold"] == 5.0

    # Missing threshold rejected
    with pytest.raises(MappingValidationError, match="requires explicit threshold"):
        apply_target_transform(valence, TargetTransformSpec(source_dimension="valence", transform_type="threshold"))


def test_channel_harmonization_policies():
    chs = (
        ChannelMeta(index=0, original_label="C4", channel_type="eeg"),
        ChannelMeta(index=1, original_label="C3", channel_type="eeg"),
        ChannelMeta(index=2, original_label="ECG", channel_type="ecg"),
    )
    data = np.array([
        [[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]],
    ])

    # Strict rejects order mismatch
    with pytest.raises(ChannelCompatibilityError, match="Strict channel mismatch"):
        harmonize_channels(data, chs, policy="strict", expected_channels=("C3", "C4", "ECG"))

    # Reorder aligns signal & metadata by exact name
    reord = harmonize_channels(data, chs, policy="reorder", expected_channels=("C3", "C4", "ECG"))
    assert [c.original_label for c in reord.channels] == ["C3", "C4", "ECG"]
    assert np.array_equal(reord.data[0, 0], [3.0, 4.0])

    # Select explicitly excludes peripheral ECG
    sel = harmonize_channels(data, chs, policy="select", expected_channels=("C3", "C4"))
    assert [c.original_label for c in sel.channels] == ["C3", "C4"]
    assert sel.data.shape == (1, 2, 2)


def test_preprocessing_history_and_end_to_end_canonical_normalization(tmp_path: Path):
    # Unknown preprocessing history stays UNKNOWN
    ps_unk = build_preprocessing_state_from_profile(None, sfreq=Field.known(128.0))
    assert ps_unk.bandpass_status == OperationStatus.UNKNOWN
    assert ps_unk.reference_status == OperationStatus.UNKNOWN

    ps_known = build_preprocessing_state_from_profile(
        PreprocessingHistorySection(filtered=True, notch_applied=False, referenced="average"),
        sfreq=Field.known(128.0),
    )
    assert ps_known.bandpass_status == OperationStatus.PERFORMED
    assert ps_known.notch_status == OperationStatus.NOT_PERFORMED
    assert ps_known.reference_scheme == "average"

    # End-to-end: InterpretationResult -> UniversalMetadataLabelResolver -> CompatibilityValidator -> CanonicalNormalizer -> FeatureEngine
    dummy_f = tmp_path / "sub-01_eeg.npz"
    dummy_f.write_bytes(b"placeholder")
    disc = discover_dataset(dummy_f)

    rng = np.random.default_rng(11)
    pld = RawPayload(
        source_path=str(dummy_f),
        physical_format="NPZ",
        reader_id="numpy_npz",
        data=rng.normal(size=(4, 3, 64)),
        sampling_frequency=Field.known(128.0),
        channel_labels=Field.known(("C4", "C3", "ECG")),
        raw_metadata={"continuous_ratings": {"valence": np.array([2.0, 4.5, 6.0, 8.0])}},
    )
    interp = InterpretationResult(
        discovery=disc,
        payloads=(pld,),
        proposed_representation=RepresentationType.EPOCHED_EEG,
    )
    prof = DatasetProfileConfig.model_validate({
        "schema_version": "1.0.0",
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "harm_ds", "version": "1.0"},
        "structure": {"representation": "epoched_eeg"},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
        "channels": {"names": ("C4", "C3", "ECG")},
        "channel_policy": {"selected_channels": ("C3", "C4"), "channel_types": {"C3": "eeg", "C4": "eeg", "ECG": "ecg"}},
        "identities": {"filename_regex": r"(sub-\d+)"},
        "preprocessing": {"filtered": True, "referenced": "average"},
    })
    resolved = UniversalMetadataLabelResolver().resolve(
        interp,
        profile=prof,
        mapping=SemanticMapping(require_labels=True),
        target_transform=TargetTransformSpec(source_dimension="valence", threshold=5.0),
        channel_policy="select",
    )
    compat = DefaultCompatibilityValidator().validate(resolved)
    norm = UniversalCanonicalNormalizer().normalize(resolved, compat)
    ds = norm.dataset

    assert ds.data.shape == (4, 2, 64)
    assert [c.original_label for c in ds.channels] == ["C3", "C4"]
    assert all(s.subject_id.value == "sub-01" for s in ds.samples)
    assert ds.labels.tolist() == [0, 0, 1, 1]
    assert np.array_equal(ds.metadata["continuous_ratings"]["valence"], np.array([2.0, 4.5, 6.0, 8.0]))
    assert ds.preprocessing_state.bandpass_status == OperationStatus.PERFORMED
    assert ds.provenance.transformation_history == ("resolve_metadata_and_labels", "normalize_to_eeg_dataset")

    # Downstream intelligence engine compatibility check
    feat_ds, _ = FeatureEngine().extract_tabular(ds)
    assert feat_ds.data.shape[0] == 4

    # Incompatible sfreq rejected
    prof_bad_sf = prof.model_copy(update={"sampling": prof.sampling.model_copy(update={"sfreq_hz": 256.0})})
    with pytest.raises(CompatibilityValidationError, match="Sampling frequency mismatch"):
        UniversalMetadataLabelResolver().resolve(interp, profile=prof_bad_sf)
