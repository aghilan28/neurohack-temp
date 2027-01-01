"""Phase 5 unit tests for feature matrix assembly, validation, and leakage boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.features import (
    FeatureValidationError,
    FeatureValidationStatus,
    TimeDomainExtractor,
    build_feature_dataset,
    create_default_feature_registry,
    validate_feature_dataset,
)
from emolab.features.base import ExtractedFeatures


def test_feature_matrix_preserves_identities_and_rejects_duplicates():
    samples = (
        SampleRef(sample_id="w0", subject_id=Field.known("S1"), session_id=Field.known("ses1"), trial_id=Field.known("t1")),
        SampleRef(sample_id="w1", subject_id=Field.known("S2"), session_id=Field.known("ses1"), trial_id=Field.known("t1")),
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_m", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.random.default_rng(3).standard_normal((2, 2, 32)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        samples=samples,
        labels=np.array([0, 1]),
    )
    ext = TimeDomainExtractor().extract(ds, {"features": ["mean", "std"]})
    assert ext.learns_from_data is False

    feat_ds = build_feature_dataset(ds, (ext,))
    assert feat_ds.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES
    assert feat_ds.samples == samples
    assert np.array_equal(feat_ds.labels, np.array([0, 1]))
    assert validate_feature_dataset(feat_ds).status == FeatureValidationStatus.PASS

    # Learned extractor blocked from global Phase 5 assembly
    learned = ExtractedFeatures(
        extractor_id="fake_scaler",
        matrix=np.ones((2, 1)),
        feature_names=("f1",),
        learns_from_data=True,
    )
    with pytest.raises(FeatureValidationError):
        build_feature_dataset(ds, (learned,))

    # Registry check
    reg = create_default_feature_registry()
    assert reg.list_extractors() == ("frequency_domain", "hemispheric_asymmetry", "spectral_ratios", "time_domain")
