"""Phase 5 unit tests for CovarianceExtractor (SPD) and TensorPreparer (synthetic)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import ChannelMeta, DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.features import (
    CovarianceConfig,
    CovarianceExtractor,
    CovarianceValidationError,
    SPDValidationStatus,
    TensorConfig,
    TensorPreparer,
    TensorPreparationError,
)


def test_covariance_estimators_and_spd_validation():
    rng = np.random.default_rng(7)
    data = rng.standard_normal((3, 4, 64))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_cov", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=data,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(256.0),
        channels=tuple(ChannelMeta(index=i, original_label=f"Ch{i}") for i in range(4)),
    )
    for est in ("empirical", "ledoit_wolf", "oas", "shrunk"):
        res = CovarianceExtractor().extract(ds, CovarianceConfig(estimator=est))
        assert res.matrices.shape == (3, 4, 4)
        assert res.channel_names == ("Ch0", "Ch1", "Ch2", "Ch3")
        assert res.valid is True
        assert all(s == SPDValidationStatus.POSITIVE_DEFINITE for s in res.spd_statuses)

    # Constant channel yields singular/PSD matrix (detected, not silently repaired)
    sing = data.copy()
    sing[:, 0, :] = 0.0
    ds_sing = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_sing", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=sing,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(256.0),
    )
    res_sing = CovarianceExtractor().extract(ds_sing, CovarianceConfig(estimator="empirical"))
    assert res_sing.spd_statuses[0] in (SPDValidationStatus.POSITIVE_SEMIDEFINITE, SPDValidationStatus.INVALID)

    # Pre-extracted features rejected
    feat_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="f", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((4, 3)),
        axes=("samples", "features"),
    )
    with pytest.raises(CovarianceValidationError):
        CovarianceExtractor().extract(feat_ds)


def test_tensor_preparer_shapes_and_rejection():
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_ten", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.ones((2, 3, 50), dtype=np.float64),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(100.0),
        labels=np.array([0, 1]),
    )
    t_res = TensorPreparer().prepare(ds, TensorConfig(axis_order=("trials", "channels", "time", "depth"), dtype="float32"))
    assert t_res.tensor.shape == (2, 3, 50, 1)
    assert t_res.tensor.dtype == np.float32
    assert t_res.duration_seconds == pytest.approx(0.5)

    with pytest.raises(TensorPreparationError):
        TensorPreparer().prepare(ds, TensorConfig(axis_order=("bad", "axes")))
