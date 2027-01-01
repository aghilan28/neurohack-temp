"""Phase 5 unit tests for TimeDomainExtractor (synthetic signals)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import ChannelMeta, DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.features import FeatureExtractionError, TimeDomainExtractor


def _make_epoched(arr: np.ndarray) -> EEGDataset:
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_td", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=arr,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(256.0),
        channels=tuple(ChannelMeta(index=i, original_label=f"C{i}") for i in range(arr.shape[1])),
    )


def test_time_domain_known_values_and_naming():
    # Simple ramp [0, 1, 2, 3, 4] -> mean=2.0, var=2.0, rms=sqrt(6)
    x = np.array([[[0.0, 1.0, 2.0, 3.0, 4.0]]])
    ds = _make_epoched(x)
    res = TimeDomainExtractor().extract(ds, {"features": ["mean", "var", "rms", "hjorth_activity"], "drop_redundant": False})
    assert res.matrix.shape == (1, 4)
    assert res.feature_names == ("C0__time__mean", "C0__time__var", "C0__time__rms", "C0__time__hjorth_activity")
    assert res.matrix[0, 0] == pytest.approx(2.0)
    assert res.matrix[0, 1] == pytest.approx(2.0)
    assert res.matrix[0, 2] == pytest.approx(np.sqrt(6.0))
    assert res.matrix[0, 3] == pytest.approx(2.0)


def test_time_domain_constant_signal_and_short_signal():
    # Constant signal -> skew, kurtosis, hjorth_mobility/complexity are NaN (not silently zeroed)
    const = np.ones((1, 1, 10), dtype=np.float64) * 5.0
    res = TimeDomainExtractor().extract(_make_epoched(const), {"features": ["mean", "skew", "hjorth_mobility"], "drop_redundant": False})
    assert res.matrix[0, 0] == pytest.approx(5.0)
    assert np.isnan(res.matrix[0, 1])
    assert np.isnan(res.matrix[0, 2])

    # Too short for Hjorth (< 3 samples)
    short = np.ones((1, 1, 2), dtype=np.float64)
    with pytest.raises(FeatureExtractionError):
        TimeDomainExtractor().extract(_make_epoched(short), {"features": ["hjorth_activity"]})
