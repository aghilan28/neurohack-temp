"""Phase 5 unit tests for FrequencyDomainExtractor and Differential Entropy (synthetic)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from emolab.contracts import ChannelMeta, DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.features import FeatureExtractionError, FrequencyDomainExtractor


def test_frequency_domain_sinusoid_peak_and_de():
    sfreq = 256.0
    t = np.arange(512, dtype=np.float64) / sfreq
    # 10 Hz alpha sinusoid
    sig = np.sin(2.0 * np.pi * 10.0 * t)[None, None, :]
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_fd", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=sig,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(sfreq),
        channels=(ChannelMeta(index=0, original_label="Oz"),),
    )
    res = FrequencyDomainExtractor().extract(ds, {"de_mode": "broadband"})
    name_to_idx = {n: i for i, n in enumerate(res.feature_names)}
    assert res.matrix[0, name_to_idx["Oz__freq__peak_freq"]] == pytest.approx(10.0, abs=1.5)
    # Alpha relative power should dominate
    assert res.matrix[0, name_to_idx["Oz__freq__rel_power__alpha"]] > 0.85

    expected_de = 0.5 * math.log(2.0 * math.pi * math.e * float(np.var(sig)))
    assert res.matrix[0, name_to_idx["Oz__freq__de_broadband"]] == pytest.approx(expected_de, rel=1e-6)


def test_frequency_domain_nyquist_and_constant_signal():
    sfreq = 100.0
    ds_const = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_const", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.ones((1, 1, 64), dtype=np.float64),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(sfreq),
    )
    res = FrequencyDomainExtractor().extract(ds_const)
    # Constant signal has zero variance -> DE and relative power are NaN
    assert np.isnan(res.matrix[0, -1])

    # Band exceeding Nyquist (50 Hz) rejected
    with pytest.raises(FeatureExtractionError):
        FrequencyDomainExtractor().extract(ds_const, {"bands_hz": {"bad": (10.0, 60.0)}})
