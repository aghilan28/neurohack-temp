"""Phase 4 unit tests for filtering, referencing, and resampling (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import ChannelMeta, Field, RepresentationType
from emolab.prep import (
    FilteringValidationError,
    ReferencingError,
    ResamplingError,
    apply_filter,
    apply_reference,
    apply_resampling,
)


def test_filtering_continuous_and_epoched_and_nyquist():
    rng = np.random.default_rng(1)
    cont = rng.standard_normal((2, 256))
    orig = cont.copy()
    res = apply_filter(cont, RepresentationType.CONTINUOUS_EEG, Field.known(256.0), operation="bandpass", low_hz=1.0, high_hz=40.0)
    assert np.array_equal(cont, orig)
    assert res.data.shape == (2, 256)

    ep = rng.standard_normal((3, 2, 128))
    res_ep = apply_filter(ep, RepresentationType.EPOCHED_EEG, Field.known(256.0), operation="notch", freq_hz=50.0)
    assert res_ep.data.shape == (3, 2, 128)

    # Nyquist violation
    with pytest.raises(FilteringValidationError):
        apply_filter(cont, RepresentationType.CONTINUOUS_EEG, Field.known(100.0), operation="bandpass", low_hz=1.0, high_hz=50.0)

    # Pre-extracted features rejected
    with pytest.raises(FilteringValidationError):
        apply_filter(np.ones((4, 3)), RepresentationType.PRE_EXTRACTED_FEATURES, Field.not_applicable(), operation="highpass", cutoff_hz=1.0)


def test_referencing_average_and_linked_mastoids():
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    chs = (
        ChannelMeta(index=0, original_label="Fp1"),
        ChannelMeta(index=1, original_label="M1"),
        ChannelMeta(index=2, original_label="M2"),
    )
    avg = apply_reference(data, RepresentationType.CONTINUOUS_EEG, chs, scheme="average")
    assert np.allclose(avg.data.mean(axis=0), 0.0)

    mast = apply_reference(data, RepresentationType.CONTINUOUS_EEG, chs, scheme="linked_mastoids")
    # Mean of M1 (3,4) and M2 (5,6) is (4,5)
    assert np.allclose(mast.data[0], [-3.0, -3.0])

    with pytest.raises(ReferencingError):
        apply_reference(data, RepresentationType.CONTINUOUS_EEG, chs[:2], scheme="linked_mastoids")


def test_resampling_and_skip_same_sfreq():
    data = np.sin(np.linspace(0, 10, 512))[None, :] * np.ones((2, 1))
    res = apply_resampling(data, RepresentationType.CONTINUOUS_EEG, Field.known(256.0), target_sfreq=128.0)
    assert res.resampled is True
    assert res.data.shape == (2, 256)

    same = apply_resampling(data, RepresentationType.CONTINUOUS_EEG, Field.known(256.0), target_sfreq=256.0)
    assert same.resampled is False

    with pytest.raises(ResamplingError):
        apply_resampling(data, RepresentationType.PRE_EXTRACTED_FEATURES, Field.not_applicable(), target_sfreq=128.0)
