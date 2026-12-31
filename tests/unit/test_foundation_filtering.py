"""Work Package B1: Functional verification of foundation.signal_processing.filtering."""

from __future__ import annotations

import numpy as np
import pytest

from foundation.signal_processing.filtering.filters import FilteringEngine, FilteringError


def _band_power(x: np.ndarray, sfreq: float, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sfreq)
    return float(spec[(freqs >= lo) & (freqs < hi)].sum())


def test_filtering_bandpass_and_no_mutation(synthetic_eeg_signal):
    data, sfreq, _ = synthetic_eeg_signal
    orig = data.copy()
    eng = FilteringEngine()
    out, cfg = eng.bandpass(data, sfreq, 1.0, 40.0)
    assert np.array_equal(data, orig), "Input array was mutated"
    assert out.shape == data.shape
    assert np.isfinite(out).all()
    assert cfg.filter_type.value == "bandpass"
    # 50 Hz and 60 Hz should be strongly attenuated relative to 10 Hz
    assert _band_power(out[0], sfreq, 45.0, 65.0) < 0.05 * _band_power(data[0], sfreq, 45.0, 65.0)


def test_filtering_highpass_and_lowpass(synthetic_multi_sfreq_signal):
    data, sfreq, _ = synthetic_multi_sfreq_signal
    eng = FilteringEngine()
    hp, hp_cfg = eng.highpass(data, sfreq, 1.0)
    lp, lp_cfg = eng.lowpass(data, sfreq, 30.0)
    assert hp.shape == data.shape and np.isfinite(hp).all()
    assert lp.shape == data.shape and np.isfinite(lp).all()
    assert hp_cfg.filter_type.value == "highpass"
    assert lp_cfg.filter_type.value == "lowpass"


def test_filtering_notch_and_reference(synthetic_eeg_signal):
    data, sfreq, _ = synthetic_eeg_signal
    eng = FilteringEngine()
    notched, n_cfg = eng.notch(data, sfreq, 50.0)
    assert n_cfg.filter_type.value == "notch"
    assert _band_power(notched[0], sfreq, 48.0, 52.0) < 0.1 * _band_power(data[0], sfreq, 48.0, 52.0)

    ref, r_cfg = eng.reference(data, method="average")
    assert r_cfg.filter_type.value == "reference"
    assert np.allclose(ref.mean(axis=0), 0.0, atol=1e-12)


def test_filtering_nyquist_and_short_signal_validation(synthetic_short_signal):
    data, sfreq, _ = synthetic_short_signal
    eng = FilteringEngine()
    # Short signal (12 samples) must succeed without padlen crash
    out, _ = eng.bandpass(data, sfreq, 1.0, 40.0)
    assert out.shape == data.shape
    assert np.isfinite(out).all()

    # Invalid Nyquist / sfreq / ndim must raise FilteringError
    with pytest.raises(FilteringError):
        eng.bandpass(data, sfreq, 1.0, sfreq / 2.0)
    with pytest.raises(FilteringError):
        eng.highpass(data, 0.0, 1.0)
    with pytest.raises(FilteringError):
        eng.lowpass(data[0], sfreq, 30.0)  # 1-D input
