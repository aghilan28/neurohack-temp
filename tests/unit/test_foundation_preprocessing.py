"""Work Package B3: Functional verification of foundation.signal_processing.preprocessing."""

from __future__ import annotations

import inspect
import numpy as np

from foundation.signal_processing.preprocessing.pipeline import ProcessingPipeline


def test_preprocessing_pipeline_run_and_no_mutation(synthetic_eeg_signal):
    data, sfreq, channels = synthetic_eeg_signal
    orig = data.copy()
    pipe = ProcessingPipeline()
    clean, steps, filter_cfgs, removals, addressed = pipe.run(
        data, sfreq, channels, (), powerline_hz=50.0, band=(0.5, 40.0)
    )
    assert np.array_equal(data, orig), "Pipeline mutated input array"
    assert clean.shape == data.shape
    assert np.isfinite(clean).all()
    ops = [s.operation for s in steps]
    assert ops == ["bandpass", "notch"]
    assert len(filter_cfgs) == 2
    assert removals == ()
    assert addressed == ()
    # Fingerprints must be populated and distinct when signal changes
    assert steps[0].input_fingerprint != steps[0].output_fingerprint


def test_preprocessing_default_powerline_and_determinism(synthetic_eeg_signal):
    sig = inspect.signature(ProcessingPipeline.run)
    assert sig.parameters["powerline_hz"].default == 60.0

    data, sfreq, channels = synthetic_eeg_signal
    pipe = ProcessingPipeline()
    c1, s1, _, _, _ = pipe.run(data, sfreq, channels, ())
    c2, s2, _, _, _ = pipe.run(data, sfreq, channels, ())
    assert np.array_equal(c1, c2)
    assert [x.output_fingerprint for x in s1] == [x.output_fingerprint for x in s2]


def test_preprocessing_short_signal_and_nonfinite_interpolation(
    synthetic_short_signal, synthetic_invalid_signal
):
    pipe = ProcessingPipeline()
    s_data, s_sfreq, s_ch = synthetic_short_signal
    clean_short, _, _, _, _ = pipe.run(s_data, s_sfreq, s_ch, ())
    assert clean_short.shape == s_data.shape
    assert np.isfinite(clean_short).all()

    inv_data, inv_sfreq, inv_ch = synthetic_invalid_signal
    clean_inv, inv_steps, _, inv_rem, _ = pipe.run(inv_data, inv_sfreq, inv_ch, ())
    assert np.isfinite(clean_inv).all()
    assert inv_steps[0].operation == "interpolation"
    assert len(inv_rem) == 1
