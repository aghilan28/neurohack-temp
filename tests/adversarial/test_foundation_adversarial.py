"""Adversarial tests for edge cases, invalid predictions, and leakage guards."""

from __future__ import annotations

import numpy as np
import pytest

from foundation.datasets.splits import patient_disjoint_split
from foundation.evaluation.metrics import compute_metrics
from foundation.signal_processing.filtering.filters import FilteringEngine, FilteringError


def test_adversarial_length_mismatch_in_split():
    with pytest.raises(ValueError):
        patient_disjoint_split(("s1", "s2"), ("p1",))


def test_adversarial_overlapping_group_ids_never_split_across_partitions():
    # Even if a patient appears multiple times with different sample IDs,
    # all samples for that patient must land in exactly one partition.
    sids = tuple(f"sample_{i}" for i in range(12))
    pids = ("P1", "P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5", "P5", "P5")
    sp = patient_disjoint_split(sids, pids, val_fraction=0.25, test_fraction=0.25, seed=99)
    assert sp.patient_disjoint is True
    sid_to_pid = dict(zip(sids, pids))
    p_train = {sid_to_pid[s] for s in sp.train}
    p_val = {sid_to_pid[s] for s in sp.val}
    p_test = {sid_to_pid[s] for s in sp.test}
    assert p_train.isdisjoint(p_val)
    assert p_train.isdisjoint(p_test)
    assert p_val.isdisjoint(p_test)


def test_adversarial_invalid_predictions_in_metrics():
    # Out-of-range label index must raise IndexError
    probs = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64)
    with pytest.raises(IndexError):
        compute_metrics(probs, np.array([0, 5]), ("neg", "pos"))


def test_adversarial_nan_filtering_input(synthetic_invalid_signal):
    data, sfreq, _ = synthetic_invalid_signal
    # Raw FilteringEngine does not interpolate NaNs; output will contain NaNs
    # unless ProcessingPipeline (which interpolates first) is used.
    out, _ = FilteringEngine().bandpass(data, sfreq, 1.0, 40.0)
    assert not np.isfinite(out).all()


def test_adversarial_nyquist_edge_cases():
    data = np.ones((2, 64), dtype=np.float64)
    eng = FilteringEngine()
    with pytest.raises(FilteringError):
        eng.bandpass(data, 100.0, 5.0, 50.0)  # high == Nyquist
    with pytest.raises(FilteringError):
        eng.notch(data, 100.0, 50.0)  # notch == Nyquist
    with pytest.raises(FilteringError):
        eng.reference(data, method="mastoid")  # unsupported reference
