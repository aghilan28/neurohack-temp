"""Work Package B4: Functional verification of foundation.datasets splits."""

from __future__ import annotations

import numpy as np
import pytest

from foundation.datasets.catalog import EEGDataset
from foundation.datasets.splits import patient_disjoint_split
from foundation.datasets.v1_splits import (
    SplitConfig,
    loso_folds,
    patient_disjoint_split as v1_patient_disjoint_split,
)


def test_patient_disjoint_split_multi_group(synthetic_multi_subject_metadata):
    sids = synthetic_multi_subject_metadata["sample_ids"]
    pids = synthetic_multi_subject_metadata["patient_ids"]
    sp = patient_disjoint_split(sids, pids, val_fraction=0.2, test_fraction=0.2, seed=0)
    assert sp.patient_disjoint is True
    assert set(sp.train).isdisjoint(sp.val)
    assert set(sp.train).isdisjoint(sp.test)
    assert set(sp.val).isdisjoint(sp.test)
    assert len(sp.train) + len(sp.val) + len(sp.test) == len(sids)

    # Check actual patient-group disjointness
    sid_to_pid = dict(zip(sids, pids))
    tr_p = {sid_to_pid[s] for s in sp.train}
    va_p = {sid_to_pid[s] for s in sp.val}
    te_p = {sid_to_pid[s] for s in sp.test}
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)


def test_patient_disjoint_split_single_and_empty_groups():
    sp_empty = patient_disjoint_split((), ())
    assert sp_empty.train == () and sp_empty.val == () and sp_empty.test == ()
    assert sp_empty.patient_disjoint is True

    sp_one = patient_disjoint_split(("s1", "s2"), ("p1", "p1"))
    assert sp_one.train == ("s1", "s2")
    assert sp_one.val == ()
    assert sp_one.test == ()
    assert sp_one.patient_disjoint is True


def test_v1_splits_three_way_and_loso(synthetic_multi_subject_metadata):
    sids = synthetic_multi_subject_metadata["sample_ids"]
    pids = synthetic_multi_subject_metadata["patient_ids"]
    labels = synthetic_multi_subject_metadata["labels"]
    n = len(sids)
    ds = EEGDataset(
        windows=np.zeros((n, 2, 16), dtype=np.float32),
        labels=labels,
        patient_ids=np.array(pids),
        sites=np.array(["site1"] * n),
        montages=np.array(["10-20"] * n),
        channel_names=("Fp1", "Fp2"),
        sampling_rate_hz=256.0,
        class_names=("low", "mid", "high"),
        dataset_version="synth_v1",
    )
    sp = v1_patient_disjoint_split(ds, SplitConfig(seed=13))
    sp.assert_patient_disjoint()

    folds = list(loso_folds(ds))
    assert len(folds) == 6
    for held_out, tr_idx, te_idx in folds:
        assert set(pids[i] for i in te_idx) == {held_out}
        assert held_out not in {pids[i] for i in tr_idx}
        assert set(tr_idx).isdisjoint(set(te_idx))

    # < 3 patients must raise ValueError for 3-way v1 split
    ds_small = EEGDataset(
        windows=np.zeros((2, 2, 16), dtype=np.float32),
        labels=np.array([0, 1]),
        patient_ids=np.array(["p1", "p2"]),
        sites=np.array(["s1", "s1"]),
        montages=np.array(["10-20", "10-20"]),
        channel_names=("Fp1", "Fp2"),
        sampling_rate_hz=256.0,
        class_names=("neg", "pos"),
        dataset_version="synth_small",
    )
    with pytest.raises(ValueError):
        v1_patient_disjoint_split(ds_small)
