"""Phase 1 Remediation Adversarial Tests (P09 leakage, nested leakage, SPD rejection)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    LabelSpec,
    RepresentationType,
    SampleRef,
    TaskType,
)
from emolab.features import CovarianceExtractor, SPDValidationStatus
from emolab.models import RiemannianNumericalError, validate_spd_batch
from emolab.splits import (
    FoldContext,
    LeakageError,
    SplitBoundary,
    generate_inner_folds,
    resolve_groups,
    run_leakage_checks,
)


def _sample(i: int, subj: str, stim: str) -> SampleRef:
    return SampleRef(
        sample_id=f"s_{i}",
        subject_id=Field.known(subj),
        session_id=Field.known("ses1"),
        trial_id=Field.known(f"t_{i}"),
        stimulus_id=Field.known(stim),
    )


def test_adversarial_p09_rejects_subject_or_stimulus_overlap():
    rng = np.random.default_rng(1)
    samples = tuple(_sample(i, f"S{i%4}", f"T{i%3}") for i in range(12))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p09_adv", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.normal(size=(12, 4)),
        axes=("samples", "features"),
        samples=samples,
        labels=np.array([i % 2 for i in range(12)]),
        label_spec=LabelSpec(target_name="e", task_type=TaskType.BINARY_CLASSIFICATION, class_names=("0", "1"), class_ids=(0, 1)),
    )
    grp = resolve_groups(ds, ("subject_id", "stimulus_id"))
    # Naive LeaveOneGroupOut-style boundary: hold out (S0, T0) at index 0, keep (S0, T1) in train -> leaks S0!
    leaking_b = SplitBoundary(
        experiment_id="e1",
        protocol_id="P09",
        fold_id=0,
        train_indices=tuple(range(1, 12)),
        test_indices=(0,),
        train_sample_ids=tuple(s.sample_id for s in samples[1:]),
        test_sample_ids=(samples[0].sample_id,),
        enforced_disjoint_keys=("subject_id", "stimulus_id"),
    )
    with pytest.raises(LeakageError, match="L02_P09"):
        run_leakage_checks(ds, leaking_b, grp, raise_on_violation=True)


def test_adversarial_nested_inner_fold_cannot_touch_outer_test():
    rng = np.random.default_rng(2)
    samples = tuple(_sample(i, f"S{i%4}", f"T{i%3}") for i in range(16))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="nest_adv", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.normal(size=(16, 4)),
        axes=("samples", "features"),
        samples=samples,
        labels=np.array([(i // 4) % 2 for i in range(16)]),
    )
    # Valid outer boundary
    outer_b = SplitBoundary(
        experiment_id="e2", protocol_id="P01", fold_id=0,
        train_indices=tuple(range(0, 12)), test_indices=tuple(range(12, 16)),
        train_sample_ids=tuple(s.sample_id for s in samples[:12]),
        test_sample_ids=tuple(s.sample_id for s in samples[12:]),
        enforced_disjoint_keys=("subject_id",),
    )
    plan = generate_inner_folds(FoldContext(outer_b), ds, n_inner_splits=2)
    outer_te = set(outer_b.test_indices)
    for ib in plan.inner_boundaries:
        assert set(ib.train_indices).isdisjoint(outer_te)
        assert set(ib.test_indices).isdisjoint(outer_te)


def test_adversarial_singular_and_indefinite_spd_rejected():
    # Constant channels -> singular PSD covariance -> valid=False, riemannian_usable=False
    ep = np.ones((2, 3, 64), dtype=np.float64)
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="sing_spd", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=ep, axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=tuple(ChannelMeta(index=i, original_label=f"C{i}") for i in range(3)),
    )
    cov = CovarianceExtractor().extract(ds)
    assert cov.valid is False
    assert cov.riemannian_usable is False
    assert cov.invalid_indices == (0, 1)
    assert all(st == SPDValidationStatus.POSITIVE_SEMIDEFINITE for st in cov.spd_statuses)

    with pytest.raises(RiemannianNumericalError, match="index 0"):
        validate_spd_batch(cov.matrices)

    # Indefinite matrix rejected
    indef = np.array([[[1.0, 0.0], [0.0, -0.5]]], dtype=np.float64)
    with pytest.raises(RiemannianNumericalError, match="index 0"):
        validate_spd_batch(indef)
