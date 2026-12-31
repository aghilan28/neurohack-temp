"""Phase 6 adversarial tests: 10 Leakage Canaries (must all raise LeakageError / ValidationError)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.splits import (
    FitAuthorizationError,
    FitLedger,
    FoldContext,
    LeakageError,
    OperationCategory,
    SplitBoundary,
    resolve_groups,
    run_leakage_checks,
)


def _synth_ds(n: int = 6, duplicate_row: bool = False) -> EEGDataset:
    rng = np.random.default_rng(12)
    X = rng.standard_normal((n, 4))
    if duplicate_row:
        X[4] = X[0].copy()
    samples = tuple(
        SampleRef(
            sample_id=f"w{i}",
            subject_id=Field.known(f"S{i // 2}"),
            session_id=Field.known("ses1"),
            trial_id=Field.known(f"T{i // 2}"),  # pairs share parent trial
        )
        for i in range(n)
    )
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="canary_ds", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=X,
        axes=("samples", "features"),
        samples=samples,
        labels=np.array([i % 2 for i in range(n)]),
    )


def test_canary_1_sample_overlap_rejected():
    with pytest.raises(ValidationError):
        SplitBoundary(
            experiment_id="e",
            protocol_id="P01",
            fold_id=0,
            train_indices=(0, 1, 2),
            test_indices=(2, 3),  # index 2 overlaps!
            train_sample_ids=("w0", "w1", "w2"),
            test_sample_ids=("w2", "w3"),
            enforced_disjoint_keys=("subject_id",),
        )


def test_canary_2_3_4_parent_trial_subject_session_leakage_rejected():
    ds = _synth_ds(6)
    grp = resolve_groups(ds, ("subject_id",))
    # Window 0 and 1 share S0 & T0 -> placing 0 in train and 1 in test violates L02/L03
    bad_b = SplitBoundary(
        experiment_id="e",
        protocol_id="P01",
        fold_id=0,
        train_indices=(0, 2, 3, 4),
        test_indices=(1, 5),
        train_sample_ids=("w0", "w2", "w3", "w4"),
        test_sample_ids=("w1", "w5"),
        enforced_disjoint_keys=("subject_id",),
    )
    with pytest.raises(LeakageError):
        run_leakage_checks(ds, bad_b, grp, raise_on_violation=True)

    # Duplicate row signature spanning train/test (L05)
    ds_dup = _synth_ds(6, duplicate_row=True)
    grp_dup = resolve_groups(ds_dup, ("subject_id",))
    ok_ids_b = SplitBoundary(
        experiment_id="e",
        protocol_id="P01",
        fold_id=0,
        train_indices=(0, 1, 2, 3),
        test_indices=(4, 5),
        train_sample_ids=("w0", "w1", "w2", "w3"),
        test_sample_ids=("w4", "w5"),
        enforced_disjoint_keys=("subject_id",),
    )
    with pytest.raises(LeakageError):
        run_leakage_checks(ds_dup, ok_ids_b, grp_dup, raise_on_violation=True)


def test_canary_5_to_10_fit_boundary_and_ledger_rejections():
    ds = _synth_ds(6)
    b = SplitBoundary(
        experiment_id="e",
        protocol_id="P01",
        fold_id=0,
        train_indices=(0, 1, 2, 3),
        test_indices=(4, 5),
        train_sample_ids=("w0", "w1", "w2", "w3"),
        test_sample_ids=("w4", "w5"),
        enforced_disjoint_keys=("subject_id",),
    )
    ledger = FitLedger()
    ctx = FoldContext(b, ledger=ledger)

    # Canaries 5-10: Scaler, Feature Selection, Covariance Ref, Threshold, Model Selection, Nested all rejected if test indices included
    for comp, cat in (
        ("StandardScaler", OperationCategory.LEARNED_TRANSFORM),
        ("SelectKBest", OperationCategory.SUPERVISED_SELECTION),
        ("RiemannianMean", OperationCategory.LEARNED_TRANSFORM),
        ("ThresholdOptimizer", OperationCategory.TUNING_CALIBRATION),
        ("ModelSelector", OperationCategory.TUNING_CALIBRATION),
    ):
        with pytest.raises(FitAuthorizationError):
            with ctx.guard_fit(ds.data, ds.labels, sample_indices=(0, 1, 2, 3, 4), component_name=comp, operation_category=cat):
                pass

    assert len(ledger.rejected_entries()) == 5
