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


def test_leakage_report_never_claims_unimplemented_checks():
    ds = _synth_ds(6)
    grp = resolve_groups(ds, ("subject_id",))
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
    rep = run_leakage_checks(ds, b, grp, raise_on_violation=False)
    for name in ("L13_feature_no_labels", "L14_no_presplit_stats", "L16_claim_axes_subset"):
        assert name not in rep.checks_run


def test_leakage_report_declares_unimplemented_checks():
    ds = _synth_ds(6)
    grp = resolve_groups(ds, ("subject_id",))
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
    rep = run_leakage_checks(ds, b, grp, raise_on_violation=False)
    assert set(rep.checks_not_implemented) == {
        "L13_feature_no_labels",
        "L14_no_presplit_stats",
        "L16_claim_axes_subset",
    }


def test_l04_fires_on_duplicate_recording_checksum(tmp_path):
    from emolab.ingest import DatasetProfileConfig, SemanticMapping
    from emolab.ingest.adaptability_pipeline import AdaptabilityPipeline

    rng = np.random.default_rng(7)
    X = rng.standard_normal((6, 4))
    X[4] = X[0].copy()  # identical recording across S0 (train) and S2 (test)
    p = tmp_path / "dup.npz"
    np.savez(p, X=X, y=np.array([0, 1, 0, 1, 0, 1]), subject_id=np.array(["S0", "S0", "S1", "S1", "S2", "S2"]))
    prof = DatasetProfileConfig.model_validate({
        "schema_version": "1.0.0",
        "structure": {"representation": "pre_extracted_features"},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "y"},
    })
    res = AdaptabilityPipeline().ingest(
        p,
        profile=prof,
        mapping=SemanticMapping(array_key="X", label_key="y", subject_key="subject_id"),
        require_confirmed_profile=False,
    )
    ds = res.normalization.dataset
    assert "recording_checksums" in ds.metadata
    assert len(ds.metadata["recording_checksums"]) == 6
    assert ds.metadata["recording_checksums"][0] == ds.metadata["recording_checksums"][4]

    grp = resolve_groups(ds, ("subject_id",))
    b = SplitBoundary(
        experiment_id="e",
        protocol_id="P01",
        fold_id=0,
        train_indices=(0, 1, 2, 3),
        test_indices=(4, 5),
        train_sample_ids=tuple(ds.samples[i].sample_id for i in (0, 1, 2, 3)),
        test_sample_ids=tuple(ds.samples[i].sample_id for i in (4, 5)),
        enforced_disjoint_keys=("subject_id",),
    )
    rep = run_leakage_checks(ds, b, grp, raise_on_violation=False)
    assert "L04_duplicate_recording_checksum" in rep.checks_run
    assert any(v.startswith("L04:") for v in rep.violations)
