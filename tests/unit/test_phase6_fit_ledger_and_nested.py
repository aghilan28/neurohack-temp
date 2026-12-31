"""Phase 6 unit tests for FoldContext, FitLedger, and Nested Evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.splits import (
    AdaptiveSplitSelector,
    FitAuthorizationError,
    FitLedger,
    FoldContext,
    OperationCategory,
    ProtocolID,
    generate_inner_folds,
)


def test_fold_context_fit_ledger_and_nested_folds():
    rng = np.random.default_rng(5)
    samples = tuple(
        SampleRef(sample_id=f"s_{i}", subject_id=Field.known(f"S{i // 2}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t{i}"))
        for i in range(8)
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="ds_nest", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.standard_normal((8, 3)),
        axes=("samples", "features"),
        samples=samples,
        labels=np.array([0, 1, 0, 1, 0, 1, 0, 1]),
    )
    plan = AdaptiveSplitSelector().generate_splits(ds, protocol_id=ProtocolID.P01_LOSO)
    outer_b = plan.manifest.folds[0]
    ledger = FitLedger()
    ctx = FoldContext(outer_b, ledger=ledger)

    with ctx.guard_fit(ds.data, ds.labels, component_name="StandardScaler", operation_category=OperationCategory.LEARNED_TRANSFORM) as g:
        assert g.X_train.shape[0] == len(outer_b.train_indices)

    ledger.assert_fold_clean(outer_b.fold_id, required_components=("StandardScaler",))
    assert ledger.entries[0].authorized is True
    assert ledger.entries[0].executed is True

    # Nested inner folds must never touch outer test_indices
    nested = generate_inner_folds(ctx, ds, n_inner_splits=2)
    outer_test_set = set(outer_b.test_indices)
    for ib in nested.inner_boundaries:
        assert set(ib.train_indices).isdisjoint(outer_test_set)
        assert set(ib.test_indices).isdisjoint(outer_test_set)

    # Fold mismatch rejected
    with pytest.raises(FitAuthorizationError):
        with ctx.guard_fit(ds.data, component_name="BadFold", fold_id=999):
            pass
