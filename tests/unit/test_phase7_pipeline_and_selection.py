"""Phase 7 unit tests for FoldTrainingPipeline choke point and nested selection."""

from __future__ import annotations

import numpy as np

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.models import FoldTrainingConfig, FoldTrainingPipeline, select_best_model_nested
from emolab.splits import AdaptiveSplitSelector, FitLedger, FoldContext, ProtocolID


def test_pipeline_fit_predict_and_nested_selection():
    rng = np.random.default_rng(17)
    samples = tuple(
        SampleRef(sample_id=f"s_{i}", subject_id=Field.known(f"S{i // 4}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t{i}"))
        for i in range(16)
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="ds_p7", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.standard_normal((16, 4)),
        axes=("samples", "features"),
        feature_names=("f1", "f2", "f3", "f4"),
        samples=samples,
        labels=np.array([i % 2 for i in range(16)], dtype=int),
    )
    plan = AdaptiveSplitSelector().generate_splits(ds, protocol_id=ProtocolID.P01_LOSO)
    outer_b = plan.manifest.folds[0]
    ledger = FitLedger()
    ctx = FoldContext(outer_b, ledger=ledger)

    pipe = FoldTrainingPipeline()
    res = pipe.fit_predict(X=ds.data, y=ds.labels, fold_ctx=ctx, cfg=FoldTrainingConfig(model_id="L1_LOGREG"))
    assert res.test_sample_ids == outer_b.test_sample_ids
    assert res.y_pred.shape == (len(outer_b.test_indices),)
    assert res.fit_ledger_entries == 3  # SimpleImputer + StandardScaler + L1_LOGREG

    sel = select_best_model_nested(
        candidate_ids=("L0_MAJORITY", "L1_LOGREG"),
        dataset=ds,
        outer_ctx=ctx,
        score_fn=lambda yt, yp: float(np.mean(yt == yp)),
        n_inner_splits=2,
    )
    assert sel.selected_model_id in ("L0_MAJORITY", "L1_LOGREG")
    assert sel.n_inner_folds == 2
