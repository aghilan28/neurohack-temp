"""Phase 7 integration tests: Features/Covariance -> Splits -> Classical & Riemannian Models."""

from __future__ import annotations

import numpy as np

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.features import FeatureEngine
from emolab.models import FoldTrainingConfig, FoldTrainingPipeline
from emolab.splits import AdaptiveSplitSelector, FoldContext, ProtocolID


def test_end_to_end_classical_and_riemannian_pipeline():
    rng = np.random.default_rng(33)
    samples = tuple(
        SampleRef(sample_id=f"s_{i}", subject_id=Field.known(f"S{i // 2}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t{i}"))
        for i in range(8)
    )
    ep_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p7_e2e", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.standard_normal((8, 3, 64)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        samples=samples,
        labels=np.array([i % 2 for i in range(8)], dtype=int),
    )
    fe = FeatureEngine()
    feat_ds, _ = fe.extract_tabular(ep_ds)
    cov_res = fe.extract_covariance(ep_ds)

    plan = AdaptiveSplitSelector().generate_splits(feat_ds, protocol_id=ProtocolID.P01_LOSO)
    pipe = FoldTrainingPipeline()

    for b in plan.manifest.folds:
        res_tab = pipe.fit_predict(X=feat_ds.data, y=feat_ds.labels, fold_ctx=FoldContext(b), cfg=FoldTrainingConfig(model_id="L1_LOGREG"))
        assert res_tab.y_pred.shape == (len(b.test_indices),)

        res_riem = pipe.fit_predict(
            X=cov_res.matrices,
            y=ep_ds.labels,
            fold_ctx=FoldContext(b),
            cfg=FoldTrainingConfig(model_id="L6_TS"),
            representation="covariance",
        )
        assert res_riem.y_pred.shape == (len(b.test_indices),)
