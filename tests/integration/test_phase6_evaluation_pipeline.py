"""Phase 6 integration tests: Phase 4 Windowing -> Phase 5 Features -> Phase 6 Splits."""

from __future__ import annotations

import numpy as np

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.features import FeatureEngine
from emolab.prep import WindowingConfig, WindowingEngine
from emolab.splits import AdaptiveSplitSelector, FoldContext, OperationCategory, ProtocolID


def test_end_to_end_windowed_features_into_adaptive_splits():
    rng = np.random.default_rng(21)
    # 3 subjects, 1 continuous recording each, windowed into 2 windows per subject
    all_windows = []
    all_samples = []
    all_labels = []
    fe = FeatureEngine()
    we = WindowingEngine()

    for s_idx in range(3):
        cont = EEGDataset(
            identity=DatasetIdentity(dataset_id=f"rec_{s_idx}", dataset_version="v1"),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=rng.standard_normal((2, 256)),
            axes=("channels", "time"),
            sampling_frequency=Field.known(128.0),
        )
        w_res = we.segment(
            cont,
            WindowingConfig(window_sec=1.0, overlap=0.0),
            parent_subject_id=Field.known(f"SUBJ_{s_idx}"),
            parent_session_id=Field.known("SES_1"),
            parent_trial_id=Field.known(f"TRIAL_{s_idx}"),
        )
        feat_ds, _ = fe.extract_tabular(w_res.dataset)
        all_windows.append(feat_ds.data)
        all_samples.extend(feat_ds.samples)
        all_labels.extend([s_idx % 2] * feat_ds.data.shape[0])

    combined = EEGDataset(
        identity=DatasetIdentity(dataset_id="combined_p6", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.vstack(all_windows),
        axes=("samples", "features"),
        samples=tuple(all_samples),
        labels=np.array(all_labels, dtype=int),
    )

    plan = AdaptiveSplitSelector().generate_splits(combined, protocol_id=ProtocolID.P01_LOSO)
    assert plan.n_folds == 3
    assert plan.permitted_claim.executed_protocol == "P01"

    for boundary in plan.manifest.folds:
        ctx = FoldContext(boundary)
        with ctx.guard_fit(combined.data, combined.labels, component_name="FoldScaler", operation_category=OperationCategory.LEARNED_TRANSFORM) as g:
            assert g.X_train.shape[0] == 4
