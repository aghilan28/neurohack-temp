"""Phase 8 unit tests for DL contracts, tensor validation, registry, and adaptive eligibility."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.models import (
    TORCH_AVAILABLE,
    DLTrainingConfig,
    ModelEligibilityStatus,
    ModelUnavailableError,
    ModelValidationError,
    create_default_model_registry,
    evaluate_model_eligibility,
    validate_dl_tensor_and_labels,
)


def test_dl_tensor_validation_and_config():
    X = np.ones((10, 4, 64), dtype=np.float32)
    y = np.array([0, 1] * 5)
    assert validate_dl_tensor_and_labels(X, y) == (10, 4, 64)

    # 2D tabular rejected as DL tensor
    with pytest.raises(ModelValidationError):
        validate_dl_tensor_and_labels(np.ones((10, 4)), y)

    # NaN rejected
    X_bad = X.copy()
    X_bad[0, 0, 0] = np.nan
    with pytest.raises(ModelValidationError):
        validate_dl_tensor_and_labels(X_bad, y)

    cfg = DLTrainingConfig(epochs=10, batch_size=8, learning_rate=1e-3)
    assert cfg.device == "cpu"


def test_registry_and_adaptive_eligibility_across_representations():
    reg = create_default_model_registry()
    for mid in ("L7_EEGNET", "L7_SHALLOW_CONVNET", "L7_DEEP_CONVNET", "L7_TSCEPTION"):
        assert mid in reg.list_models()

    if not TORCH_AVAILABLE:
        with pytest.raises(ModelUnavailableError):
            reg.create("L7_EEGNET")

    # 1. Pre-extracted features: classical eligible, DL ineligible, TSception deferred
    feat_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p8_feat", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((20, 5), dtype=np.float64),
        axes=("samples", "features"),
    )
    rep_feat = evaluate_model_eligibility(feat_ds, registry=reg)
    by_id = {r.model_id: r for r in rep_feat.results}
    assert by_id["L1_LOGREG"].status == ModelEligibilityStatus.ELIGIBLE
    assert by_id["L6_MDM"].status == ModelEligibilityStatus.INELIGIBLE
    assert by_id["L7_TSCEPTION"].status == ModelEligibilityStatus.DEFERRED
    if not TORCH_AVAILABLE:
        assert by_id["L7_EEGNET"].status == ModelEligibilityStatus.UNAVAILABLE_DEPENDENCY

    # 2. Epoched EEG: classical/riemannian conditionally eligible
    ep_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p8_ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.ones((12, 3, 64), dtype=np.float64),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
    )
    rep_ep = evaluate_model_eligibility(ep_ds, registry=reg)
    by_ep = {r.model_id: r for r in rep_ep.results}
    assert by_ep["L1_LOGREG"].status == ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE
    assert by_ep["L6_MDM"].status == ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE
