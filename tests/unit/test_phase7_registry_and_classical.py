"""Phase 7 unit tests for ModelRegistry and classical classifiers (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.models import (
    ModelCompatibilityError,
    ModelNotFittedError,
    ModelUnavailableError,
    ModelValidationError,
    ShrinkageLDAModel,
    create_default_model_registry,
)


def test_model_registry_and_optional_unavailable():
    reg = create_default_model_registry()
    assert "L0_MAJORITY" in reg.list_available()
    assert "L1_LOGREG" in reg.list_available()
    assert "L2_LDA" in reg.list_available()
    assert "L3_SVM" in reg.list_available()
    assert "L6_MDM" in reg.list_available()
    assert "L6_TS" in reg.list_available()

    # Optional XGBoost not installed -> ModelUnavailableError
    if not reg.get_spec("L5_XGB").available:
        with pytest.raises(ModelUnavailableError):
            reg.create("L5_XGB")

    with pytest.raises(ModelCompatibilityError):
        reg.check_compatibility("L1_LOGREG", "covariance")


def test_classical_models_fit_predict_and_validation():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((20, 4))
    y = np.array([0] * 10 + [1] * 10)
    reg = create_default_model_registry()

    for mid in ("L0_MAJORITY", "L1_LOGREG", "L2_LDA", "L3_SVM"):
        m = reg.create(mid)
        with pytest.raises(ModelNotFittedError):
            m.predict(X)
        m.fit(X, y)
        preds = m.predict(X)
        probs = m.predict_proba(X)
        assert preds.shape == (20,)
        assert probs.shape == (20, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)

    # LDA svd + shrinkage rejected
    with pytest.raises(ModelValidationError):
        ShrinkageLDAModel(solver="svd", shrinkage="auto")

    # SVM probability=False blocks predict_proba
    svm_no_p = reg.create("L3_SVM", probability=False).fit(X, y)
    with pytest.raises(ModelValidationError):
        svm_no_p.predict_proba(X)
