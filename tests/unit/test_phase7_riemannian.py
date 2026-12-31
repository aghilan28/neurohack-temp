"""Phase 7 unit tests for Riemannian MDM and Tangent-Space models (synthetic SPD)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.models import (
    RiemannianMDMModel,
    RiemannianNumericalError,
    RiemannianTangentSpaceModel,
    validate_spd_batch,
)


def _synth_spd(n: int = 12, c: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    mats = []
    labels = []
    for i in range(n):
        A = rng.standard_normal((c, 20))
        if i >= n // 2:
            A[0] *= 2.5
        mats.append((A @ A.T) / 20.0 + 0.05 * np.eye(c))
        labels.append(0 if i < n // 2 else 1)
    return np.asarray(mats, dtype=np.float64), np.asarray(labels, dtype=int)


def test_riemannian_mdm_and_tangent_space():
    X, y = _synth_spd(12, 3)
    validate_spd_batch(X)

    for cls in (RiemannianMDMModel, RiemannianTangentSpaceModel):
        m = cls().fit(X, y)
        preds = m.predict(X)
        probs = m.predict_proba(X)
        assert preds.shape == (12,)
        assert probs.shape == (12, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)


def test_riemannian_rejects_non_spd_and_singular():
    X, _ = _synth_spd(4, 3)
    X[0] = np.zeros((3, 3))  # singular
    with pytest.raises(RiemannianNumericalError):
        validate_spd_batch(X)
