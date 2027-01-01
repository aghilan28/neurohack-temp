"""Internal NumPy/SciPy Riemannian SPD classifiers (MDM and Tangent-Space + LogReg).

Note: Implemented directly with ``numpy.linalg.eigh`` (explicitly distinct from
``pyriemann``, which is an optional dependency not installed in core ``.venv``).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from .base import BaseEmotionModel, ModelSpec
from .exceptions import ModelNotFittedError, ModelValidationError, RiemannianNumericalError

_EIG_FLOOR = 1e-12


def validate_spd_batch(X: np.ndarray, *, atol: float = 1e-10) -> np.ndarray:
    """Validate ``(N, C, C)`` symmetric positive-definite matrices."""
    if not isinstance(X, np.ndarray) or X.ndim != 3 or X.shape[0] == 0 or X.shape[1] != X.shape[2]:
        raise RiemannianNumericalError(
            f"Expected (N, C, C) covariance tensor, got shape {getattr(X, 'shape', None)}"
        )
    for i in range(X.shape[0]):
        m = X[i]
        if not np.isfinite(m).all():
            raise RiemannianNumericalError(f"Covariance matrix at index {i} contains NaN or Inf")
        if not np.allclose(m, m.T, atol=atol):
            raise RiemannianNumericalError(f"Covariance matrix at index {i} is not symmetric")
        eigvals = np.linalg.eigvalsh(0.5 * (m + m.T))
        max_ev = float(np.max(eigvals))
        pos_tol = max(1e-18, 1e-12 * max(0.0, max_ev))
        if np.min(eigvals) <= pos_tol or max_ev <= 0.0:
            raise RiemannianNumericalError(
                f"Covariance matrix at index {i} is not strictly positive definite (min_eig={np.min(eigvals):.3e})"
            )
    return X


def _logm_spd(mat: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
    vals = np.maximum(vals, _EIG_FLOOR)
    return (vecs * np.log(vals)) @ vecs.T


def _expm_sym(mat: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
    return (vecs * np.exp(vals)) @ vecs.T


def _inv_sqrt_spd(mat: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
    vals = np.maximum(vals, _EIG_FLOOR)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def _log_euclidean_mean(mats: np.ndarray) -> np.ndarray:
    logs = np.mean([_logm_spd(m) for m in mats], axis=0)
    return _expm_sym(logs)


def _airm_distance(A: np.ndarray, B: np.ndarray) -> float:
    inv_sqrt_a = _inv_sqrt_spd(A)
    mid = inv_sqrt_a @ B @ inv_sqrt_a
    vals = np.linalg.eigvalsh(0.5 * (mid + mid.T))
    vals = np.maximum(vals, _EIG_FLOOR)
    return float(np.sqrt(np.sum(np.log(vals) ** 2)))


def _tangent_map(mats: np.ndarray, ref: np.ndarray) -> np.ndarray:
    inv_sqrt_ref = _inv_sqrt_spd(ref)
    c = ref.shape[0]
    tri_idx = np.triu_indices(c)
    sqrt2 = np.sqrt(2.0)
    weights = np.where(tri_idx[0] == tri_idx[1], 1.0, sqrt2)
    out = []
    for m in mats:
        whitened = inv_sqrt_ref @ m @ inv_sqrt_ref
        log_w = _logm_spd(whitened)
        out.append(log_w[tri_idx] * weights)
    return np.asarray(out, dtype=np.float64)


class RiemannianMDMModel(BaseEmotionModel):
    """Minimum Distance to Mean on the SPD manifold (Log-Euclidean mean + AIRM distance)."""

    spec = ModelSpec(
        model_id="L6_MDM",
        family="riemannian",
        required_representation="covariance",
        supports_proba=True,
        required_packages=("numpy", "scipy"),
        description="Riemannian Minimum Distance to Mean (internal NumPy/SciPy SPD)",
    )

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._class_means: dict[Any, np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RiemannianMDMModel":
        validate_spd_batch(X)
        if len(y) != X.shape[0]:
            raise ModelValidationError(f"X count ({X.shape[0]}) != len(y) ({len(y)})")
        classes = np.unique(y)
        if classes.size < 2:
            raise ModelValidationError("RiemannianMDM requires >= 2 classes")
        self._class_means = {c: _log_euclidean_mean(X[y == c]) for c in classes}
        self._classes = classes
        self._fitted = True
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        validate_spd_batch(X)
        expected_c = next(iter(self._class_means.values())).shape[0]
        if X.shape[1] != expected_c:
            raise ModelValidationError(
                f"Covariance channel dimension mismatch: expected ({expected_c}, {expected_c}), got {X.shape[1:]}"
            )
        dists = np.zeros((X.shape[0], len(self._classes)), dtype=np.float64)
        for i in range(X.shape[0]):
            for j, c in enumerate(self._classes):
                dists[i, j] = _airm_distance(X[i], self._class_means[c])
        return dists

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L6_MDM is not fitted")
        dists = self._distances(X)
        return np.asarray(self._classes[np.argmin(dists, axis=1)])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L6_MDM is not fitted")
        dists = self._distances(X)
        # Softmax over negative distances (temperature=1.0)
        neg_d = -dists
        neg_d -= np.max(neg_d, axis=1, keepdims=True)
        exp_d = np.exp(neg_d)
        return exp_d / np.sum(exp_d, axis=1, keepdims=True)


class RiemannianTangentSpaceModel(BaseEmotionModel):
    """Tangent-space projection around training SPD reference + LogisticRegression."""

    spec = ModelSpec(
        model_id="L6_TS",
        family="riemannian",
        required_representation="covariance",
        supports_proba=True,
        required_packages=("numpy", "scikit-learn"),
        description="Riemannian Tangent Space + Logistic Regression (internal NumPy/SciPy SPD)",
    )

    def __init__(self, C: float = 1.0, max_iter: int = 1000, random_state: int = 42, **params: Any) -> None:
        super().__init__(C=C, max_iter=max_iter, random_state=random_state, **params)
        self._ref: Optional[np.ndarray] = None
        self._clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced", random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RiemannianTangentSpaceModel":
        validate_spd_batch(X)
        if len(y) != X.shape[0]:
            raise ModelValidationError(f"X count ({X.shape[0]}) != len(y) ({len(y)})")
        if np.unique(y).size < 2:
            raise ModelValidationError("RiemannianTangentSpace requires >= 2 classes")
        self._ref = _log_euclidean_mean(X)
        X_ts = _tangent_map(X, self._ref)
        self._clf.fit(X_ts, y)
        self._classes = np.asarray(self._clf.classes_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self._ref is None:
            raise ModelNotFittedError("L6_TS is not fitted")
        validate_spd_batch(X)
        if X.shape[1] != self._ref.shape[0]:
            raise ModelValidationError(
                f"Covariance channel dimension mismatch: expected ({self._ref.shape[0]}, {self._ref.shape[0]}), got {X.shape[1:]}"
            )
        return np.asarray(self._clf.predict(_tangent_map(X, self._ref)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self._ref is None:
            raise ModelNotFittedError("L6_TS is not fitted")
        validate_spd_batch(X)
        if X.shape[1] != self._ref.shape[0]:
            raise ModelValidationError(
                f"Covariance channel dimension mismatch: expected ({self._ref.shape[0]}, {self._ref.shape[0]}), got {X.shape[1:]}"
            )
        return np.asarray(self._clf.predict_proba(_tangent_map(X, self._ref)), dtype=np.float64)


class TangentSpaceFusionModel(BaseEmotionModel):
    """Fuses Riemannian tangent-space features with standardized tabular EEG features (ACC-08)."""

    spec = ModelSpec(
        model_id="L8_TS_FUSION",
        family="hybrid",
        required_representation="fusion",
        supports_proba=True,
        required_packages=("numpy", "scikit-learn"),
        description="Riemannian Tangent Space + Tabular Log-Band-Power Fusion + Logistic Regression",
    )

    def __init__(self, C: float = 0.1, max_iter: int = 5000, random_state: int = 42, **params: Any) -> None:
        super().__init__(C=C, max_iter=max_iter, random_state=random_state, **params)
        self._ref: Optional[np.ndarray] = None
        self._clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced", random_state=random_state)

    @staticmethod
    def _unpack(X: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(X, dict):
            return np.asarray(X["cov"], dtype=np.float64), np.asarray(X["tab"], dtype=np.float64)
        if isinstance(X, (tuple, list)) and len(X) == 2:
            return np.asarray(X[0], dtype=np.float64), np.asarray(X[1], dtype=np.float64)
        raise ModelValidationError("L8_TS_FUSION expects {'cov': cov_mats, 'tab': tab_feats} or (cov, tab)")

    def fit(self, X: Any, y: np.ndarray) -> "TangentSpaceFusionModel":
        cov, tab = self._unpack(X)
        validate_spd_batch(cov)
        if cov.shape[0] != tab.shape[0] or len(y) != cov.shape[0]:
            raise ModelValidationError("Mismatch in sample count across covariance, tabular, and y")
        if np.unique(y).size < 2:
            raise ModelValidationError("L8_TS_FUSION requires >= 2 classes")
        self._ref = _log_euclidean_mean(cov)
        fused = np.hstack([_tangent_map(cov, self._ref), tab])
        self._clf.fit(fused, y)
        self._classes = np.asarray(self._clf.classes_)
        self._fitted = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted or self._ref is None:
            raise ModelNotFittedError("L8_TS_FUSION is not fitted")
        cov, tab = self._unpack(X)
        validate_spd_batch(cov)
        fused = np.hstack([_tangent_map(cov, self._ref), tab])
        return np.asarray(self._clf.predict(fused))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not self._fitted or self._ref is None:
            raise ModelNotFittedError("L8_TS_FUSION is not fitted")
        cov, tab = self._unpack(X)
        validate_spd_batch(cov)
        fused = np.hstack([_tangent_map(cov, self._ref), tab])
        return np.asarray(self._clf.predict_proba(fused), dtype=np.float64)
