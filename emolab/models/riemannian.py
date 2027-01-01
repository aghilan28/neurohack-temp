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
    """Validate ``(N, C, C)`` symmetric positive-definite matrices (batched PERF-06)."""
    if not isinstance(X, np.ndarray) or X.ndim != 3 or X.shape[0] == 0 or X.shape[1] != X.shape[2]:
        raise RiemannianNumericalError(
            f"Expected (N, C, C) covariance tensor, got shape {getattr(X, 'shape', None)}"
        )
    finite_bad = np.flatnonzero(~np.isfinite(X).all(axis=(1, 2)))
    if finite_bad.size:
        raise RiemannianNumericalError(f"Covariance matrix at index {int(finite_bad[0])} contains NaN or Inf")
    sym_tol = atol * np.abs(X).max(axis=(1, 2)).clip(min=1.0)
    sym_bad = np.flatnonzero(np.abs(X - X.transpose(0, 2, 1)).max(axis=(1, 2)) > sym_tol)
    if sym_bad.size:
        raise RiemannianNumericalError(f"Covariance matrix at index {int(sym_bad[0])} is not symmetric")
    eigvals = np.linalg.eigvalsh(0.5 * (X + X.transpose(0, 2, 1)))
    min_ev = eigvals[:, 0]
    max_ev = eigvals[:, -1]
    pos_tol = np.maximum(1e-18, 1e-12 * np.maximum(0.0, max_ev))
    spd_bad = np.flatnonzero((min_ev <= pos_tol) | (max_ev <= 0.0))
    if spd_bad.size:
        i = int(spd_bad[0])
        raise RiemannianNumericalError(
            f"Covariance matrix at index {i} is not strictly positive definite (min_eig={float(min_ev[i]):.3e})"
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
    vals, vecs = np.linalg.eigh(0.5 * (mats + mats.transpose(0, 2, 1)))
    vals = np.maximum(vals, _EIG_FLOOR)
    logs = (vecs * np.log(vals)[:, None, :]) @ vecs.transpose(0, 2, 1)
    return _expm_sym(np.mean(logs, axis=0))


class TangentSpaceCache:
    """Fold-independent eigendecomposition of every covariance, computed once (PERF-05)."""

    def __init__(self, covs: np.ndarray) -> None:
        sym = 0.5 * (covs + covs.transpose(0, 2, 1))
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, _EIG_FLOOR)
        self.logs = (vecs * np.log(vals)[:, None, :]) @ vecs.transpose(0, 2, 1)

    def log_euclidean_mean(self, idx: np.ndarray) -> np.ndarray:
        ml = np.mean(self.logs[idx], axis=0)
        return _expm_sym(ml)


def per_subject_recenter(covs: np.ndarray, subject_ids: np.ndarray | tuple[str, ...]) -> np.ndarray:
    """Within-subject Riemannian recentring: ``M_s^{-1/2} C M_s^{-1/2}`` (ACC2-01)."""
    subj_arr = np.asarray(subject_ids, dtype=object)
    if subj_arr.shape[0] != covs.shape[0]:
        raise RiemannianNumericalError(f"subject_ids length ({subj_arr.shape[0]}) != covs ({covs.shape[0]})")
    out = np.empty_like(covs, dtype=np.float64)
    for sid in dict.fromkeys(subject_ids):
        mask = subj_arr == sid
        inv_sqrt = _inv_sqrt_spd(_log_euclidean_mean(covs[mask]))
        out[mask] = inv_sqrt @ covs[mask] @ inv_sqrt
    out = 0.5 * (out + out.transpose(0, 2, 1))
    return out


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

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-4,
        solver: str = "lbfgs",
        random_state: int = 42,
        **params: Any,
    ) -> None:
        super().__init__(C=C, max_iter=max_iter, tol=tol, solver=solver, random_state=random_state, **params)
        self._ref: Optional[np.ndarray] = None
        self._clf = LogisticRegression(
            C=C, max_iter=max_iter, tol=tol, solver=solver, class_weight="balanced", random_state=random_state
        )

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
    """Fuses Riemannian tangent-space features with standardized tabular EEG features (ACC2-01)."""

    spec = ModelSpec(
        model_id="L8_TS_FUSION",
        family="hybrid",
        required_representation="fusion",
        supports_proba=True,
        required_packages=("numpy", "scikit-learn"),
        description="Riemannian Tangent Space + Tabular Log-Band-Power Fusion + Logistic Regression",
    )

    def __init__(
        self,
        C: float = 0.1,
        max_iter: int = 5000,
        tol: float = 1e-3,
        solver: str = "lbfgs",
        fusion_mode: str = "late",
        cov_weight: float = 0.5,
        random_state: int = 42,
        **params: Any,
    ) -> None:
        if fusion_mode not in {"late", "balanced", "early"}:
            raise ModelValidationError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'late', 'balanced', or 'early'")
        super().__init__(
            C=C, max_iter=max_iter, tol=tol, solver=solver, fusion_mode=fusion_mode, cov_weight=cov_weight,
            random_state=random_state, **params,
        )
        self._fusion_mode = fusion_mode
        self._cov_weight = float(cov_weight)
        self._ref: Optional[np.ndarray] = None
        self._clf = LogisticRegression(
            C=C, max_iter=max_iter, tol=tol, solver=solver, class_weight="balanced", random_state=random_state
        )
        self._clf_cov = LogisticRegression(
            C=C, max_iter=max_iter, tol=tol, solver=solver, class_weight="balanced", random_state=random_state
        )
        self._clf_tab = LogisticRegression(
            C=C, max_iter=max_iter, tol=tol, solver=solver, class_weight="balanced", random_state=random_state
        )

    @staticmethod
    def _unpack(X: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(X, dict):
            return np.asarray(X["cov"], dtype=np.float64), np.asarray(X["tab"], dtype=np.float64)
        if isinstance(X, (tuple, list)) and len(X) == 2:
            return np.asarray(X[0], dtype=np.float64), np.asarray(X[1], dtype=np.float64)
        raise ModelValidationError("L8_TS_FUSION expects {'cov': cov_mats, 'tab': tab_feats} or (cov, tab)")

    def _fuse(self, tang: np.ndarray, tab: np.ndarray) -> np.ndarray:
        if self._fusion_mode == "balanced":
            return np.hstack([
                tang / np.sqrt(max(1, tang.shape[1])),
                tab / np.sqrt(max(1, tab.shape[1])),
            ])
        return np.hstack([tang, tab])

    def fit(self, X: Any, y: np.ndarray, *, ts_ref: Optional[np.ndarray] = None) -> "TangentSpaceFusionModel":
        cov, tab = self._unpack(X)
        validate_spd_batch(cov)
        if cov.shape[0] != tab.shape[0] or len(y) != cov.shape[0]:
            raise ModelValidationError("Mismatch in sample count across covariance, tabular, and y")
        if np.unique(y).size < 2:
            raise ModelValidationError("L8_TS_FUSION requires >= 2 classes")
        self._ref = ts_ref if ts_ref is not None else _log_euclidean_mean(cov)
        tang = _tangent_map(cov, self._ref)
        if self._fusion_mode == "late":
            self._clf_cov.fit(tang, y)
            self._clf_tab.fit(tab, y)
            self._classes = np.asarray(self._clf_tab.classes_)
        else:
            fused = self._fuse(tang, tab)
            self._clf.fit(fused, y)
            self._classes = np.asarray(self._clf.classes_)
        self._fitted = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted or self._ref is None:
            raise ModelNotFittedError("L8_TS_FUSION is not fitted")
        if self._fusion_mode == "late":
            proba = self.predict_proba(X)
            return np.asarray(self._classes[np.argmax(proba, axis=1)])
        cov, tab = self._unpack(X)
        validate_spd_batch(cov)
        fused = self._fuse(_tangent_map(cov, self._ref), tab)
        return np.asarray(self._clf.predict(fused))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not self._fitted or self._ref is None:
            raise ModelNotFittedError("L8_TS_FUSION is not fitted")
        cov, tab = self._unpack(X)
        validate_spd_batch(cov)
        tang = _tangent_map(cov, self._ref)
        if self._fusion_mode == "late":
            p_cov = np.asarray(self._clf_cov.predict_proba(tang), dtype=np.float64)
            p_tab = np.asarray(self._clf_tab.predict_proba(tab), dtype=np.float64)
            w = self._cov_weight
            return w * p_cov + (1.0 - w) * p_tab
        fused = self._fuse(tang, tab)
        return np.asarray(self._clf.predict_proba(fused), dtype=np.float64)
