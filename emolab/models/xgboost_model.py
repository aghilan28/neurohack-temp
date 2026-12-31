"""Optional XGBoost tabular emotion classifier (L5_XGB), gated on xgboost availability."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import numpy as np

from .base import BaseEmotionModel, ModelSpec
from .exceptions import ModelNotFittedError, ModelUnavailableError, ModelValidationError

XGBOOST_AVAILABLE: bool = find_spec("xgboost") is not None


class XGBoostModel(BaseEmotionModel):
    """XGBoost classifier wrapper for tabular EEG features."""

    spec = ModelSpec(
        model_id="L5_XGB",
        family="boosting",
        required_representation="tabular",
        supports_proba=True,
        required_packages=("xgboost",),
        available=XGBOOST_AVAILABLE,
        hyperparams={
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        },
        description="XGBoost gradient-boosted trees classifier (requires xgboost)",
    )

    def __init__(self, **params: Any) -> None:
        if not XGBOOST_AVAILABLE:
            raise ModelUnavailableError(
                "XGBoost ('xgboost') is required for L5_XGB but is not installed in .venv",
                context={"model_id": self.spec.model_id, "required_packages": ["xgboost"]},
            )
        super().__init__(**params)
        merged = {**self.spec.hyperparams, **params}
        from xgboost import XGBClassifier

        merged.setdefault("eval_metric", "logloss")
        self._clf = XGBClassifier(**merged)
        self._label_to_idx: dict[Any, int] = {}
        self._idx_to_label: tuple[Any, ...] = ()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostModel":
        if X.ndim != 2 or X.shape[0] == 0:
            raise ModelValidationError(f"Expected non-empty 2D matrix, got shape {X.shape}")
        if not np.isfinite(X).all():
            raise ModelValidationError("L5_XGB received non-finite values; fold-local imputation required")
        classes = np.unique(y)
        if classes.size < 2:
            raise ModelValidationError("L5_XGB requires >= 2 classes in training fold")
        self._classes = classes
        self._idx_to_label = tuple(classes.tolist())
        self._label_to_idx = {lbl: i for i, lbl in enumerate(self._idx_to_label)}
        y_enc = np.array([self._label_to_idx[v] for v in y.tolist()], dtype=np.int64)
        self._clf.fit(X, y_enc)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self._classes is None:
            raise ModelNotFittedError("L5_XGB is not fitted")
        idx = np.asarray(self._clf.predict(X), dtype=int)
        return np.asarray(self._classes[idx])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L5_XGB is not fitted")
        return np.asarray(self._clf.predict_proba(X), dtype=np.float64)
