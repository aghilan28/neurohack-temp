"""Classical ML classifiers (Majority baseline, Logistic Regression, Shrinkage LDA, SVM)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .base import BaseEmotionModel, ModelSpec
from .exceptions import ModelNotFittedError, ModelValidationError


def _validate_tabular_xy(X: np.ndarray, y: np.ndarray | None = None) -> None:
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ModelValidationError(f"Expected non-empty 2D tabular array, got shape {getattr(X, 'shape', None)}")
    if not np.isfinite(X).all():
        raise ModelValidationError("Tabular input X contains NaN or Inf")
    if y is not None:
        if len(y) != X.shape[0]:
            raise ModelValidationError(f"X rows ({X.shape[0]}) != len(y) ({len(y)})")


class MajorityBaselineModel(BaseEmotionModel):
    spec = ModelSpec(
        model_id="L0_MAJORITY",
        family="baseline",
        required_representation="tabular",
        supports_proba=True,
        required_packages=("scikit-learn",),
        description="Majority-class baseline learned strictly from training fold",
    )

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._est = DummyClassifier(strategy="most_frequent")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MajorityBaselineModel":
        _validate_tabular_xy(X, y)
        self._est.fit(X, y)
        self._classes = np.asarray(self._est.classes_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L0_MAJORITY is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L0_MAJORITY is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict_proba(X), dtype=np.float64)


class LogisticRegressionModel(BaseEmotionModel):
    spec = ModelSpec(
        model_id="L1_LOGREG",
        family="classical",
        required_representation="tabular",
        supports_proba=True,
        required_packages=("scikit-learn",),
        description="L2/ElasticNet Logistic Regression",
    )

    def __init__(self, C: float = 1.0, max_iter: int = 2000, class_weight: str | None = "balanced", random_state: int = 42, **params: Any) -> None:
        super().__init__(C=C, max_iter=max_iter, class_weight=class_weight, random_state=random_state, **params)
        self._est = LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight, random_state=random_state, **params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionModel":
        _validate_tabular_xy(X, y)
        if np.unique(y).size < 2:
            raise ModelValidationError("LogisticRegression requires >= 2 classes in training data")
        self._est.fit(X, y)
        self._classes = np.asarray(self._est.classes_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L1_LOGREG is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L1_LOGREG is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict_proba(X), dtype=np.float64)


class ShrinkageLDAModel(BaseEmotionModel):
    spec = ModelSpec(
        model_id="L2_LDA",
        family="classical",
        required_representation="tabular",
        supports_proba=True,
        required_packages=("scikit-learn",),
        description="Shrinkage Linear Discriminant Analysis",
    )

    def __init__(self, solver: str = "lsqr", shrinkage: str | float | None = "auto", **params: Any) -> None:
        if solver == "svd" and shrinkage is not None:
            raise ModelValidationError("scikit-learn LDA solver='svd' does not support shrinkage; use 'lsqr' or 'eigen'")
        super().__init__(solver=solver, shrinkage=shrinkage, **params)
        self._est = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage, **params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ShrinkageLDAModel":
        _validate_tabular_xy(X, y)
        if np.unique(y).size < 2:
            raise ModelValidationError("ShrinkageLDA requires >= 2 classes in training data")
        self._est.fit(X, y)
        self._classes = np.asarray(self._est.classes_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L2_LDA is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L2_LDA is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict_proba(X), dtype=np.float64)


class SVMModel(BaseEmotionModel):
    spec = ModelSpec(
        model_id="L3_SVM",
        family="classical",
        required_representation="tabular",
        supports_proba=True,
        required_packages=("scikit-learn",),
        description="Support Vector Machine (linear/RBF)",
    )

    def __init__(self, kernel: str = "rbf", C: float = 1.0, gamma: str | float = "scale", probability: bool = True, class_weight: str | None = "balanced", random_state: int = 42, **params: Any) -> None:
        super().__init__(kernel=kernel, C=C, gamma=gamma, probability=probability, class_weight=class_weight, random_state=random_state, **params)
        self._probability = probability
        self._est = SVC(kernel=kernel, C=C, gamma=gamma, probability=probability, class_weight=class_weight, random_state=random_state, **params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMModel":
        _validate_tabular_xy(X, y)
        if np.unique(y).size < 2:
            raise ModelValidationError("SVM requires >= 2 classes in training data")
        self._est.fit(X, y)
        self._classes = np.asarray(self._est.classes_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L3_SVM is not fitted")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ModelNotFittedError("L3_SVM is not fitted")
        if not self._probability:
            raise ModelValidationError("L3_SVM was configured with probability=False")
        _validate_tabular_xy(X)
        return np.asarray(self._est.predict_proba(X), dtype=np.float64)
