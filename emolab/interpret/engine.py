"""Scientifically cautious model interpretation engine."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, ConfigDict


class ExplanationResult(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    method: str
    feature_names: tuple[str, ...]
    importances: tuple[float, ...]
    importance_type: str  # "predictive_importance" (never "causal_evidence")
    causal_claim_permitted: bool = False
    artifact_caveats: tuple[str, ...] = (
        "Predictive importance reflects statistical association in this dataset, NOT causal or physiological proof.",
        "High-frequency EEG features may reflect EMG/muscle contamination; frontal features may reflect ocular artifacts.",
    )
    notes: str = ""


class InterpretationEngine:
    """Computes model explanations while enforcing scientific interpretation safeguards."""

    def explain_classical(
        self,
        model: Any,
        feature_names: tuple[str, ...],
        *,
        model_id: str = "",
    ) -> ExplanationResult:
        est = getattr(model, "_est", model)
        mid = model_id or getattr(getattr(model, "spec", None), "model_id", type(est).__name__)

        if hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=np.float64)
            imp = np.mean(np.abs(coef), axis=0) if coef.ndim == 2 else np.abs(coef)
            method = "linear_abs_coefficients"
        elif hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=np.float64)
            method = "tree_feature_importances"
        else:
            raise ValueError(f"Estimator {mid!r} exposes neither coef_ nor feature_importances_; use explain_permutation()")

        if len(feature_names) != imp.size:
            raise ValueError(f"feature_names ({len(feature_names)}) != importances ({imp.size})")

        return ExplanationResult(
            model_id=mid,
            method=method,
            feature_names=feature_names,
            importances=tuple(round(float(x), 6) for x in imp),
            importance_type="predictive_importance",
            causal_claim_permitted=False,
            notes="Coefficient magnitudes depend on fold-local scaling.",
        )

    def explain_permutation(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: tuple[str, ...],
        score_fn: Callable[[np.ndarray, np.ndarray], float],
        *,
        n_repeats: int = 5,
        seed: int = 42,
        model_id: str = "",
    ) -> ExplanationResult:
        if X.shape[1] != len(feature_names):
            raise ValueError(f"X columns ({X.shape[1]}) != len(feature_names) ({len(feature_names)})")
        mid = model_id or getattr(getattr(model, "spec", None), "model_id", "model")
        base_score = float(score_fn(y, model.predict(X)))
        rng = np.random.default_rng(seed)

        importances: list[float] = []
        for j in range(X.shape[1]):
            drops = []
            X_perm = X.copy()
            for _ in range(n_repeats):
                X_perm[:, j] = rng.permutation(X[:, j])
                drops.append(base_score - float(score_fn(y, model.predict(X_perm))))
            importances.append(round(float(np.mean(drops)), 6))

        return ExplanationResult(
            model_id=mid,
            method="permutation_importance",
            feature_names=feature_names,
            importances=tuple(importances),
            importance_type="predictive_importance",
            causal_claim_permitted=False,
            notes=f"Model-agnostic permutation importance (n_repeats={n_repeats}, seed={seed}).",
        )
