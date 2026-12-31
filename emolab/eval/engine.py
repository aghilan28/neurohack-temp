"""High-level EvaluationEngine combining fold, pooled, CI, and error analysis."""

from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import balanced_accuracy_score

from emolab.splits import PermittedClaim

from .contracts import ModelEvaluationBundle
from .metrics import ClassificationMetrics, compute_classification_metrics
from .statistics import (
    BootstrapCIResult,
    ErrorAnalysisReport,
    PermutationTestResult,
    analyze_errors,
    group_bootstrap_ci,
    grouped_permutation_test,
)


class EvaluationSummary(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    run_id: str
    model_id: str
    protocol_id: str
    dataset_id: str
    dataset_fingerprint: str
    config_fingerprint: str
    permitted_claim: PermittedClaim
    pooled_metrics: ClassificationMetrics
    fold_metrics: tuple[ClassificationMetrics, ...]
    mean_fold_balanced_accuracy: float
    std_fold_balanced_accuracy: float = 0.0
    is_repeated_split: bool = False
    pooled_is_oof: bool = True
    evaluation_warnings: tuple[str, ...] = ()
    bootstrap_ci: Optional[BootstrapCIResult] = None
    permutation_test: Optional[PermutationTestResult] = None
    error_analysis: ErrorAnalysisReport


class EvaluationEngine:
    """Computes leakage-aware, claim-governed evaluation summaries."""

    def evaluate_bundle(
        self,
        bundle: ModelEvaluationBundle,
        *,
        n_boot: int = 200,
        n_permutations: int = 0,
        seed: int = 42,
    ) -> EvaluationSummary:
        yt, yp, ypr, _, gids = bundle.pooled_arrays()
        pooled = compute_classification_metrics(yt, yp, y_proba=ypr, class_names=bundle.class_names)

        fold_ms = tuple(
            compute_classification_metrics(f.y_true, f.y_pred, y_proba=f.y_proba, class_names=bundle.class_names)
            for f in bundle.folds
        )
        fold_baccs = [m.balanced_accuracy for m in fold_ms]
        mean_bal = round(float(np.mean(fold_baccs)), 6)
        std_bal = round(float(np.std(fold_baccs, ddof=1 if len(fold_baccs) > 1 else 0)), 6)

        is_repeated = bundle.is_repeated_split or bundle.protocol_id == "P05" or bundle.has_repeated_samples
        eval_warnings: list[str] = []
        if is_repeated:
            eval_warnings.append(
                "Repeated-split evaluation detected (samples repeat across folds): "
                "pooled_metrics are not 1-prediction-per-sample OOF; use fold_metrics and mean/std across splits."
            )

        unit = "group" if not bundle.permitted_claim.exploratory_only else "exploratory_unit"
        ci = group_bootstrap_ci(
            yt, yp, gids,
            lambda a, b: float(balanced_accuracy_score(a, b)),
            metric_name="balanced_accuracy",
            resampling_unit=unit,
            n_boot=n_boot,
            seed=seed,
        )
        perm = None
        if n_permutations > 0:
            perm = grouped_permutation_test(
                yt, yp, gids,
                lambda a, b: float(balanced_accuracy_score(a, b)),
                metric_name="balanced_accuracy",
                permutation_unit=unit,
                n_permutations=n_permutations,
                seed=seed,
            )
        err = analyze_errors(bundle)

        return EvaluationSummary(
            run_id=bundle.run_id,
            model_id=bundle.model_id,
            protocol_id=bundle.protocol_id,
            dataset_id=bundle.dataset_id,
            dataset_fingerprint=bundle.dataset_fingerprint,
            config_fingerprint=bundle.config_fingerprint,
            permitted_claim=bundle.permitted_claim,
            pooled_metrics=pooled,
            fold_metrics=fold_ms,
            mean_fold_balanced_accuracy=mean_bal,
            std_fold_balanced_accuracy=std_bal,
            is_repeated_split=is_repeated,
            pooled_is_oof=not is_repeated,
            evaluation_warnings=tuple(eval_warnings),
            bootstrap_ci=ci,
            permutation_test=perm,
            error_analysis=err,
        )
