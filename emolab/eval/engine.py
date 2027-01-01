"""High-level EvaluationEngine combining fold, pooled, CI, and error analysis."""

from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.splits import PermittedClaim

from .aggregation import AggregatedResult
from .contracts import ModelEvaluationBundle
from .metrics import ClassificationMetrics, balanced_accuracy_from_arrays, compute_classification_metrics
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
    window_balanced_accuracy: Optional[float] = None
    trial_balanced_accuracy: Optional[float] = None
    subject_macro_balanced_accuracy: float = 0.0
    stimulus_macro_balanced_accuracy: Optional[float] = None
    headline_unit: str = "window"
    headline_balanced_accuracy: float = 0.0
    n_trials: Optional[int] = None
    n_windows_excluded: int = 0
    aggregation_dropped_trials: int = 0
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
        trial_result: Optional[AggregatedResult] = None,
        headline_unit: str = "trial",
        n_windows_excluded: int = 0,
        is_input_collapsed: bool = False,
        n_trials_after_aggregation: Optional[int] = None,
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

        # Subject-macro balanced accuracy (mean over unique group_ids)
        gid_arr = np.asarray(gids, dtype=object)
        subj_baccs = [
            balanced_accuracy_from_arrays(yt[gid_arr == g], yp[gid_arr == g])
            for g in dict.fromkeys(gids)
        ]
        subj_macro_bacc = round(float(np.mean(subj_baccs)), 6) if subj_baccs else mean_bal

        # Stimulus-macro balanced accuracy (when stimulus_ids are populated on folds, e.g. P09)
        stim_macro_bacc: Optional[float] = None
        if all(f.stimulus_ids for f in bundle.folds):
            st_arr = np.asarray([st for f in bundle.folds for st in f.stimulus_ids], dtype=object)
            st_baccs = [
                balanced_accuracy_from_arrays(yt[st_arr == st], yp[st_arr == st])
                for st in dict.fromkeys(st_arr.tolist())
            ]
            if st_baccs:
                stim_macro_bacc = round(float(np.mean(st_baccs)), 6)

        is_repeated = bundle.is_repeated_split or bundle.protocol_id == "P05" or bundle.has_repeated_samples
        eval_warnings: list[str] = []
        if is_repeated:
            eval_warnings.append(
                "Repeated-split evaluation detected (samples repeat across folds): "
                "pooled_metrics are not 1-prediction-per-sample OOF; use fold_metrics and mean/std across splits."
            )
        if bundle.protocol_id == "P09":
            std_bal = 0.0
            eval_warnings.append(
                "Per-fold metrics (n=1 trial/fold) are not meaningful for P09; use pooled/macro only. Fold SD suppressed."
            )

        unit = "group" if not bundle.permitted_claim.exploratory_only else "exploratory_unit"
        trial_bacc: Optional[float] = None
        n_trials: Optional[int] = None
        if trial_result is not None:
            trial_bacc = round(
                float(balanced_accuracy_from_arrays(trial_result.y_true, trial_result.y_pred)),
                6,
            )
            n_trials = len(trial_result.trial_keys)
            ci = group_bootstrap_ci(
                trial_result.y_true,
                trial_result.y_pred,
                trial_result.trial_group_ids,
                lambda a, b: balanced_accuracy_from_arrays(a, b),
                metric_name="trial_balanced_accuracy",
                resampling_unit=unit,
                n_boot=n_boot,
                seed=seed,
            )
        else:
            ci = group_bootstrap_ci(
                yt, yp, gids,
                lambda a, b: balanced_accuracy_from_arrays(a, b),
                metric_name="balanced_accuracy",
                resampling_unit=unit,
                n_boot=n_boot,
                seed=seed,
            )

        eff_unit: str
        win_bacc: Optional[float]
        if is_input_collapsed:
            trial_bacc = pooled.balanced_accuracy
            n_trials = n_trials_after_aggregation if n_trials_after_aggregation is not None else int(len(yt))
            win_bacc = None
            eff_unit = "trial" if headline_unit == "trial" else "window"
            headline_bacc = trial_bacc
        elif trial_result is not None:
            win_bacc = pooled.balanced_accuracy
            eff_unit = "trial" if headline_unit == "trial" else "window"
            headline_bacc = trial_bacc if eff_unit == "trial" else pooled.balanced_accuracy
            assert headline_bacc is not None
        else:
            win_bacc = pooled.balanced_accuracy
            eff_unit = "window"
            headline_bacc = pooled.balanced_accuracy
            eval_warnings.append(
                "No trial-level aggregation performed; headline falls back to window-level pooled balanced accuracy."
            )

        perm = None
        if n_permutations > 0:
            perm = grouped_permutation_test(
                yt, yp, gids,
                lambda a, b: balanced_accuracy_from_arrays(a, b),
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
            window_balanced_accuracy=win_bacc,
            trial_balanced_accuracy=trial_bacc,
            subject_macro_balanced_accuracy=subj_macro_bacc,
            stimulus_macro_balanced_accuracy=stim_macro_bacc,
            headline_unit=eff_unit,
            headline_balanced_accuracy=headline_bacc,
            n_trials=n_trials,
            n_windows_excluded=n_windows_excluded,
            evaluation_warnings=tuple(eval_warnings),
            bootstrap_ci=ci,
            permutation_test=perm,
            error_analysis=err,
        )
