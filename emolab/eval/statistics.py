"""Group-aware bootstrap CIs, grouped permutation testing, model comparison, and error analysis."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import wilcoxon

from .contracts import ModelEvaluationBundle
from .exceptions import IncompatibleComparisonError
from .metrics import ClassificationMetrics, compute_classification_metrics


class BootstrapCIResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric_name: str
    point_estimate: float
    ci_low: Optional[float]
    ci_high: Optional[float]
    confidence_level: float
    n_resamples_requested: int
    n_resamples_succeeded: int
    resampling_unit: str
    interval_method: str = "percentile_group_bootstrap"
    supported: bool = True
    limitations: tuple[str, ...] = ()


class PermutationTestResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric_name: str
    observed_score: float
    p_value: Optional[float]
    n_permutations: int
    permutation_unit: str
    null_mean: Optional[float] = None
    null_std: Optional[float] = None
    supported: bool = True
    limitations: tuple[str, ...] = ()


class ModelComparisonResult(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_a: str
    model_b: str
    metric_name: str
    mean_a: float
    mean_b: float
    mean_diff: float
    paired_p_value: Optional[float]
    test_used: str
    independent_unit: str
    limitations: tuple[str, ...] = ()


class ErrorAnalysisReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    overall_class_counts: dict[str, int]
    predicted_class_counts: dict[str, int]
    n_errors: int
    error_rate: float
    misclassified_sample_ids: tuple[str, ...]
    group_accuracies: dict[str, float]
    stimulus_accuracies: dict[str, float] = {}


def group_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: tuple[str, ...],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    metric_name: str = "balanced_accuracy",
    resampling_unit: str = "subject_or_group",
    n_boot: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
    min_groups: int = 3,
) -> BootstrapCIResult:
    """Group-level percentile bootstrap (never resamples dependent windows independently)."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_boot < 0:
        raise ValueError(f"n_boot must be >= 0, got {n_boot}")
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    point = float(metric_fn(yt, yp))
    unique_groups = sorted(set(group_ids))
    n_g = len(unique_groups)

    if n_boot == 0:
        return BootstrapCIResult(
            metric_name=metric_name,
            point_estimate=round(point, 6),
            ci_low=None,
            ci_high=None,
            confidence_level=confidence,
            n_resamples_requested=n_boot,
            n_resamples_succeeded=0,
            resampling_unit=resampling_unit,
            supported=False,
            limitations=("n_boot=0 requested; bootstrap CI skipped",),
        )

    if n_g < min_groups:
        return BootstrapCIResult(
            metric_name=metric_name,
            point_estimate=round(point, 6),
            ci_low=None,
            ci_high=None,
            confidence_level=confidence,
            n_resamples_requested=n_boot,
            n_resamples_succeeded=0,
            resampling_unit=resampling_unit,
            supported=False,
            limitations=(f"Group count ({n_g}) < minimum ({min_groups}) for valid group bootstrap CI",),
        )

    by_group: dict[str, list[int]] = {g: [] for g in unique_groups}
    for idx, g in enumerate(group_ids):
        by_group[g].append(idx)

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=n_g, replace=True)
        sel_idx = [i for g in sampled_groups for i in by_group[str(g)]]
        if not sel_idx or np.unique(yt[sel_idx]).size < 2:
            continue
        boot_vals.append(float(metric_fn(yt[sel_idx], yp[sel_idx])))

    if not boot_vals:
        return BootstrapCIResult(
            metric_name=metric_name,
            point_estimate=round(point, 6),
            ci_low=None,
            ci_high=None,
            confidence_level=confidence,
            n_resamples_requested=n_boot,
            n_resamples_succeeded=0,
            resampling_unit=resampling_unit,
            supported=False,
            limitations=("All bootstrap resamples were degenerate (single-class)",),
        )

    alpha = 1.0 - confidence
    lo = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapCIResult(
        metric_name=metric_name,
        point_estimate=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        confidence_level=confidence,
        n_resamples_requested=n_boot,
        n_resamples_succeeded=len(boot_vals),
        resampling_unit=resampling_unit,
        supported=True,
    )


def grouped_permutation_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: tuple[str, ...],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    metric_name: str = "balanced_accuracy",
    permutation_unit: str = "group",
    n_permutations: int = 200,
    seed: int = 42,
) -> PermutationTestResult:
    """Permute labels at the independent group unit level (preserves parent-trial structure)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    obs = float(metric_fn(yt, yp))
    if n_permutations < 1:
        return PermutationTestResult(
            metric_name=metric_name,
            observed_score=round(obs, 6),
            p_value=None,
            n_permutations=n_permutations,
            permutation_unit=permutation_unit,
            supported=False,
            limitations=(f"n_permutations={n_permutations} < 1; permutation test skipped",),
        )
    unique_groups = sorted(set(group_ids))
    if len(unique_groups) < 3:
        return PermutationTestResult(
            metric_name=metric_name,
            observed_score=round(obs, 6),
            p_value=None,
            n_permutations=n_permutations,
            permutation_unit=permutation_unit,
            supported=False,
            limitations=(f"Group count ({len(unique_groups)}) < 3; grouped permutation unsupported",),
        )

    # Map each group to its indices and verify equal group sizes for exact block permutation
    by_group: dict[str, list[int]] = {g: [] for g in unique_groups}
    for idx, g in enumerate(group_ids):
        by_group[g].append(idx)
    group_sizes = {len(v) for v in by_group.values()}
    if len(group_sizes) > 1:
        return PermutationTestResult(
            metric_name=metric_name,
            observed_score=round(obs, 6),
            p_value=None,
            n_permutations=n_permutations,
            permutation_unit=permutation_unit,
            supported=False,
            limitations=("Unequal group sizes across permutation units; exact group-block permutation unsupported",),
        )

    rng = np.random.default_rng(seed)
    null_scores: list[float] = []
    group_blocks = [yt[by_group[g]] for g in unique_groups]
    for _ in range(n_permutations):
        perm_order = rng.permutation(len(unique_groups))
        y_perm = np.empty_like(yt)
        for target_g_idx, src_g_idx in enumerate(perm_order):
            target_indices = by_group[unique_groups[target_g_idx]]
            y_perm[target_indices] = group_blocks[src_g_idx]
        null_scores.append(float(metric_fn(y_perm, yp)))

    null_arr = np.asarray(null_scores, dtype=np.float64)
    p_val = float((1.0 + np.sum(null_arr >= obs)) / (1.0 + len(null_arr)))
    return PermutationTestResult(
        metric_name=metric_name,
        observed_score=round(obs, 6),
        p_value=round(p_val, 6),
        n_permutations=n_permutations,
        permutation_unit=permutation_unit,
        null_mean=round(float(np.mean(null_arr)), 6),
        null_std=round(float(np.std(null_arr)), 6),
        supported=True,
    )


def compare_models(
    bundle_a: ModelEvaluationBundle,
    bundle_b: ModelEvaluationBundle,
    *,
    metric_name: str = "balanced_accuracy",
) -> ModelComparisonResult:
    """Compare two models only if dataset, protocol, class mapping, and folds match."""
    if bundle_a.dataset_fingerprint != bundle_b.dataset_fingerprint:
        raise IncompatibleComparisonError("Cannot compare models evaluated on different dataset fingerprints")
    if bundle_a.protocol_id != bundle_b.protocol_id:
        raise IncompatibleComparisonError(
            f"Cannot compare incompatible protocols: {bundle_a.protocol_id} vs {bundle_b.protocol_id}"
        )
    if bundle_a.class_names != bundle_b.class_names:
        raise IncompatibleComparisonError("Cannot compare models with different class_names mappings")
    if len(bundle_a.folds) != len(bundle_b.folds):
        raise IncompatibleComparisonError("Fold counts differ between models")

    eff_metric = "log_loss_val" if metric_name == "log_loss" else metric_name
    _valid_metrics = {
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "cohen_kappa",
        "mcc",
        "auroc",
        "auprc",
        "log_loss_val",
        "brier_score",
    }
    if eff_metric not in _valid_metrics or eff_metric not in ClassificationMetrics.model_fields:
        raise IncompatibleComparisonError(f"Unsupported comparison metric_name: {metric_name!r}")

    scores_a: list[float] = []
    scores_b: list[float] = []
    for fa, fb in zip(bundle_a.folds, bundle_b.folds):
        if fa.sample_ids != fb.sample_ids:
            raise IncompatibleComparisonError(f"Fold {fa.fold_id} sample_ids do not match between models")
        ma = compute_classification_metrics(fa.y_true, fa.y_pred, y_proba=fa.y_proba, class_names=bundle_a.class_names)
        mb = compute_classification_metrics(fb.y_true, fb.y_pred, y_proba=fb.y_proba, class_names=bundle_b.class_names)
        va = getattr(ma, eff_metric)
        vb = getattr(mb, eff_metric)
        if va is None or vb is None:
            raise IncompatibleComparisonError(
                f"Comparison metric {metric_name!r} is undefined (None) on fold {fa.fold_id}"
            )
        scores_a.append(float(va))
        scores_b.append(float(vb))

    diffs = np.asarray(scores_a) - np.asarray(scores_b)
    p_val: Optional[float] = None
    test_used = "descriptive_only"
    lims: list[str] = []
    if len(scores_a) >= 5 and np.any(diffs != 0):
        _, p_raw = wilcoxon(scores_a, scores_b)
        p_val = round(float(p_raw), 6)
        test_used = "wilcoxon_signed_rank_fold_paired"
    else:
        lims.append(f"Paired Wilcoxon test skipped (n_folds={len(scores_a)} < 5 or zero differences)")

    return ModelComparisonResult(
        model_a=bundle_a.model_id,
        model_b=bundle_b.model_id,
        metric_name=metric_name,
        mean_a=round(float(np.mean(scores_a)), 6),
        mean_b=round(float(np.mean(scores_b)), 6),
        mean_diff=round(float(np.mean(diffs)), 6),
        paired_p_value=p_val,
        test_used=test_used,
        independent_unit="fold",
        limitations=tuple(lims),
    )


def analyze_errors(bundle: ModelEvaluationBundle) -> ErrorAnalysisReport:
    yt, yp, _, sids, gids = bundle.pooled_arrays()
    names = bundle.class_names
    overall_counts = {names[c]: int(np.sum(yt == c)) for c in range(len(names))}
    pred_counts = {names[c]: int(np.sum(yp == c)) for c in range(len(names))}
    err_mask = yt != yp
    err_sids = tuple(sids[i] for i in range(len(sids)) if err_mask[i])

    by_g: dict[str, list[bool]] = {}
    for i, g in enumerate(gids):
        by_g.setdefault(g, []).append(bool(yt[i] == yp[i]))
    g_acc = {g: round(float(np.mean(vals)), 6) for g, vals in sorted(by_g.items())}

    stim_acc: dict[str, float] = {}
    if all(f.stimulus_ids for f in bundle.folds):
        st_ids = tuple(st for f in bundle.folds for st in f.stimulus_ids)
        by_st: dict[str, list[bool]] = {}
        for i, st in enumerate(st_ids):
            by_st.setdefault(st, []).append(bool(yt[i] == yp[i]))
        stim_acc = {st: round(float(np.mean(vals)), 6) for st, vals in sorted(by_st.items())}

    return ErrorAnalysisReport(
        overall_class_counts=overall_counts,
        predicted_class_counts=pred_counts,
        n_errors=int(np.sum(err_mask)),
        error_rate=round(float(np.mean(err_mask)), 6),
        misclassified_sample_ids=err_sids,
        group_accuracies=g_acc,
        stimulus_accuracies=stim_acc,
    )
