# Phase 5 — Statistical Evaluation Specification (`emolab.eval`)

## 1. Core Metrics (Wrapping `foundation.evaluation.metrics`)

- **Primary Metrics**: `accuracy`, `balanced_accuracy`, `macro_f1`, `macro_precision`, `macro_sensitivity` (recall), `macro_specificity`, `confusion_matrix`.
- **Per-Class Metrics**: `support`, `tp`, `fp`, `fn`, `tn`, `sensitivity`, `specificity`, `precision`, `f1`, `auroc`.
- **AUROC Policy**: Computed via `foundation.evaluation.metrics._auroc_ovr` only when both positive and negative samples exist in `y_true` for that class. If a fold lacks a class, `auroc = None` (never imputed as `0.5` or `0.0`).
- **Class Imbalance Diagnostics**: Majority-class baseline accuracy, effective class ratio, and per-class support table.

---

## 2. Fold Aggregation, Uncertainty & Significance Testing

1. **Fold-Level & Pooled Metrics**:
   - Report **mean ± std** across folds AND **out-of-fold pooled** metrics (with explicit note if fold sizes vary).
2. **Confidence Intervals**:
   - **Subject-Level Bootstrap** (`n_boot = 1000`, fixed seed) when `n_subjects >= 5` and protocol is subject-disjoint (`P01`/`P03`/`P04`/`P09`).
   - When `n_subjects < 5` or protocol is `P06`/`P07`/`P10`, CIs are marked `NOT_APPLICABLE` rather than fabricating invalid normal-approximation intervals.
3. **Permutation Testing**:
   - Optional label-permutation test (`n_permutations` configurable, group-respecting: permute labels at the unit of `enforced_disjoint_keys`) to compute empirical `p_value`.
4. **Multiple-Comparison Correction**:
   - Holm-Bonferroni (`scipy.stats` / deterministic implementation) when comparing `> 1` model against `L0` baseline.
5. **Generalization Gap & Baseline Comparison**:
   - Compute `train_metric - test_metric` per fold and `model_metric - L0_baseline_metric`.
6. **Edge Cases**:
   - Fold with `< 2` classes in `y_test` → `auroc = None`, `balanced_accuracy` computed over present classes with warning flag.
   - `P10` (`Exploratory`) → `PermittedClaim` restricts output banner to `EXPLORATORY ONLY — NO GENERALIZATION CLAIM`.
