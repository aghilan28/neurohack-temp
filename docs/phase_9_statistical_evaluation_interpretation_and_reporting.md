# Phase 9 — Statistical Evaluation, Interpretation & Reporting

## 1. Architecture Overview
- **`emolab.eval`**: `ModelEvaluationBundle`, `FoldEvaluationRecord`, `compute_classification_metrics()` (wrapping `foundation.evaluation.metrics` + `scikit-learn`), `group_bootstrap_ci()`, `grouped_permutation_test()`, `compare_models()` (with `IncompatibleComparisonError`), `analyze_errors()`, and `EvaluationEngine`.
- **`emolab.interpret`**: `InterpretationEngine` (`explain_classical()`, `explain_permutation()`) enforcing `causal_claim_permitted=False` and mandatory EMG/ocular artifact caveats.
- **`emolab.report`**: `ReportGenerator` (immutable JSON, CSV, Markdown reports with SHA-256 `manifest.json` and `PermittedClaim` governance) and `PredictionExporter` (`export_csv()`, `export_json()`, `SubmissionSchema`).
- **`emolab.cli`**: `evaluate`, `compare`, `report`, `export-predictions` command handlers.

## 2. Scientific Integrity & Limitations
- Probability-dependent metrics (`auroc`, `auprc`, `log_loss`, `brier_score`) are `None` when probabilities are absent or a fold has `< 2` classes.
- Group bootstrap and grouped permutation resample/permute at the independent group unit (`subject_or_group`), never treating overlapping windows as independent.
- `compare_models()` refuses to compare models across different `dataset_fingerprint`, `protocol_id`, `class_names`, or `sample_ids`.
