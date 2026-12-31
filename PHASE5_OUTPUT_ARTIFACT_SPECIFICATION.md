# Phase 5 — Output & Artifact Specification (`runs/<run_id>/`)

Every `emolab run` creates a **new, immutable** run directory `D:\NEUROHACK\runs\<run_id>\`. Existing `run_id` directories are **never** overwritten silently (fail with `ConfigError` unless a fresh `run_id` is minted).

## Directory Layout & Artifact Schemas

```text
runs/<run_id>/
├── manifest.json             # Run metadata, status, artifact SHA-256 map, PermittedClaim
├── dataset_profile.json      # Full ~35-field DatasetProfile snapshot
├── results.csv               # Model-level summary (model_id, protocol, macro_f1, bal_acc, acc, ci_low, ci_high, p_val)
├── folds.csv                 # Per-fold metrics (model_id, fold_id, train_n, test_n, held_out_groups, metrics...)
├── predictions.csv           # Out-of-fold predictions (sample_id, subject_id, fold_id, y_true, y_pred, prob_*)
├── per_class_metrics.csv     # Per-class precision, recall/sensitivity, specificity, f1, auroc, support
├── importances.csv           # Feature/channel/band importances (model_id, feature, channel, family, importance, std)
├── figures/                  # Confusion matrices, ROC/PR curves (where valid), band/channel importance plots
├── logs/
│   └── emolab.log            # Structured run log
├── configuration/
│   ├── resolved_config.yaml  # Effective config after CLI > YAML > defaults merge
│   └── declarations.json     # Explicit DECLARED vs VERIFIED metadata audit
└── provenance/
    ├── provenance.json       # Python version, lockfile hash, git/code hash, input file checksums
    └── split_plan.json       # Deterministic SplitPlan + L01-L16 check results
```

- `manifest.json` records `"claim_level"`, `"allowed_axes"`, `"prohibited_claims"`, and `"exploratory_only": bool`.
- `report --run-id <id>` reads only from `runs/<run_id>/` and never triggers retraining.
