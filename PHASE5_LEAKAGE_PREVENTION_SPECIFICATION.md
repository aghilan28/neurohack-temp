# Phase 5 — Leakage Prevention Specification (`L1`–`L16` & Training Choke Point)

## 1. Single Training Choke Point

**`emolab/models/pipeline.py` (`FoldTrainingPipeline.fit_predict`)** is the **only** approved model-fitting entry point in `emolab`. No model, tuner, scaler, or feature selector may be fitted outside `FoldContext.guard_fit()`.

```python
# Conceptual contract enforced in emolab/splits/context.py & emolab/models/pipeline.py
with fold_ctx.guard_fit(X_train, y_train, groups_train) as guarded:
    # Only train-fold indices are visible inside this context.
    # Test indices are masked/excluded; any attempt to pass test indices raises LeakageError.
    fitted = pipeline.fit(guarded.X_train, guarded.y_train)
preds = pipeline.predict_proba(X_test)
```

---

## 2. Complete 16-Check Leakage Registry (`L1`–`L16`)

| ID | Check Name | What It Verifies | Enforcement Point | Test Strategy |
|---|---|---|---|---|
| `L01` | Index Disjointness | `train_idx ∩ test_idx == ∅` and `train_idx ∩ val_idx == ∅` | `SplitPlan` builder | Unit + adversarial overlapping index test |
| `L02` | Group Disjointness | `groups(train) ∩ groups(test) == ∅` for all `enforced_disjoint_keys` | `FoldContext.guard_fit` | Adversarial shared-subject/session test |
| `L03` | Window/Epoch Non-Splitting | Overlapping windows from the same trial/recording never span train and test | `emolab.splits.resolver` | Adversarial sliding-window boundary test |
| `L04` | Duplicate Recording Guard | Identical `checksum_sha256` recordings cannot appear in both train and test | `DatasetProfile` + `SplitPlan` | Adversarial duplicate-file test |
| `L05` | Duplicate Trial Signature Guard | Identical signal hashes (`hash_array`) cannot span train and test | `DatasetProfile` + `SplitPlan` | Adversarial cloned-array test |
| `L06` | Fold-Local Scaling | `StandardScaler` / `RobustScaler` fitted strictly on `X_train` | `emolab/models/pipeline.py` | Verify scaler `mean_`/`scale_` match `X_train` only |
| `L07` | Fold-Local Imputation | Missing-value imputers fitted strictly on `X_train` | `emolab/models/pipeline.py` | Adversarial NaN test-fold injection |
| `L08` | Fold-Local Feature Selection | Variance threshold / Mutual Info / SelectKBest fitted strictly on `(X_train, y_train)` | `emolab/models/pipeline.py` | Adversarial noise-feature with test-only correlation |
| `L09` | Fold-Local Dimensionality Reduction | PCA / CSP / Riemannian tangent space fitted strictly on `X_train` | `emolab/models/pipeline.py` | Verify projection matrix independent of `X_test` |
| `L10` | Fold-Local Resampling | SMOTE / class-balancing oversampling applied only to `X_train` after split | `emolab/models/pipeline.py` | Verify `len(X_test)` unchanged & synthetic samples never in test |
| `L11` | Fold-Local Hyperparameter Tuning | Inner CV runs strictly inside `train_indices` (nested CV) | `emolab/models/pipeline.py` | Verify `X_test` not passed to tuner |
| `L12` | Fold-Local Threshold/Calibration | Decision thresholds / probability calibration fitted on `val` or inner-CV, never `test` | `emolab/models/pipeline.py` | Verify threshold invariant to `X_test` perturbation |
| `L13` | No Label-Derived Features | Feature extraction receives `X` only, never `y` | `emolab.features` signature | Static/runtime signature check (`y` absent) |
| `L14` | No Global Normalization Before Split | Dataset-wide z-scoring across subjects/sessions is prohibited before `splits` | `emolab.prep` + `emolab.features` | Adversarial test with shifted test-subject mean |
| `L15` | Stimulus Leakage Guard | Flags/blocks shared `stimulus_id` across train/test when `P09` (`DoubleDisjoint`) is required | `emolab.splits` | Adversarial shared-stimulus test |
| `L16` | Claim-Scope Consistency | `PermittedClaim` cannot claim generalization over any axis not in `enforced_disjoint_keys` | `emolab.eval` | Unit test asserting `PermittedClaim` downgrade |
