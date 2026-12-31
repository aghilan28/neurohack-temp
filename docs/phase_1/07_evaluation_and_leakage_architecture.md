# 07 — Evaluation and Leakage-Control Architecture

## Diagram 3: Evaluation & Leakage-Control Relationships

```mermaid
flowchart TD
    ID["Dataset Identities (subject, session, trial, stimulus, window)"] --> PROF["DatasetProfile (Nesting & Overlap Check)"]
    PROF --> PROTO["Protocol Selection (P01-P10, Mandate Precedence)"]
    PROTO --> BOUND["SplitBoundary (Enforced Disjoint Keys)"]
    BOUND --> FOLD["FoldContext (train_idx, val_idx, test_idx)"]

    FOLD --> GUARD{"FoldContext.guard_fit()"}
    GUARD -- "Test indices leaked" --> REJECT["RAISE LeakageError (L01-L05)"]
    GUARD -- "Train-Only" --> LEDGER["FitLedger (Records Every Fitted Step)"]

    LEDGER --> T1["Scaling / Imputation (L06, L07)"]
    LEDGER --> T2["Feature Selection / PCA (L08, L09)"]
    LEDGER --> T3["Covariance Reference (L09)"]
    LEDGER --> T4["Resampling / Augmentation (L10)"]
    LEDGER --> T5["Inner-CV Tuning / Threshold / Calibration (L11, L12)"]

    T1 & T2 & T3 & T4 & T5 --> FIT["Fit Model on Train Only (FitLedger Verified)"]
    FIT --> EVAL["Evaluate on Isolated Test Fold"]
    EVAL --> CLAIM["PermittedClaim (Verified Hierarchy + Protocol + Sampling Structure, L16)"]
```

- **Enforceable Fit Interface & `FitLedger`:** Every data-fitted operation (scaling, imputation, PCA, feature selection, covariance reference, resampling/augmentation, inner-CV tuning, calibration, threshold selection) must execute via `FoldContext.guard_fit()` and append a `FitLedgerEntry(operation, partition="train_only", fold_id, fitted_state_hash, provenance)`. `FoldTrainingPipeline` (`emolab/models/pipeline.py`) asserts that every stateful step has a matching `FitLedgerEntry` bound to `fold_id` before `predict_proba(X_test)` is permitted; any unledgered fitted transform raises `LeakageError`.
- **Rigorous `PermittedClaim` Policy:** `PermittedClaim` is derived jointly from `DatasetProfile` (verified hierarchy, `n_subjects`, `shared_stimulus_across_subjects`), executed protocol (`P01`–`P10`), and sampling structure—explicitly distinguishing `SUBJECT_GENERALIZATION` (`P01`/`P03`/`P04`/`P09`), `WITHIN_SUBJECT_SESSION` (`P06`), `WITHIN_SESSION_TRIAL` (`P07`), `STIMULUS_DISJOINT` (`P08`), `DOUBLE_DISJOINT` (`P09`), and `EXPLORATORY_ONLY` (`P10`).
- **16 Leakage Checks (`L01`–`L16`):** Cover index/group/window/duplicate-checksum/duplicate-signature disjointness (`L01`–`L05`), fold-local scaling/imputation/selection/PCA/covariance/resampling/tuning/calibration (`L06`–`L12`), no label-derived features (`L13`), no global pre-split normalization (`L14`), stimulus leakage (`L15`), and claim-scope consistency (`L16`).
- **Single Choke Point:** `emolab/models/pipeline.py` is the only allowed model-fitting entry point.
