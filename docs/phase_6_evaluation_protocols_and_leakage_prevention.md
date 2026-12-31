# Phase 6 — Evaluation Protocols & Leakage Prevention (`emolab.splits`)

## 1. Architecture Overview
`emolab.splits` separates **partition generation** (`AdaptiveSplitSelector`), **fit-boundary enforcement** (`SplitBoundary`, `FoldContext.guard_fit()`, `FitLedger`), and **evaluation governance** (`PermittedClaim`).

## 2. P01–P10 Protocol Registry
Preserves all 10 established protocol IDs (`P01` LOSO, `P02` LeaveOneGroupOut, `P03` GroupKFold, `P04` StratifiedGroupKFold, `P05` GroupShuffleSplit, `P06` SessionDisjoint, `P07` TrialDisjoint, `P08` StimulusDisjoint, `P09` DoubleDisjoint, `P10` Exploratory). Never silently falls back to a weaker protocol when a mandated protocol is ineligible (`SplitEligibilityError`).

## 3. Identity & Grouping Semantics
`resolve_groups()` uses composite keys (`subject_id`, `(subject_id, session_id)`, `(subject_id, session_id, trial_id)`, `stimulus_id`) from `SampleRef`. Missing/unverified group keys raise `SplitEligibilityError` rather than fabricating IDs.

## 4. SplitBoundary, FoldContext & FitLedger
- `SplitBoundary`: Immutable Pydantic model holding disjoint `train_indices`, `val_indices`, `test_indices` and sample IDs (no EEG array copies).
- `SplitManifest`: Canonical JSON + 64-char SHA-256 checksum (`to_json()` / `from_json()`) rejecting dataset/config fingerprint mismatches.
- `FoldContext.guard_fit()`: Authorizes training-only slices, rejects held-out/mixed indices with `FitAuthorizationError` (`LeakageError`), and logs both authorized/executed and rejected attempts in `FitLedger`.

## 5. Nested Evaluation & Claim-Strength Governance
- `generate_inner_folds()` generates inner development splits strictly from `outer_ctx.boundary.train_indices`.
- `derive_permitted_claim()` constrains `PermittedClaim` (`SUBJECT_GENERALIZATION`, `WITHIN_SUBJECT_SESSION`, `WITHIN_SESSION_TRIAL`, `STIMULUS_DISJOINT`, `DOUBLE_DISJOINT`, `EXPLORATORY_ONLY`) to verified disjointness and group counts.

## 6. Phase 7 & 8 Integration Instructions
Phases 7 and 8 must execute all stateful transforms (scaling, imputation, feature selection, covariance reference, tuning, calibration, model fitting) inside `FoldContext.guard_fit()` via `emolab/models/pipeline.py` and verify `FitLedger.assert_fold_clean(fold_id)`.
