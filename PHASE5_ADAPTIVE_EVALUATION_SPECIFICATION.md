# Phase 5 — Adaptive Evaluation Specification (Phase 3-A v2)

> **Binding Rule:** No hardcoded LOSO. Protocol selection is driven by `DatasetProfile` and explicit competition mandates.

---

## 1. Ten-Protocol Registry (`P01`–`P10`)

| ID | Protocol | Enforced Disjoint Keys | Eligibility Requirements | Claim Strength |
|---|---|---|---|---|
| `P01` | `LOSO` (Leave-One-Subject-Out) | `("subject_id",)` (+ `"session_id"`, `"trial_id"` by nesting) | `n_subjects >= 3`, all classes present in `>= 2` subjects, `subject_ids` `VERIFIED`/`DECLARED` | `SUBJECT_GENERALIZATION` |
| `P02` | `LeaveOneGroupOut` | User/competition-specified group key | `n_groups >= 3`, all classes in `>= 2` groups | Group-dependent |
| `P03` | `GroupKFold` | `("subject_id",)` (or primary group) | `n_subjects >= k` (default `k=5`), `subject_ids` present | `SUBJECT_GENERALIZATION` |
| `P04` | `StratifiedGroupKFold` | `("subject_id",)` | `n_subjects >= k`, multi-class, class balance across groups supports stratification | `SUBJECT_GENERALIZATION` |
| `P05` | `GroupShuffleSplit` | `("subject_id",)` | `n_subjects >= 3`, repeated random group splits with fixed seed | `SUBJECT_GENERALIZATION` (weaker than `P01`/`P04` if `n_subjects` small) |
| `P06` | `SessionDisjoint` | `("session_id",)` | Single or few subjects (`n_subjects < 3`), `n_sessions >= 2`, `session_ids` present | `WITHIN_SUBJECT_SESSION` |
| `P07` | `TrialDisjoint` | `("trial_id",)` | No subject/session disjointness feasible, `n_trials >= 5`, `trial_ids` present | `WITHIN_SESSION_TRIAL` (Weak / Restricted) |
| `P08` | `StimulusDisjoint` | `("stimulus_id",)` | `n_stimuli >= 3`, `stimulus_ids` present | `STIMULUS_DISJOINT` |
| `P09` | `DoubleDisjoint` | `("subject_id", "stimulus_id")` | `n_subjects >= 3` AND `n_stimuli >= 3` with shared stimuli across subjects | `DOUBLE_DISJOINT` (Strongest) |
| `P10` | `Exploratory` | None (or window-level fallback) | Only when `P01`–`P09` are all ineligible; **explicitly labelled EXPLORATORY ONLY** | `EXPLORATORY_ONLY` (No generalization claim) |

---

## 2. Deterministic Selection & Claim Rules (Phase 3-A v2)

1. **Competition Mandate Precedence**: If `config.evaluation.mandated_protocol` is set, validate its eligibility. Never silently replace a mandated protocol — if ineligible, raise `SplitEligibilityError`.
2. **Stop Gates**:
   - `unknown_label_count > 0` → controlled failure (`ValidationError`) until mapped.
   - `n_classes < 2` → stop before classification evaluation (`SplitEligibilityError`).
3. **Shared Stimuli**: If `shared_stimulus_across_subjects == True`, `P01`–`P05` must warn that stimulus identity is uncontrolled unless `P09` (`DoubleDisjoint`) is feasible.
4. **No Subject IDs**: If `has_subject_ids == False`, `P01`–`P05` and `P09` are ineligible; subject-generalization claims are **prohibited**.
5. **Single Subject, Multiple Sessions**: Routes to `P06` (`SessionDisjoint`) with `WITHIN_SUBJECT_SESSION` claim.
6. **Two Groups Only (`n_groups == 2`)**: Cannot emit a strong generalization headline; `PermittedClaim.warnings` must flag low group count.
7. **Deterministic Ranking**: When auto-selecting, rank eligible protocols deterministically: `P09 > P01 > P04 > P03 > P02 > P05 > P08 > P06 > P07 > P10`.
8. **Claim Constraint**: `PermittedClaim.allowed_axes` MUST be a subset of `SplitPlan.enforced_disjoint_keys`.

---

## 3. Group Resolver & Nesting Validation

`emolab.splits.resolver`:
- Verifies that every `trial_id` maps to at most one `recording_id`, `session_id`, and `subject_id` (unless explicitly multi-label/cross-classified).
- Validates that `train_indices ∩ test_indices == ∅` and `group(train) ∩ group(test) == ∅` for every key in `enforced_disjoint_keys`.
- Wraps `foundation.datasets.splits.patient_disjoint_split` and `foundation.datasets.v1_splits.loso_folds` for subject-level partitioning.
