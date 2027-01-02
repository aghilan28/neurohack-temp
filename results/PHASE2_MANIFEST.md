# Phase 2 — Full FACED (123 Subjects) Experiment Manifest

- **Config:** `configs/faced_full_binary.yaml`
- **Dataset:** `D:\EEG_DATASETS\FACED_FULL` (`nm000112`, `v1.1.4`, `expected_subjects: 123`)
- **Preserved Phase 1 Winner (`w2_faced_expC_meanfeat_8s_no_std`):**
  - Features: `moments`, `window_sec: 8.0`, `overlap: 0.0`
  - Normalization: `subject_normalization.mode: robust` (within-subject, zero cross-subject leakage)
  - Aggregation: `aggregation_mode: mean_feature`, `aggregation_reducer: mean`
  - Model: `L1_LOGREG` (`C: 0.1`, `max_iter: 2000`, `tol: 0.001`)
  - Protocol: `P09` double-disjoint (dynamically derived `123 × 24 = 2,952` evaluation cells)
- **Memory & Parallelism:** Bounded per-subject streaming (`workers: 2` default) releases continuous EEG arrays immediately after windowing and collapses per-subject trials (`~24 KB` per subject) before concatenation.
- **Split-Independent Cache:** `.cache/emolab` stores atomic SHA-256-verified per-subject `windowed_prep` and `tabular_features` (never cross-subject or fold-dependent).
- **Checkpointing:** `runs/<run_id>/checkpoints/` validates `(dataset_fingerprint, config_fingerprint, model_id, protocol_id, pipeline_version)` before resuming interrupted runs.
