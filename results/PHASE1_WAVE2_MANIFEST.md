# Phase 1 — Wave 2 Experiment Manifest & Comparison Framework

All 11 configurations target `D:\EEG_DATASETS\FACED` (`faced_nm000112_25subj`, 25 subjects × 24 stimuli = 600 P09 folds for binary; 25 subjects × 28 stimuli for 3-class), `adapter_id: container_eeg`, `target_field: binary_label`, `model: L1_LOGREG (C=0.1)`, `seed: 42`.

## Recommended Execution Order

### 1. ExpC — Trial Aggregation (4 configs)
| Order | Exp ID | Config File | Independent Variable | Controlled Baseline | Run ID |
|---:|---|---|---|---|---|
| 1 | `expC_meanfeat_4s` | `configs/wave2/faced_expC_meanfeat_4s.yaml` | `window_sec: 4.0` | `moments`, `robust`, `mean_feature` (`mean_stats`), `P09` | `w2_faced_expC_meanfeat_4s` |
| 2 | `expC_meanproba_8s` | `configs/wave2/faced_expC_meanproba_8s.yaml` | `aggregation_mode: mean_proba` | `moments`, `robust`, `window_sec: 8.0`, `P09` | `w2_faced_expC_meanproba_8s` |
| 3 | `expC_vote_8s` | `configs/wave2/faced_expC_vote_8s.yaml` | `aggregation_mode: vote` | `moments`, `robust`, `window_sec: 8.0`, `P09` | `w2_faced_expC_vote_8s` |
| 4 | `expC_meanfeat_8s_no_std` | `configs/wave2/faced_expC_meanfeat_8s_no_std.yaml` | `aggregation_reducer: mean` | `moments`, `robust`, `window_sec: 8.0`, `P09` | `w2_faced_expC_meanfeat_8s_no_std` |

### 2. ExpE — Preprocessing & Normalization (5 configs)
| Order | Exp ID | Config File | Independent Variable | Controlled Baseline | Run ID |
|---:|---|---|---|---|---|
| 5 | `expE_qc_exclude` | `configs/wave2/faced_expE_qc_exclude.yaml` | `qc.exclusion_policy: exclude` | `moments`, `robust`, `mean_feature`, `P09` | `w2_faced_expE_qc_exclude` |
| 6 | `expE_band_align` | `configs/wave2/faced_expE_band_align.yaml` | `enforce_band_filter_alignment: true` + `gamma: [30, 39]` | `[rbp, spec_ent, hjorth, moments]`, `robust`, `P09` | `w2_faced_expE_band_align` |
| 7 | `expE_causal_norm` | `configs/wave2/faced_expE_causal_norm.yaml` | `subject_normalization.mode: causal` | `moments`, `mean_feature`, `P09` | `w2_faced_expE_causal_norm` |
| 8 | `expE_no_norm` | `configs/wave2/faced_expE_no_norm.yaml` | `subject_normalization.mode: none` | `moments`, `mean_feature`, `P09` | `w2_faced_expE_no_norm` |
| 9 | `expE_zscore` | `configs/wave2/faced_expE_zscore.yaml` | `subject_normalization.mode: zscore` | `moments`, `mean_feature`, `P09` | `w2_faced_expE_zscore` |

### 3. ExpA — Combined Feature Families (1 config)
| Order | Exp ID | Config File | Independent Variable | Controlled Baseline | Run ID |
|---:|---|---|---|---|---|
| 10 | `expA_moments_ratios` | `configs/wave2/faced_expA_moments_ratios.yaml` | `families: [moments, ratios]` | `robust`, `mean_feature`, `P09` | `w2_faced_expA_moments_ratios` |

### 4. ExpF — Three-Class Classification (1 config, evaluated separately from binary)
| Order | Exp ID | Config File | Independent Variable | Controlled Baseline | Run ID |
|---:|---|---|---|---|---|
| 11 | `expF_3class` | `configs/wave2/faced_expF_3class.yaml` | 3-class (`negative`, `neutral`, `positive`) | `moments`, `robust`, `mean_feature`, `P09` | `w2_faced_expF_3class` |

## Expected Output Artifacts per Run (`runs/<run_id>/`)
- `evaluation_report.json` (headline BAcc, subject-macro BAcc, per-class recall, macro-F1, confusion matrix, AUROC, bootstrap CI, `claim_level`, `stimulus_confounded`, `n_windows_excluded`, `aggregation_dropped_trials`)
- `evaluation_report.md`
- `predictions/oof_predictions.csv` (now includes `y_true`)
- `splits/split_manifest.json`
- `preprocessing/qc_report.json` (includes `qc_exclusion_summary` when windows are excluded)
- `manifest.json`

## Comparison Table Template (Binary Tasks — Do Not Rank 3-Class Together)
| Run ID | Pooled Trial BAcc | Subject-Macro BAcc | Per-Class Recall | Macro-F1 | AUROC | Confusion Matrix | Subjects | Trials | Windows Excluded | Runtime (s) |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| `w2_faced_expA_moments_only` (ref) | 0.6033 | 0.6033 | neg=0.5933, pos=0.6133 | — | — | `[[178,122],[116,184]]` | 25 | 600 | 0 | — |
| `w2_faced_expC_meanfeat_4s` | | | | | | | | | | |
| `w2_faced_expC_meanproba_8s` | | | | | | | | | | |
| `w2_faced_expC_vote_8s` | | | | | | | | | | |
| `w2_faced_expC_meanfeat_8s_no_std` | | | | | | | | | | |
| `w2_faced_expE_qc_exclude` | | | | | | | | | | |
| `w2_faced_expE_band_align` | | | | | | | | | | |
| `w2_faced_expE_causal_norm` | | | | | | | | | | |
| `w2_faced_expE_no_norm` | | | | | | | | | | |
| `w2_faced_expE_zscore` | | | | | | | | | | |
| `w2_faced_expA_moments_ratios` | | | | | | | | | | |

## Three-Class Table (Evaluated Separately)
| Run ID | Pooled Trial BAcc | Subject-Macro BAcc | Per-Class Recall (neg/neu/pos) | Macro-F1 | Confusion Matrix (3×3) | Subjects | Trials | Windows Excluded | Runtime (s) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `w2_faced_expF_3class` | | | | | | | | | |
