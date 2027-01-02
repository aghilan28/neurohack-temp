# NeuroVision Evaluation Report — `w2_faced_expA_moments_only`

- **Model:** `L1_LOGREG` | **Protocol:** `P09`
- **Dataset:** `faced_nm000112_25subj_features` (`8dd2e5f362574656...`)
- **Permitted Claim Level:** `double_disjoint` (Exploratory Only: `False`)
- **Allowed Axes:** `['subject_id', 'stimulus_id']` | **Prohibited:** `[]`

## Aggregate Pooled Metrics
- Headline (trial): `0.603333`
- Trial-level balanced accuracy: `0.603333` (n_trials=600)
- Subject-macro balanced accuracy: `0.603333`
- Stimulus-macro balanced accuracy: `0.603333`
- Window-level balanced accuracy: `N/A — input collapsed to trials`
- Accuracy: `0.603333` | Balanced Accuracy: `0.603333` | Macro-F1: `0.603294`
- Cohen's Kappa: `0.206667` | MCC: `0.206708` | AUROC: `0.630139` | AUPRC: `0.602882`
- Group Bootstrap CI (95%): `0.603333` [0.553333, 0.643417] (supported=True)

## Interpretation (`linear_abs_coefficients` — predictive_importance)
- Causal Claim Permitted: `False`
- Caveat: Predictive importance reflects statistical association in this dataset, NOT causal or physiological proof.
- Caveat: High-frequency EEG features may reflect EMG/muscle contamination; frontal features may reflect ocular artifacts.
