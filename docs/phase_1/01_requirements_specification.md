# 01 — System Requirements Specification (NeuroVision / `emolab`)

## 1. Functional Requirements (FR)

| ID | Category | Requirement | Priority | Target Phase |
|---|---|---|---|---|
| `FR-01` | Discovery & Inspection | Inspect unknown dataset directories, inventory files, detect formats, and emit `DatasetProfile` + starter `schema_hints.yaml` without training. | P0 | Phase 3 |
| `FR-02` | Format Detection | Detect `EDF`, `EDF+`, `BDF`, `BDF+`, `FIF`, `SET` via foundation magic-byte sniffing and disambiguate `.mat` vs `.set`, `.npz`/`.npy`, `.csv`. | P0 | Phase 3 |
| `FR-03` | Ingestion & Adaptation | Separate raw container reading (`RawPayload`) from semantic mapping (`EEGDataset`) via extensible reader and adapter registries. | P0 | Phase 3 |
| `FR-04` | Three Representations | Support `continuous_eeg`, `epoched_eeg`, and `pre_extracted_features` natively in `EEGDataset`. | P0 | Phase 2 |
| `FR-05` | Metadata & Labels | Preserve original IDs (`subject_id`, `session_id`, `trial_id`, `stimulus_id`, `window_id`) and `LabelSpec` with explicit `FieldState` certainty. | P0 | Phase 2 |
| `FR-06` | Validation Gates | Block training on `UNKNOWN` labels, `UNKNOWN` `sfreq` (for raw/epoched EEG), or `< 2` classes. | P0 | Phase 2–3 |
| `FR-07` | Conditional Preprocessing | Apply Nyquist-validated bandpass, powerline notch, non-finite interpolation, optional re-referencing, and QC only to raw/epoched EEG; never to pre-extracted features. | P0 | Phase 4 |
| `FR-08` | Parent-Aware Windowing | Segment continuous EEG into windows while preserving parent `trial_id`/`recording_id` so windows never split across train/test. | P0 | Phase 4 |
| `FR-09` | Feature Extraction | Extract channel-preserving time, frequency, band-power, differential entropy, Hjorth, and optional asymmetry/wavelet/covariance features. | P0 | Phase 5 |
| `FR-10` | Adaptive Evaluation | Select evaluation protocol (`P01`–`P10`) from `DatasetProfile` and competition mandates; never hardcode LOSO. | P0 | Phase 6 |
| `FR-11` | Leakage Prevention | Enforce 16 leakage checks (`L01`–`L16`), `SplitBoundary`, `FoldContext.guard_fit()`, and single training choke point (`emolab/models/pipeline.py`). | P0 | Phase 6 |
| `FR-12` | Classical & Riemannian ML | Support `L0`–`L5` core models (`scikit-learn`) and conditional `L6` Riemannian (`pyriemann`). | P0 | Phase 7 |
| `FR-13` | Deep Learning & Selection | Support conditional `L7` (`EEGNet`, `ShallowConvNet`, `DeepConvNet`, `TSception`) when `torch` is available, plus adaptive model selection. | P1 | Phase 8 |
| `FR-14` | Statistical Evaluation | Compute balanced accuracy, macro-F1, MCC, kappa, confusion matrix, OvR AUROC (where valid), parent-unit bootstrap CIs, and permutation tests. | P0 | Phase 9 |
| `FR-15` | Interpretation | Distinguish predictive importance from statistical association, physiological plausibility, and causal evidence; flag EMG/ocular risks. | P1 | Phase 9 |
| `FR-16` | Tracking & Reporting | Persist immutable `runs/<run_id>/` manifests, provenance, predictions, figures, and competition submission exports. | P0 | Phase 9 |
| `FR-17` | CLI | Provide `emolab inspect`, `validate`, `run`, `report`, and `predict`. | P0 | Phase 10 |

## 2. Non-Functional Requirements (NFR)
- **Reproducibility (`NFR-01`):** Deterministic seeds, canonical JSON/SHA-256 provenance, pinned `requirements-lock.txt`, immutable `run_id` directories.
- **Offline Operation (`NFR-02`):** Core classical/Riemannian workflows installable from `wheelhouse/` (`42` wheels) with zero runtime internet calls.
- **Modularity (`NFR-03`):** Acyclic modular monolith (`emolab/` + immutable `foundation/`).
- **Optional Dependency Isolation (`NFR-04`):** Missing `torch`, `pyriemann`, `xgboost`, `lightgbm`, `PyWavelets`, `antropy` must never block core `L0`–`L5` workflows.
- **Performance & Resource Management (`NFR-05`):** CPU-capable default; bounded inner-CV search (`max_train_seconds`, `max_trials`); lazy/windowed loading where needed.
- **Security & Privacy (`NFR-06`):** No `allow_pickle=True` on untrusted `.npz`/`.npy`; no credential logging; de-identified subject handles.

## 3. Scientific & Methodological Requirements (SMR)
- **SMR-01 (Sampling & Nyquist):** All filters must satisfy `0 < low < high < sfreq / 2.0`.
- **SMR-02 (No Cross-Channel Collapse):** Preserve channel identity; never aggregate features across channels before modeling.
- **SMR-03 (Group Independence):** `PermittedClaim.allowed_axes` must be a subset of `SplitPlan.enforced_disjoint_keys`.
- **SMR-04 (No Global Leakage):** Scaling, imputation, feature selection, PCA, covariance reference, resampling, and tuning must be strictly fold-local.
- **SMR-05 (Honest Uncertainty):** Never fabricate AUROC on single-class folds or CIs when `n_subjects < 5`.

## 4. Competition Adaptability
Unknown competition details (dataset path, format, `label_map`, `channel_map`, `sfreq_hz`, `units`, `powerline_hz`, mandated protocol/metric, submission format) are represented as explicit `FieldState.UNKNOWN` / `DECLARED` configuration entries with startup validation gates.
