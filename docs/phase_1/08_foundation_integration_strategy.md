# 08 — Foundation Integration Strategy

All six `foundation/` components remain **unmodified** and are integrated via `emolab` wrappers/adapters:

| Foundation Component | Public Interface | Integration Method | Wrapper / Adapter | Known Limitations |
|---|---|---|---|---|
| `FilteringEngine` | `bandpass`, `highpass`, `lowpass`, `notch`, `reference` | **Direct reuse** | `emolab.prep.PreprocessingEngine` | Propagates `NaN`/`Inf` if called directly |
| `ProcessingPipeline` | `run(data, sfreq, ch, artifacts, *, powerline_hz=60.0, band=...)` | **Direct reuse** | `emolab.prep.PreprocessingEngine` | Defaults `powerline_hz=60.0`; `emolab` passes explicit `powerline_hz` |
| `eeg_ingestion` | `detect_format`, `load_eeg`, `ParsedEEG` | **Reuse through adapter** | `emolab.ingest.readers` + `adapters` | EDF/EDF+/BDF/BDF+/FIF/SET only; `.mat` magic collides with `SET` |
| `datasets` (`splits.py`, `v1_splits.py`) | `patient_disjoint_split`, `loso_folds` | **Adaptation** | `emolab.splits.AdaptiveSplitSelector` | Subject-level only; `DataSplit` uses `.train/.val/.test` |
| `evaluation/metrics.py` | `confusion_matrix`, `compute_metrics` | **Direct reuse + Extend** | `emolab.eval.EvaluationEngine` | No CIs, permutation tests, or `PermittedClaim` |
| `provenance/provenance.py` | `canonical_json`, `hash_obj`, `hash_array`, `write_json`, `sha256_of_file` | **Direct reuse** | `emolab.tracking.ProvenanceManager` | `hash_obj` is 16-char hex; `sha256_of_file` is 64-char hex |
| `_compat.py` + `.pth` | `install_foundation_shims()` | **Preserved** | Tested in `test_compat_shim.py` | Required for `foundation.*` imports in `.venv` |

- **Legacy Tests (`tests/{eeg_ingestion,preprocessing,evaluation}/`):** Preserved untouched; excluded from active `testpaths`; valuable cases will be migrated to `emolab` interfaces in Phases 3–9.
- **Git Preservation:** `.git` is absent; user should initialize Git / create a backup snapshot before Phase 2 coding begins.
