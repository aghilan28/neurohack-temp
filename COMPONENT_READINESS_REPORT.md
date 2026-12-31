# Component Readiness Report

| Component | Transfer Completeness | NeuroHack Readiness | Runtime Status | Pending Work |
|---|---:|---:|---|---|
| **Signal filtering** (`filters.py`) | **100%** (all files + models + version copied, SHA-256 verified) | **85%** | **Verified** (imports & runs in `D:\NEUROHACK` without source repo) | Validate against NeuroHack dataset `sfreq` and montage |
| **Preprocessing** (`pipeline.py`) | **100%** (pipeline + artifacts + loader + models copied, SHA-256 verified) | **80%** | **Verified** (imports cleanly in `D:\NEUROHACK`) | Configure `powerline_hz` (50 vs 60 Hz) per onsite dataset |
| **EEG ingestion** (`eeg_ingestion/`) | **100%** (formats + reader + models + fixtures copied, SHA-256 verified) | **60%** | **Verified** (imports cleanly; EDF/BDF/FIF/SET verified) | Add `.mat`/`.npy`/`.npz`/`.csv`/`.dat` loaders in Phase 3 |
| **Dataset splitting** (`splits.py`) | **75%** (files copied & hashed, but `splits.py` expects `..models` & `ml.provenance`) | **65%** | **Partial** (`ModuleNotFoundError` in `D:\NEUROHACK` without path shim) | Adjust relative import path + add LOSO / `GroupKFold` / trial-aware CV |
| **Evaluation metrics** (`metrics.py`) | **100%** (copied, SHA-256 verified) | **90%** | **Verified** (imports & runs cleanly in `D:\NEUROHACK`) | None for core metrics; wire into Phase 3 CV loop |
| **ML provenance** (`provenance.py`) | **100%** (copied, SHA-256 verified) | **90%** | **Verified** (imports cleanly in `D:\NEUROHACK`) | Wire into Phase 3 experiment runner |
