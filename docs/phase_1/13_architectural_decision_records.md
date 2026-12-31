# 13 — Architectural Decision Records (ADRs)

- **ADR-01 (Modular Monolith):** Selected `emolab/` + immutable `foundation/` over microservices/multi-repo. Rationale: single-process CPU reproducibility, offline competition portability, zero network overhead.
- **ADR-02 (Preserve `foundation/` via `_compat.py` + `.pth`):** Selected non-invasive `sys.modules` shim over editing vendored `foundation/` files. Rationale: preserves SHA-256 provenance of all 41 transferred files.
- **ADR-03 (Three-Representation `EEGDataset` with `FieldState`):** Selected unified `EEGDataset` (`continuous_eeg`, `epoched_eeg`, `pre_extracted_features`) with explicit `Field[T]` states over separate incompatible schemas. Rationale: prevents silent metadata fabrication and blocks raw filtering on pre-extracted features.
- **ADR-04 (Adaptive `P01`–`P10` Evaluation):** Selected `DatasetProfile`-driven protocol selection over hardcoded LOSO. Rationale: datasets without `subject_id` or with `<3` subjects must not crash or make invalid generalization claims.
- **ADR-05 (Single Training Choke Point `emolab/models/pipeline.py`):** Selected `FoldContext.guard_fit()` + `FitLedger` over ad-hoc model `.fit()` calls. Rationale: enforces `L01`–`L16` leakage checks uniformly.
- **ADR-06 (Optional Dependency Isolation):** Selected `importlib.util.find_spec` gating for `pyriemann`, `xgboost`, `lightgbm`, `PyWavelets`, `antropy`, `torch` over mandatory installs. Rationale: keeps core `L0`–`L5` functional offline.
