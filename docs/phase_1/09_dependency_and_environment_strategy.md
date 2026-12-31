# 09 — Dependency and Environment Strategy

- **Runtime:** Python `3.11.9` (`AMD64`), `.venv` at `D:\NEUROHACK\.venv`.
- **Core Mandatory (Installed & in `wheelhouse/`):** `numpy==1.26.4`, `scipy==1.17.1`, `pandas==2.2.2`, `scikit-learn==1.6.1`, `mne==1.12.1`, `h5py==3.12.1`, `PyYAML==6.0.2`, `pydantic==2.7.4`, `joblib==1.4.2`, `matplotlib==3.11.2`.
- **Dev & Testing (Installed & in `wheelhouse/`):** `pytest==9.0.3`, `ruff==0.9.6`.
- **Optional (Not Installed; Deferred):**
  - Classical ML: `xgboost==2.0.3`, `lightgbm==4.6.0` (Phase 7; fallback: `HistGradientBoostingClassifier`).
  - Riemannian: `pyriemann==0.7` (Phase 7; `L6` disabled if absent).
  - Signal Features: `PyWavelets==1.8.0`, `antropy==0.1.9` (Phase 5; wavelet/antropy features disabled if absent).
  - Deep Learning: `torch` (Phase 8; `L7` disabled if absent).
  - Reporting: `seaborn` (optional; `matplotlib` handles all core plots).
- Missing optional packages are detected via `importlib.util.find_spec` and reported as `SKIPPED_OPTIONAL_UNAVAILABLE`, never blocking core `L0`–`L5` workflows.
