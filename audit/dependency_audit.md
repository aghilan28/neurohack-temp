# Dependency Audit

- **Required External Packages**: `numpy==1.26.4`, `scipy==1.17.1`, `mne==1.12.1` (for `eeg_ingestion`), `pytest==9.0.3` (dev/test).
- **Unresolved Internal Import Paths**:
  - `foundation/datasets/splits.py` imports `..models.domain` and `ml.provenance` (expects original `backend/model_foundation/datasets/` + `ml/` layout).
  - `foundation/datasets/v1_splits.py` imports `.catalog` and `._provenance` (expects original `datasets/` layout).
- **Resolution**: Files were copied verbatim per Section 8 rules; Phase 3 will wire these imports cleanly without modifying `D:\Neurovision\neurovision_ai`.
