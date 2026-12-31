# Excluded Components

The following components from `D:\Neurovision\neurovision_ai` were **intentionally excluded**:

1. `serve_local.py` — Returns variance-derived sigmoid heuristic on `/api/v1/predict`, lacks authentication, and `_extract_eeg_label` drops modern 10-20 channel names (`T7`, `T8`, `P7`, `P8`).
2. `neurovision_localization.py` — Aggregates 32 per-channel features via `{mean, std, max}` across channels, destroying spatial/hemispheric asymmetry.
3. `scripts/train_chbmit.py` — Contains silent fallback to `_stratified_` window-level splitting when `< 3` patients are present (data leakage).
4. `backend/application_platform/` — Unimportable due to `IndentationError` at `service.py:281`.
5. `backend/clinical_cases/`, `backend/clinical_review/`, `backend/clinical_findings/`, `backend/persistence_platform/` — Seizure/clinical workflow & PostgreSQL persistence infrastructure not needed for NeuroHack.
6. `frontend/` — React/Express BFF targeting broken port `8000` backend.
7. `chbmit_model.json`, `data/chbmit_model.json`, `*.joblib` — Seizure-trained model weights.
8. `scripts/train_phase5b_temporal_xgboost_v2.py`, `old_train_chbmit.py` — Unparseable (`SyntaxError`).
