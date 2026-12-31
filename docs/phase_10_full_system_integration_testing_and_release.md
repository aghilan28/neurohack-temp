# Phase 10 — Full-System Integration, Testing & Release (`emolab`)

## 1. Final Integrated Architecture
`NeuroVisionPipeline` (`emolab/pipeline.py`) connects Phases 2–9 into one reproducible, leakage-safe modular monolith beside the immutable `foundation/` package:
`Config (emolab.config) → IngestionService (emolab.ingest) → PreprocessingEngine (emolab.prep) → FeatureEngine (emolab.features) → AdaptiveSplitSelector & FoldContext (emolab.splits) → Eligibility & FoldTrainingPipeline (emolab.models) → EvaluationEngine, InterpretationEngine, ReportGenerator & PredictionExporter (emolab.eval, emolab.interpret, emolab.report)`.

## 2. Three Supported Representation Workflows
- **Continuous EEG:** Ingest (`EDF`/`EDF+`/`BDF`/`BDF+`/`FIF`/`SET` or declared arrays) → `PreprocessingEngine` + `WindowingEngine` (preserving parent identities) → `FeatureEngine` (tabular or covariance) → `AdaptiveSplitSelector` → Classical/Riemannian training → Reports.
- **Epoched EEG:** Ingest (`NPZ`/`MAT`/`HDF5`) → per-epoch preprocessing & QC → `FeatureEngine` (tabular, covariance, or tensor) → `AdaptiveSplitSelector` → Eligible models → Reports.
- **Pre-Extracted Features:** Ingest (`CSV`/`TSV`) → feature-level QC (raw filters skipped) → `AdaptiveSplitSelector` → Classical models (`L0`–`L3`) → Reports & Prediction Export.

## 3. CLI Usage (`python -m emolab <command>`)
- `inspect <dataset-path>` — Profile dataset without tracking/training.
- `validate <config-path>` — Validate config and dataset mapping readiness.
- `run <config-path> [--run-id <id>]` — Execute full end-to-end pipeline into immutable `runs/<run_id>/`.
- `report <run-directory>` — Regenerate JSON/CSV/Markdown reports from saved `evaluation_bundle.json`.
- `predict <model-path> <dataset-path> [--out <csv>]` — Label-free inference from persisted `.joblib` bundle.
- `evaluate`, `compare`, `export-predictions` — Statistical evaluation, compatible model comparison, and prediction export.

## 4. Offline Environment & Known Limitations
- Core environment runs offline using `D:\NEUROHACK\.venv` and `wheelhouse/` (`42` wheels).
- Optional `torch` and `xgboost` are not installed in `.venv`; `L7_*` DL models and `L5_XGB` are accurately reported as `unavailable_dependency` (`L7_TSCEPTION` is `deferred`).
