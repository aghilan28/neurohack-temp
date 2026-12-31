# NEUROHACK Foundation

## 1. Purpose
This repository (`D:\NEUROHACK`) is a clean, isolated engineering foundation extracted from `D:\Neurovision\neurovision_ai` (commit `b3e9be86c88b3107ba7cd255a2880e4dc86c51b6`) following Phase 2B runtime verification.

It contains **only** the verified, reusable engineering infrastructure (signal filtering, preprocessing, EEG file ingestion, dataset splitting, evaluation metrics, and ML provenance) — decoupled from NeuroVision's broken application backend, heuristic prediction endpoints, and seizure-specific assumptions.

## 2. Folder Structure
- `foundation/signal_processing/` — `FilteringEngine`, `ProcessingPipeline`, `ArtifactRemovalEngine`, `ArtifactDetectionEngine`, domain models.
- `foundation/eeg_ingestion/` — MNE-backed `detect_format` and `load_eeg` for `EDF`, `EDF+`, `BDF`, `BDF+`, `FIF`, `EEGLAB SET`.
- `foundation/datasets/` — Deterministic `patient_disjoint_split` implementations.
- `foundation/evaluation/` — Pure-NumPy multi-class `compute_metrics` and `confusion_matrix`.
- `foundation/provenance/` — Deterministic SHA-256 `hash_obj` and file hashing.
- `tests/` — Transferred unit tests and EEG fixtures (`tests/fixtures/eeg/`).
- `configuration/` — Reference `pyproject.toml`.
- `audit/` — Source inventory, transfer verification, dependency audit, and validation logs.

## 3. What Has Not Yet Been Implemented (Phase 3 Scope)
- Emotion-specific dataset loaders (`.mat` v5/v7.3, `.npy`, `.npz`, `.csv`, DEAP `.dat`).
- Per-channel & hemispheric-asymmetry emotion feature extraction.
- Subject-disjoint LOSO / `GroupKFold` / trial-aware evaluation wrappers.
- Emotion classification models and reporting CLI.
