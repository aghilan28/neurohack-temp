# NeuroVision (`emolab`) — EEG Emotion Classification Platform

**Version:** `0.2.0rc3` · **Competition:** NeuroHack 2027 (BioGen Track, Shaastra 2027, IIT Madras)

NeuroVision (`emolab`) is a CPU-capable, leakage-governed Python modular monolith for EEG emotion classification supporting **Continuous EEG**, **Epoched EEG**, and **Pre-extracted Features**.

---

## 1. Architecture

- `emolab/contracts/` — Canonical `EEGDataset`, `Field[T]` (`KNOWN`/`DECLARED`/`MISSING`/`NOT_APPLICABLE`), `SampleRef`, `LabelSpec`, `PreprocessingState`, `ProvenanceRecord`.
- `emolab/config/` — Strict Pydantic v2 configuration (`EmolabConfig`, `extra="forbid"`), YAML loader, secret-safe serialization.
- `emolab/tracking/` — Versioned content-derived `compute_dataset_fingerprint` (`dsfp_v1`, 64-char SHA-256, ~4 MB chunked streaming), `config_fingerprint`, `short_id` (16-char display IDs).
- `emolab/ingest/` — Format-sniffing readers (`EDF/EDF+/BDF/BDF+/FIF/SET` via lazy MNE, `NPY/NPZ`, `MAT v5/v7.3`, `HDF5`, `CSV`), semantic adapters, sidecar/annotation label extraction, and schema-checked directory aggregation.
- `emolab/prep/` — Unit conversion, zero-phase Butterworth/notch filtering with exact SciPy padding guards, CAR referencing, resampling, per-epoch flat-channel QC (`QC_FLAT_EPOCH_CHANNELS`), and label/identity-preserving `WindowingEngine`.
- `emolab/features/` — Deterministic time-domain (`hjorth`, `moments`), frequency-domain (`rbp`, `de`, `spec_ent`, `ratios`), scale-aware strict SPD covariance (`CovarianceExtractor`), and DL tensor preparation.
- `emolab/splits/` — Adaptive protocol selector (`P01`–`P10`), true rectangular `P09` Double-Disjoint (excluded from auto-selection), `P02` `group_id`/`group_key`, `FoldContext.guard_fit()`, `FitLedger`, nested inner-fold leakage checks, and claim governance.
- `emolab/models/` — Classical (`L0_MAJORITY`, `L1_LOGREG`, `L2_LDA`, `L3_SVM`), internal NumPy/SciPy Riemannian (`L6_MDM`, `L6_TS`), optional PyTorch DL (`L7_EEGNET`, `L7_SHALLOW_CONVNET`, `L7_DEEP_CONVNET` via `PyTorchTrainer`), Artifact v2 (`2.0.0`), and trusted-local/SHA-256 artifact security policy.
- `emolab/eval/`, `emolab/interpret/`, `emolab/report/`, `emolab/cli/`, `emolab/pipeline.py` — Repeated-split-aware evaluation, group bootstrap CIs, permutation tests, linear feature importance, JSON/CSV/Markdown reports, and CLI.

> **Note on `foundation/`:** `foundation/` contains preserved vendored infrastructure used by `emolab`.

---

## 2. Installation

```powershell
# Core installation (CSV, NPY/NPZ, MAT/HDF5, classical & Riemannian models)
pip install -e .

# With EEG container support (EDF, BDF, FIF, SET via MNE)
pip install -e ".[eeg]"

# With optional PyTorch deep-learning or XGBoost backends
pip install -e ".[eeg,dl,xgb]"

# Development & test tools
pip install -e ".[eeg,dev]"
```

For exact Windows Python 3.11 pinned dependencies, see `requirements-core.txt`, `requirements-dev.txt`, and `requirements-lock.txt`.

---

## 3. Executable Quickstarts

Required CSV columns for `examples/minimal_csv.yaml` (`examples/sample_features.csv`):
- `subject` (mapped via `metadata.subject_field`)
- `f1`, `f2`, `f3` (mapped via `metadata.feature_columns`)
- `label` (`0` / `1`, mapped via `labels.target_field`)

```powershell
# 1. Inspect the example CSV dataset
.\.venv\Scripts\python.exe -m emolab inspect examples\sample_features.csv

# 2. Validate the example configuration against the dataset
.\.venv\Scripts\python.exe -m emolab validate examples\minimal_csv.yaml

# 3. Run training & evaluation (writes runs/demo_run/ with model + .sha256 sidecar)
.\.venv\Scripts\python.exe -m emolab run examples\minimal_csv.yaml --run-id demo_run

# 4. Predict with the run-generated Artifact v2 model (explicitly anchored via run manifest + .sha256 sidecar)
.\.venv\Scripts\python.exe -m emolab predict runs\demo_run\models\L1_LOGREG.joblib examples\sample_features.csv --config examples\minimal_csv.yaml --trust-run-sidecar --out runs\demo_run\preds.csv
```

**POSIX (`bash` / macOS / Linux):**
```bash
./.venv/bin/python -m emolab inspect examples/sample_features.csv
./.venv/bin/python -m emolab validate examples/minimal_csv.yaml
./.venv/bin/python -m emolab run examples/minimal_csv.yaml --run-id demo_run
./.venv/bin/python -m emolab predict runs/demo_run/models/L1_LOGREG.joblib examples/sample_features.csv --config examples/minimal_csv.yaml --trust-run-sidecar --out runs/demo_run/preds.csv
```

---

## 4. Dataset Adaptability & Profile Onboarding

For unfamiliar EEG datasets, NeuroVision provides a 5-stage profile-governed adaptability workflow (`emolab.ingest.AdaptabilityPipeline`) feeding into `EEGDataset`:

```powershell
# 1. Run full structural inspection and generate a reviewable draft YAML profile
.\.venv\Scripts\python.exe -m emolab inspect path\to\dataset --full --draft-profile draft_profile.yaml

# 2. Review & confirm draft_profile.yaml (set draft: false and confirmed_by_user: true), then validate
.\.venv\Scripts\python.exe -m emolab validate path\to\config.yaml --profile draft_profile.yaml

# 3. Run the intelligence engine using the confirmed profile
.\.venv\Scripts\python.exe -m emolab run path\to\config.yaml --profile draft_profile.yaml --run-id adapt_run
```

**Validation Levels:** `L1` (file compatibility), `L2` (structural interpretation), `L3` (ingestion correctness), `L4` (processing compatibility), `L5` (model compatibility), `L6` (scientific evaluation).

---

## 5. Security & Known Limitations

- **Artifact Deserialization:** Joblib/pickle deserialization is **denied by default** (`trusted_local=False`). Run-generated models include a `<model_path>.sha256` sidecar, which is only accepted when explicitly requested via `--trust-run-sidecar` and verified against the run's `manifest.json`. External artifacts require `--trusted-sha256 <sha256>` (or explicit `--allow-untrusted-artifact`).
- **Known Limitations:** See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for current optional-dependency, real-EEG dataset validation, and platform status.
