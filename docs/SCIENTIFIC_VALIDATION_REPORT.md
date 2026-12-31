# NeuroVision (`emolab`) — Scientific Validation Report

**Status:** `BLOCKED — REAL EMOTION-LABELLED EEG DATA UNAVAILABLE`

---

## 1. Dataset Availability & Provenance Audit

- **Checked Locations:** `D:\NEUROHACK` repository tree, `tests/fixtures/eeg/`.
- **Available Real EEG Files:** Only synthetic-free minimal container fixtures (`valid.edf`, `valid_edf_plus.edf`, `valid.bdf`, `valid_bdf_plus.bdf`, `valid_raw.fif`, `valid.set`) exist for **format/reader/pipeline infrastructure verification only**.
- **Emotion-Labelled Datasets (DEAP, DREAMER, AMIGOS, SEED, Competition Data):** **Not present** in the repository, and no external downloads/credentials are permitted in this offline audit/build environment.

> [!WARNING]
> Synthetic EEG fixtures and container format fixtures validate software mechanics only. They **must not** be presented as human EEG emotion-classification performance.

---

## 2. Reproducible Scientific Validation Procedure (Ready to Execute Upon Dataset Intake)

Once an emotion-labelled EEG dataset (e.g., DEAP, DREAMER, SEED, or competition dataset) is placed locally with verified subject, session, and stimulus metadata:

1. **Inspect Dataset Structure:**
   ```powershell
   .\.venv\Scripts\python.exe -m emolab inspect <dataset_path>
   ```
2. **Primary Evaluation Protocol (`P01` LOSO):**
   - Use `evaluation.protocol_id: P01` (Leave-One-Subject-Out) with `signal.powerline_hz: 50.0` (or `60.0` for North American datasets).
   - Compare `L1_LOGREG`, `L6_TS`, and (when `torch` is installed) `L7_EEGNET`.
   - Use `P09` (`DoubleDisjoint`) **only** when `>= 3` subjects and `>= 3` stimuli with verified stimulus disjointness exist.
3. **Run & Report:**
   ```powershell
   .\.venv\Scripts\python.exe -m emolab run <config.yaml> --run-id real_loso_l1
   .\.venv\Scripts\python.exe -m emolab evaluate runs\real_loso_l1 --n-boot 1000 --n-permutations 200
   .\.venv\Scripts\python.exe -m emolab report runs\real_loso_l1 --overwrite
   ```
4. **Required Outputs:** Per-fold metrics (`folds.csv`), aggregate balanced accuracy, macro-F1, group-bootstrap 95% CIs, confusion matrices (`evaluation_report.json`), preprocessing QC (`preprocessing/qc_report.json`), and `dsfp_v1` dataset + config fingerprints.
