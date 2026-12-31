# Known Limitations

1. **EEG Format Coverage**: `foundation/eeg_ingestion` only supports `EDF`, `EDF+`, `BDF`, `BDF+`, `FIF`, and `EEGLAB SET`. It does **not** support `.npy`, `.npz`, `.csv`, DEAP `.dat`, or generic `.mat` arrays (magic bytes for `.mat` are detected as `SET`).
2. **Dataset Splitting Import Paths**: `foundation/datasets/splits.py` and `v1_splits.py` were copied verbatim without modification; their original imports (`..models.domain`, `ml.provenance`, `.catalog`) require Phase 3 import-path wiring.
3. **Powerline Default**: `ProcessingPipeline.run()` defaults to `powerline_hz=60.0` (North America); European/Asian datasets require `powerline_hz=50.0`.
4. **No Emotion Features or Models**: No emotion-classification features, models, or emotion-labelled datasets are included.
