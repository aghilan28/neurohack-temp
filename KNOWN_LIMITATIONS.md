# Known Limitations

1. **Real Emotion-Labelled EEG Validation (BLOCKED):** No external emotion-labelled EEG dataset (e.g., DEAP, DREAMER, AMIGOS, SEED, or competition dataset) is included in this repository. Synthetic fixtures and deterministic container fixtures (`tests/fixtures/eeg/`) validate infrastructure only and must **not** be interpreted as emotion-classification performance.
2. **Optional Deep Learning & XGBoost Backends:** `torch` and `xgboost` are optional dependencies not installed in the default core `.venv`; `L7_EEGNET`, `L7_SHALLOW_CONVNET`, `L7_DEEP_CONVNET`, and `L5_XGB` are registered with `available=False` and gated cleanly until installed. `L7_TSCEPTION` remains deferred.
3. **Artifact Serialization Format:** Model artifacts (v2) use `joblib` for scikit-learn/Riemannian/PyTorch bundles and are classified as **trusted-local only**. Externally supplied artifacts require an independently trusted `--trusted-sha256` digest; sidecar checksums alone are not a security boundary.
4. **Legacy Pre-Transfer Tests:** Directories `tests/eeg_ingestion/`, `tests/evaluation/`, and `tests/preprocessing/` are archived pre-transfer tests outside `pyproject.toml` `testpaths` (`tests/unit`, `tests/integration`, `tests/adversarial`).
5. **Unused `configuration/` Skeleton:** `configuration/pyproject.toml` is an unused FastAPI/SQLAlchemy skeleton and is not part of the `emolab` runtime.
6. **Licensing:** No `LICENSE` file is included pending explicit project-owner licensing confirmation.
