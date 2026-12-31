# Known Limitations

1. **Real Emotion-Labelled EEG Validation (BLOCKED):** No external emotion-labelled EEG dataset (e.g., DEAP, DREAMER, AMIGOS, SEED, or competition dataset) is included in this repository. Synthetic fixtures and deterministic container fixtures (`tests/fixtures/eeg/`) validate infrastructure only and must **not** be interpreted as emotion-classification performance. See `docs/SCIENTIFIC_VALIDATION_REPORT.md`.
2. **Optional Deep Learning & XGBoost Backends:** `torch` and `xgboost` are optional dependencies not installed in the default core `.venv`; `L7_EEGNET`, `L7_SHALLOW_CONVNET`, `L7_DEEP_CONVNET`, and `L5_XGB` are registered with `available=False` and gated cleanly until installed. `L7_TSCEPTION` remains deferred.
3. **Artifact Serialization Format:** Model artifacts (v2) use `joblib` for scikit-learn/Riemannian/PyTorch bundles and are denied by default (`trusted_local=False`). Run-generated models write a `.sha256` sidecar for run-local integrity checking; externally supplied artifacts require an independently trusted `--trusted-sha256` digest.
4. **Coverage Tooling in Core `.venv`:** `pytest-cov` / `coverage` is not installed in the offline `.venv`; CI enforces `--cov=emolab`, while local coverage in `.venv` is measured via Python's stdlib `trace` module.
5. **Unused `configuration/` Skeleton:** `configuration/pyproject.toml` is an unused FastAPI/SQLAlchemy skeleton and is not part of the `emolab` runtime.
6. **Licensing:** No `LICENSE` file is included pending explicit project-owner licensing confirmation.
