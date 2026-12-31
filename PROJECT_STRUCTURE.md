# Project Structure (`D:\NEUROHACK`)

```text
D:\NEUROHACK
├── foundation/             # Vendored, immutable NeuroVision verified primitives
│   ├── datasets/           # Patient-disjoint splitters & catalog models
│   ├── eeg_ingestion/      # MNE-backed EDF/EDF+/BDF/BDF+/FIF/SET reader & format sniffer
│   ├── evaluation/         # Deterministic confusion matrix, metrics, OvR AUROC
│   ├── provenance/         # Deterministic SHA-256 & canonical JSON helpers
│   └── signal_processing/  # FilteringEngine, ProcessingPipeline, artifact removal
├── emolab/                 # NeuroHack 2027 EEG emotion-classification modular monolith
│   ├── _compat.py          # Non-invasive sys.modules shim for foundation imports
│   ├── config/             # ProjectSettings (Pydantic) and console logging
│   ├── ingest/             # Readers (Phase 5+) & foundation adapters
│   │   ├── readers/        # Dataset-specific readers (.mat, .npy, .npz, .csv, .dat)
│   │   └── adapters/       # Canonical schema adapters
│   ├── prep/               # Preprocessing wrappers over foundation.signal_processing
│   ├── features/           # Per-channel & hemispheric-asymmetry feature extractors
│   ├── splits/             # Subject/session/trial-disjoint CV wrappers
│   ├── models/             # Emotion classification models
│   ├── eval/               # Evaluation orchestration over foundation.evaluation
│   ├── interpret/          # Feature importance & interpretability
│   ├── tracking/           # Experiment lineage & provenance wrappers
│   └── report/             # Competition reporting & artifact export
├── tests/                  # Pytest suite (unit, integration, adversarial, fixtures)
│   ├── conftest.py         # Deterministic synthetic EEG & metadata fixtures
│   ├── unit/               # Component-level foundation & config tests
│   ├── integration/        # End-to-end foundation pipeline smoke tests
│   ├── adversarial/        # Leakage, NaN/Inf, Nyquist, invalid prediction tests
│   └── fixtures/eeg/       # Deterministic binary EEG fixtures
├── scripts/                # Setup, verification, and diagnostic entry points
│   ├── setup_environment.ps1
│   ├── verify_environment.ps1
│   └── diagnose.py
├── docs/                   # Additional architecture/experiment docs
├── runs/                   # Git-ignored experiment outputs & setup reports
├── wheelhouse/             # Offline Windows cp311 wheels for core + dev dependencies
├── .venv/                  # Isolated Python 3.11.9 virtual environment (git-ignored)
├── pyproject.toml          # Build, pytest, and ruff configuration
├── requirements-core.txt   # Pinned core runtime dependencies
├── requirements-dev.txt    # Pinned development/test dependencies
├── requirements-optional.txt # Pinned optional scientific/model dependencies
└── requirements-lock.txt   # Exact pip freeze lockfile
```
