# Phase 8 — Deep Learning & Adaptive Model Selection (`emolab.models`)

## 1. PyTorch Dependency Status
- `torch` is **not** installed in `D:\NEUROHACK\.venv` (`requirements-optional.txt` excludes `torch` from core due to size and Windows `MAX_PATH`).
- `TORCH_AVAILABLE = False` in `.venv`. `L7_EEGNET`, `L7_SHALLOW_CONVNET`, and `L7_DEEP_CONVNET` are implemented behind `if TORCH_AVAILABLE:` and registered with `available=TORCH_AVAILABLE` (`ModelUnavailableError` if instantiated without `torch`).
- `L7_TSCEPTION` is **Deferred** because it requires explicit asymmetric hemisphere montage metadata.

## 2. Adaptive Model Eligibility Engine (`emolab/models/eligibility.py`)
`evaluate_model_eligibility(dataset, ...)` evaluates every registered model (`L0`–`L7`) against:
- Representation compatibility (`tabular`, `covariance`, `tensor` — never converts tabular features into fake EEG tensors)
- Sample count thresholds (`min_samples_for_dl`)
- Dependency availability (`UNAVAILABLE_DEPENDENCY` when `torch` or `xgboost` is absent)
- Deferred status (`DEFERRED` for `L7_TSCEPTION`)

## 3. Leakage-Safe PyTorch Trainer (`emolab/models/dl_trainer.py`)
- `PyTorchTrainer.train_fold()` executes inside `FoldContext.guard_fit()` (`OperationCategory.MODEL_FIT`), splits inner validation strictly from `train_indices` for early stopping and checkpointing (`weights_only=True`), and records the fit in `FitLedger`.
