# Phase 4 — Dependency Compatibility Matrix

Target Runtime: **Python 3.11.9 (64-bit Windows AMD64)** inside `.venv`.

| Package | Pinned Version | Classification | WinAMD64 Wheel | Conflicts | Installed in `.venv` | Verified Import / Smoke |
|---|---|---|---|---|---|---|
| `numpy` | `1.26.4` | Core required | Yes (`cp311`) | None | Yes | Yes |
| `scipy` | `1.17.1` | Core required | Yes (`cp311`) | None | Yes | Yes |
| `pandas` | `2.2.2` | Core required | Yes (`cp311`) | None | Yes | Yes |
| `scikit-learn` | `1.6.1` | Core required | Yes (`cp311`) | None | Yes | Yes (`roc_auc_score`) |
| `mne` | `1.12.1` | Core / Format-specific | Yes (`py3-none-any`) | None | Yes | Yes (`load_eeg` EDF/BDF/FIF/SET) |
| `h5py` | `3.12.1` | Core / Format-specific | Yes (`cp311`) | None | Yes | Yes |
| `PyYAML` | `6.0.2` | Core required | Yes (`cp311`) | None | Yes | Yes |
| `pydantic` | `2.7.4` | Core required | Yes (`cp311` core) | None | Yes | Yes (`ProjectSettings`) |
| `joblib` | `1.4.2` | Core required | Yes (`py3-none-any`) | None | Yes | Yes |
| `matplotlib` | `3.11.2` | Core required | Yes (`cp311`) | None | Yes | Yes |
| `pytest` | `9.0.3` | Dev & testing | Yes (`py3-none-any`) | None | Yes | Yes (33/33 passed) |
| `ruff` | `0.9.6` | Dev & testing | Yes (`win_amd64`) | None | Yes | Yes (`All checks passed!`) |
| `PyWavelets` | `1.8.0` | Scientific optional | Yes (`cp311`) | None (`--dry-run` verified) | No (deferred) | Dry-run compatible |
| `antropy` | `0.1.9` | Scientific optional | Yes (via `numba 0.68.1`) | None (`--dry-run` verified) | No (deferred) | Dry-run compatible |
| `pyriemann` | `0.7` | Scientific optional | Yes (`py2.py3-none-any`) | None (`--dry-run` verified) | No (deferred) | Dry-run compatible |
| `xgboost` | `2.0.3` | Model-specific optional | Yes (`win_amd64`) | None (`--dry-run` verified) | No (deferred) | Dry-run compatible |
| `lightgbm` | `4.6.0` | Model-specific optional | Yes (`win_amd64`) | None (`--dry-run` verified) | No (deferred) | Dry-run compatible |
| `torch` | `2.3.1` (CPU) | Unnecessary / Deferred | Excluded from core | Size & Windows `MAX_PATH` risk | No | Excluded from core/wheelhouse |

Exact pinned transitive environment is captured in [requirements-lock.txt](file:///d:/NEUROHACK/requirements-lock.txt).
