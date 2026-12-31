# Offline Setup Guide (`D:\NEUROHACK`)

## 1. Wheelhouse Contents
`D:\NEUROHACK\wheelhouse\` contains **42** pre-downloaded Windows 64-bit (`win_amd64` / `cp311` / `py3-none-any`) wheels covering **100% of `requirements-core.txt` and `requirements-dev.txt`** and all transitive dependencies.

## 2. Offline Installation Commands (PowerShell)
Using the automated setup script:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -Offline
```

Or manually:
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install --no-index --find-links .\wheelhouse -r .\requirements-core.txt -r .\requirements-dev.txt
```

## 3. Packages Not Included in Offline Wheelhouse
The following optional packages from `requirements-optional.txt` are **not** bundled in `wheelhouse/` and cannot be installed offline without first downloading their wheels:
- `PyWavelets==1.8.0`
- `antropy==0.1.9` (plus `numba`, `llvmlite`)
- `pyriemann==0.7`
- `xgboost==2.0.3`
- `lightgbm==4.6.0`
- `torch==2.3.1` (excluded due to size and Windows `MAX_PATH` considerations)

The core `foundation` and `emolab` environment does **not** require runtime internet downloads.
