# Phase 4 — Changelog

## Added
- `.venv/`: Isolated Python `3.11.9` virtual environment with pinned core & dev packages and `neurohack_foundation_compat.pth`.
- `emolab/`: Modular-monolith package skeleton (`__init__.py`, `_compat.py`, `config/{__init__.py,settings.py,logging.py}`, `ingest/{readers,adapters}`, `prep`, `features`, `splits`, `models`, `eval`, `interpret`, `tracking`, `report`).
- `scripts/`: `setup_environment.ps1`, `verify_environment.ps1`, `diagnose.py`.
- `tests/`: `conftest.py`, `unit/` (6 test modules), `integration/` (1 smoke module), `adversarial/` (1 adversarial module).
- `wheelhouse/`: 42 offline wheels for `requirements-core.txt` + `requirements-dev.txt`.
- `requirements-lock.txt`: Exact `pip freeze` lockfile.
- `.gitignore`: Ignores `.venv/`, caches, `runs/`, datasets, and secrets.
- `docs/.gitkeep`, `runs/.gitkeep`.
- Phase 4 reports: `PHASE4_WORKSPACE_AUDIT.md`, `PHASE4_FOUNDATION_VERIFICATION.md`, `PHASE4_DEPENDENCY_COMPATIBILITY.md`, `PHASE4_TEST_INFRASTRUCTURE_REPORT.md`, `PHASE4_ENVIRONMENT_READINESS_REPORT.md`, `PROJECT_STRUCTURE.md`, `OFFLINE_SETUP_GUIDE.md`, `PHASE4_CHANGELOG.md`, `PHASE4_ENVIRONMENT_DIAGNOSTICS.json`.

## Preserved Untouched
- All 41 files under `foundation/` and `audit/` (zero modifications to vendored foundation).
- `D:\Neurovision\neurovision_ai` (original source repository untouched).
- `tests/fixtures/eeg/` binary fixtures.
