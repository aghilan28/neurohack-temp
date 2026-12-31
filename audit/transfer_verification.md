# Transfer Verification

- **Files Copied**: `38 / 38`
- **Missing Files**: `0`
- **SHA-256 Verification**: `38 / 38` matched (`audit/logs/transfer_hashes.json`)
- **Isolated Import Validation** (`D:\NEUROHACK` only on `sys.path`, `venv_pyproject`):
  - `foundation.provenance.provenance`: **PASS**
  - `foundation.evaluation.metrics`: **PASS** (`compute_metrics` accuracy `1.0` on synthetic check)
  - `foundation.signal_processing.filtering.filters`: **PASS** (`FilteringEngine.bandpass` shape `[2, 256]`)
  - `foundation.signal_processing.preprocessing.pipeline`: **PASS**
  - `foundation.eeg_ingestion.ingestion`: **PASS**
  - `foundation.datasets.splits`: **FAIL** (`ModuleNotFoundError: No module named 'foundation.models'`)
  - `foundation.datasets.v1_splits`: **FAIL** (`ModuleNotFoundError: No module named 'foundation.datasets.catalog'`)
