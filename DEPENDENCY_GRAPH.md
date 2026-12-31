# Dependency Graph

## Internal & External Dependencies

- `foundation.signal_processing.filtering.filters`
  - External: `numpy`, `scipy.signal` (**Required**)
  - Internal: `..models.domain`, `..version` (**Required**, transferred)
- `foundation.signal_processing.preprocessing.pipeline`
  - External: `numpy` (**Required**)
  - Internal: `..filtering.filters`, `..artifacts.removal`, `..models.domain`, `.loader` (**Required**, transferred)
- `foundation.eeg_ingestion.ingestion`
  - External: `mne`, `scipy` (**Required**)
  - Internal: `..models.domain` (**Required**, transferred)
- `foundation.evaluation.metrics`
  - External: `numpy` (**Required**)
  - Internal: None
- `foundation.provenance.provenance`
  - External: `numpy` (**Optional**), stdlib `hashlib`/`json` (**Required**)
  - Internal: None
- `foundation.datasets.splits` (**Unresolved import path**)
  - External: `numpy` (**Required**)
  - Internal: `..models.domain` (expects `foundation.models.domain`), `ml.provenance` (expects `ml.provenance` instead of `foundation.provenance.provenance`).
