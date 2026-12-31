# Phase 2 — Canonical Data Contracts, Configuration & Minimum Provenance

## 1. Canonical Contracts (`emolab.contracts`)
- **`FieldState` & `Field[T]`** (`emolab/contracts/field_state.py`): Tracks `KNOWN`, `DECLARED`, `INFERRED` (requires `inference_rule`), `MISSING`, `UNKNOWN`, `INVALID`, `NOT_APPLICABLE`. Rejects contradictory state/value pairs.
- **`EEGDataset`** (`emolab/contracts/dataset.py`): Supports `continuous_eeg` `(channels, time)`, `epoched_eeg` `(trials, channels, time)`, and `pre_extracted_features` `(samples, features)` without copying NumPy arrays. Enforces dtype, non-empty shape, NaN/Inf policy, axis alignment, and representation-specific rules.
- **Metadata Identity & Nesting** (`emolab/contracts/identity.py`): Composite `(subject_id, session_id, trial_id)` keys, `WindowRef`, `SampleRef`, and `validate_identity_hierarchy()`.
- **`LabelSpec`** (`emolab/contracts/labels.py`): Prevents silent binarization of continuous ratings and unknown-label coercion.
- **`PreprocessingState`** (`emolab/contracts/preprocessing.py`): Records applied operations, order, and `sfreq` transitions; blocks duplicate step orders.
- **`ProvenanceRecord`** (`emolab/contracts/provenance.py`) & **`ModelInputSpec`** (`emolab/contracts/models.py`).

## 2. Configuration Infrastructure (`emolab.config`)
- **Schema** (`emolab/config/schema.py`): Strict Pydantic v2 `EmolabConfig` (`extra="forbid"`) covering `project`, `dataset`, `metadata`, `labels`, `signal`, `preprocessing`, `features`, `evaluation`, `model`, `output`.
- **Loader** (`emolab/config/loader.py`): `load_config(yaml_path, overrides)` enforcing `CLI overrides > YAML > defaults`; `serialize_config(cfg)` producing deterministic, secret-free dicts.
- **Logging** (`emolab/config/logging.py`): `get_logger()` and `configure_logging()` with no import-time side effects.

## 3. Minimum Provenance (`emolab.tracking`)
- `emolab/tracking/provenance.py`: Wraps `foundation.provenance.provenance` to provide `full_sha256_bytes`, `full_sha256_file` (64-char), `short_id` / `artifact_ref` (16-char), `config_fingerprint`, `dataset_fingerprint`, and `build_provenance_record()`.

## 4. Known Limitations (By Design in Phase 2)
- Readers/adapters (Phase 3), preprocessing execution (Phase 4), feature extraction (Phase 5), splitting/leakage engine (Phase 6), models (Phases 7–8), and full run management/CLI (Phases 9–10) are intentionally deferred.
