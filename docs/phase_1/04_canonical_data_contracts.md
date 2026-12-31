# 04 — Canonical Data Contracts

## 1. `FieldState` & `Field[T]`
```python
class FieldState(str, Enum):
    KNOWN = "known"                # Verified from source container/file
    DECLARED = "declared"          # Explicitly supplied by user/competition config
    INFERRED = "inferred"          # Explicitly inferred with recorded rule
    MISSING = "missing"            # Expected but absent
    UNKNOWN = "unknown"            # Present but unmapped/ambiguous
    INVALID = "invalid"            # Failed validation
    INAPPLICABLE = "inapplicable"  # Structurally N/A (e.g. sfreq on pre-extracted features)
```
- `UNKNOWN` or `INVALID` on `labels`, `sfreq` (when EEG), or `units` blocks `emolab run`.
- `MISSING` on `subject_id` disables subject-generalization protocols (`P01`–`P05`, `P09`).

## 2. `EEGDataset` (Three Representations)
Supports `representation_type: Literal["continuous_eeg", "epoched_eeg", "pre_extracted_features"]`:
- **Identity & Versioning:** `dataset_id`, `dataset_version` (content-addressed hash).
- **Signal / Feature Payload:** `recordings` (`RecordingRecord` with `data: (C, T)` or `None` for lazy), `epochs` (`(N, C, T)`), or `features` (`(N, F)` + `feature_names`).
- **Metadata:** `channels: tuple[ChannelMeta, ...]`, `sampling_frequency: Field[float]`, `units: Field[str]`, `label_spec: LabelSpec`.
- **Hierarchy & Parent-Child:** `subject_id`, `session_id`, `trial_id`, `stimulus_id`, `window_id`, `parent_id` (never fabricated if absent).
- **State:** `preprocessing_state: PreprocessingState`, `validation_state: ValidationState`, `provenance: dict`.

## 3. `LabelSpec`
Records `raw_values`, `canonical_mapping`, `class_names`, `class_ids` (`0..K-1`), `label_source`, `granularity`, `unknown_labels`, and `class_counts`.

## 4. `PreprocessingState`
Tracks applied `bandpass`, `notch`, `reference`, `resample_hz`, `baseline_correction`, `artifact_methods`, `normalization`, and `step_fingerprints` to detect and block duplicate or incompatible operations (e.g. never applying raw filtering to `pre_extracted_features`).

## 5. `DataProvenance`
Uses `foundation.provenance.provenance`:
- `hash_obj` / `hash_array` return **16-char** hex digests (content IDs, never treated as full SHA-256).
- `sha256_of_file` / `full_sha256` return **64-char** full SHA-256 digests for file/artifact integrity.
