# Phase 4 — EEG Preprocessing, Quality Control & Windowing

## 1. Architecture & Public API (`emolab.prep`)
- **Policy Engine** (`emolab/prep/policy.py`): Profiles `P0` (preserve/validate), `P1` (standard configured), `P2` (extended QC); produces `PreprocessingPlan` before execution.
- **Units** (`emolab/prep/units.py`): Explicit `V`/`mV`/`uV` conversion (`convert_units()`); never guesses units from amplitude.
- **Filtering** (`emolab/prep/filtering.py`): Wraps `foundation.signal_processing.filtering.filters.FilteringEngine` for `continuous_eeg` `(C, T)` and per-epoch `epoched_eeg` `(N, C, T)`, enforcing known `sfreq`, Nyquist limits, and rejecting `pre_extracted_features`.
- **Referencing** (`emolab/prep/referencing.py`): Common average reference (via `FilteringEngine.reference`) and `linked_mastoids` / explicit `channels` reference.
- **Resampling** (`emolab/prep/resampling.py`): Anti-aliased polyphase resampling (`scipy.signal.resample_poly`), skipping if `current_sfreq == target_sfreq`.
- **Quality Control** (`emolab/prep/qc.py`): `QualityControlEngine` emitting `QCReport` with `PASS`, `WARNING`, `FAIL`, `NOT_APPLICABLE`, `NOT_EVALUATED` across signal, channel, epoch, and feature scopes, plus `ExclusionRecord` traceability.
- **Windowing** (`emolab/prep/windowing.py`): `WindowingEngine` segmenting `continuous_eeg` → `epoched_eeg` with `WindowRef` and `SampleRef` preserving `parent_recording_id`, `subject_id`, `session_id`, and `trial_id`.
- **Orchestrator** (`emolab/prep/engine.py`): `PreprocessingEngine` (`validate`, `plan`, `run`, `run_qc`, `window`) updating `PreprocessingState` and `ProvenanceRecord`.

## 2. Known Limitations
- `Pre-extracted features` skip all raw signal operations (`NOT_APPLICABLE`) and undergo feature-level QC only.
- Windowing supports `drop`, `pad_zero`, and `error` trailing partial-window policies; no data splitting occurs in Phase 4.
