# Phase 5 — Dataset-Agnostic Ingestion Specification

## 1. Two-Layer Ingestion Architecture

```text
File / Directory
  │
  ▼  [Layer 1: Readers — emolab.ingest.readers]
RawPayload (bytes, container headers, raw arrays, Field[T] metadata)
  │
  ▼  [Layer 2: Adapters — emolab.ingest.adapters]
Canonical EEGDataset (recordings, trials, channel/label/unit mappings, provenance)
```

- **Reader Registry (`READER_REGISTRY`)**: Maps detected format tokens (`EDF`, `EDF+`, `BDF`, `BDF+`, `FIF`, `SET`, `NPZ`, `NPY`, `CSV`, `MAT`, `DAT`) to `BaseReader` implementations.
- **Adapter Registry (`ADAPTER_REGISTRY`)**: Maps dataset/layout profiles (e.g., `mne_container_default`, `tabular_trial_csv`, `mat_struct_adapter`, `npz_archive_adapter`) to `BaseAdapter` implementations.

---

## 2. Format Support Status & Extension Contracts

| Format | Current Status | Reader Implementation / Extension Contract |
|---|---|---|
| `EDF` / `EDF+` | **Implemented (Foundation)** | Wraps `foundation.eeg_ingestion.ingestion.load_eeg` + `foundation.signal_processing.preprocessing.loader.load_raw_signal`. |
| `BDF` / `BDF+` | **Implemented (Foundation)** | Wraps `foundation.eeg_ingestion.ingestion.load_eeg` + `load_raw_signal`. |
| `FIF` | **Implemented (Foundation)** | Wraps `foundation.eeg_ingestion.ingestion.load_eeg` + `load_raw_signal`. |
| `EEGLAB SET` | **Implemented (Foundation)** | Wraps `foundation.eeg_ingestion.ingestion.load_eeg` + `load_raw_signal` (note: `.mat` magic bytes collide with `SET` in foundation sniffer; `emolab` reader disambiguates `.set` vs `.mat` by extension + structure). |
| `NPZ` / `NPY` | **Contract Only (Phase 6)** | `NumpyReader`: inspect keys/shapes/dtypes without executing arbitrary pickle (`allow_pickle=False` by default); requires `DECLARED` `sfreq`, `channel_labels`, and `units` if absent from `.npz` metadata. |
| `CSV` / `TSV` | **Contract Only (Phase 6)** | `CsvReader`: stream header + sample rows via `pandas`; requires `DECLARED` `sfreq`, time/channel columns, and label column mapping. |
| `MAT` (v5 / v7.3) | **Contract Only (Phase 6)** | `MatReader`: v5 via `scipy.io.loadmat(simplify_cells=True)`, v7.3 (HDF5 magic `\x89HDF`) via `h5py`; inspects variable tree and shapes without guessing field meanings. |
| `DEAP .dat` / Other | **Contract Only (Phase 6)** | Explicit plugin reader interface; never enabled by default or guessed. |

---

## 3. Metadata, Label, Channel & Unit Rules

1. **No Guessing**: Unknown labels, units, channel semantics, or sampling frequencies remain `FieldState.UNKNOWN` or `FieldState.MISSING`.
2. **Label Mapping**: Raw label codes (e.g. `0/1`, `"HVHA"`, `"-1/1"`) are preserved in `TrialRecord.raw_label`. Training blocks if any trial has `mapped_label.state == UNKNOWN` or `MISSING`.
3. **Channel Mapping**: Preserves `original_label`; optionally maps to canonical 10-20/10-10 names via user-supplied `channel_map`. Inconsistent channel sets across recordings are flagged in `DatasetProfile` and handled via explicit intersection or error policy.
4. **Unit Handling**: Container units (e.g. `V` from MNE) are recorded in `ChannelMeta.unit`. If `unit.state == UNKNOWN`, relative/scale-invariant features may still run with a warning, or amplitude-sensitive steps require `DECLARED` units.
5. **Failure Reporting**: Corrupted or unreadable files never crash batch inspection; they emit structured `IngestFailure(path, checksum, format, error)` records.

---

## 4. Dataset Inspection Workflow (`python -m emolab inspect --data <path>`)

Executes **read-only** discovery without training:
1. Directory walk & file inventory (sizes, extensions, SHA-256).
2. Magic-byte + extension format detection.
3. Metadata, channel inventory, and `sfreq` extraction.
4. Raw label value discovery and group hierarchy (`subject` / `session` / `trial` / `stimulus`) inspection.
5. Generation of a starter `schema_hints.yaml` template marking unmapped fields as `UNKNOWN`.
6. Validation summary + `DatasetProfile` preview.
