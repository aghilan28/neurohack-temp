# Phase 3 — Dataset Intelligence & Ingestion Engine

## 1. Architecture & Decoupling
`emolab.ingest` implements the two-layer ingestion pipeline (**Physical Readers → `RawPayload` → Semantic Adapters → Canonical `EEGDataset`**) completely decoupled from `emolab.tracking`. `inspect` and `validate` run without creating experiment runs.

## 2. Reader Capability Matrix
| Format | Reader | Status | Notes |
|---|---|---|---|
| `EDF`, `EDF+`, `BDF`, `BDF+`, `FIF`, `SET` | `FoundationContainerReader` | **Integrated from foundation** | Wraps `foundation.eeg_ingestion` & `load_raw_signal`; disambiguates `.mat` vs `.set`. |
| `NPY` | `NpyReader` | **Fully implemented** | `allow_pickle=False`; header-only `mmap_mode="r"` inspection. |
| `NPZ` | `NpzReader` | **Fully implemented** | `allow_pickle=False`; multi-array inventory & explicit `array_key`. |
| `CSV` / `TSV` | `CsvReader` | **Fully implemented** | `pandas` column typing & missing-value inspection; partial `nrows=100` inspect. |
| `MAT` (v5 & v7.3) | `MatReader` | **Fully implemented** | `scipy.io.whosmat`/`loadmat` (v5) and `h5py` (v7.3). |
| `HDF5` | `Hdf5Reader` | **Fully implemented** | Lazy `h5py` group/dataset/attribute inspection. |

## 3. Public APIs
- `emolab.ingest`: `IngestionService`, `IngestionResult`, `discover_dataset`, `inspect_dataset`, `DatasetProfile`, `InspectionMode`, `detect_file_format`, `detect_representation`, `RawPayload`, `ReaderRegistry`, `AdapterRegistry`, `SemanticMapping`, `MappingProposal`, `create_default_reader_registry`, `create_default_adapter_registry`, and typed `IngestionError` subclasses.

## 4. Known Limitations
- Automatic multi-file concatenation across subject/session directories is not assumed; `IngestionService.ingest()` adapts one primary candidate file per call unless a dataset-specific adapter is registered.
- Pickle-serialized `.npy`/`.npz` object arrays are rejected by default (`UnsafeDatasetError`).
