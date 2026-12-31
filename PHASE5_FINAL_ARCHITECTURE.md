# Phase 5 — Final Backend Architecture (`emolab`)

> **Authoritative Precedence:** Where Phase 3-A v2 decisions (recorded in Phase 4 reports, `pyproject.toml`, and Phase 5 requirements) differ from any earlier Phase 3 v1 assumptions, **Phase 3-A v2 is authoritative**.
> **Missing Source Record:** `NEUROHACK_2027_PHASE3_COMPLETE.md` is not present in `D:\NEUROHACK`; all architectural decisions below are grounded in the verified `D:\NEUROHACK` workspace (`foundation/`, `emolab/`, `pyproject.toml`, `PHASE4_*.md`) and Phase 5 requirements without inventing unverified competition facts.

---

## 1. Architectural Style & Top-Level Topology

`emolab` is a **CPU-capable, deterministic modular monolith** located at `D:\NEUROHACK\emolab` beside the immutable `D:\NEUROHACK\foundation` package.

### End-to-End Data Flow
```text
Raw Dataset
  → Reader (emolab.ingest.readers)          -> RawPayload
  → Adapter (emolab.ingest.adapters)        -> Canonical EEGDataset
  → Dataset Profiling (emolab.ingest.profile) -> DatasetProfile
  → Preprocessing (emolab.prep)             -> PreprocessedDataset (wraps foundation.signal_processing)
  → Feature Extraction (emolab.features)    -> FeatureMatrix + FeatureMetadata
  → Adaptive Split Selection (emolab.splits)-> SplitPlan + FoldContext (wraps foundation.datasets)
  → Model Training (emolab.models.pipeline) -> FittedFoldModel (single training choke point)
  → Leakage-Safe Evaluation (emolab.eval)   -> EvaluationResult + PermittedClaim (wraps foundation.evaluation)
  → Interpretation (emolab.interpret)       -> ImportanceResult
  → Experiment Tracking (emolab.tracking)   -> ExperimentRecord + ProvenanceRecord (wraps foundation.provenance)
  → Final Report (emolab.report)            -> ReportArtifact + run directory outputs
```

---

## 2. Module Responsibilities & Acyclic Dependency DAG

The import graph is a strict **Directed Acyclic Graph (DAG)**. Lower layers never import higher layers.

| Layer / Package | Responsibility | Allowed Imports | Forbidden Imports |
|---|---|---|---|
| `emolab._compat` | Non-invasive `sys.modules` shim for `foundation` (`preprocessing`, `ml.provenance`) | stdlib, `numpy` | Any `emolab.*` submodule |
| `emolab.config` | Centralised Pydantic settings, YAML/CLI config loading, logging | stdlib, `pydantic`, `yaml` | Pipeline/ML/eval modules |
| `emolab.contracts` (or `emolab.config.contracts` / `emolab.schemas`) | Canonical dataclasses/Pydantic models (`EEGDataset`, `RawPayload`, `DatasetProfile`, `Field[T]`, `SplitPlan`, `FoldContext`, etc.) | stdlib, `numpy`, `pydantic` | `ingest`, `prep`, `features`, `splits`, `models`, `eval` |
| `emolab.tracking` | Content-addressed IDs, provenance records, cache key computation | `foundation.provenance`, `emolab.contracts`, `emolab.config` | `models`, `eval`, `report` |
| `emolab.ingest` | `readers/` (container/file → `RawPayload`), `adapters/` (`RawPayload` → `EEGDataset`), `profile.py` (`EEGDataset` → `DatasetProfile`) | `foundation.eeg_ingestion`, `emolab.contracts`, `emolab.tracking`, `emolab.config` | `prep`, `features`, `splits`, `models`, `eval` |
| `emolab.prep` | Fold-safe/stateless signal cleaning wrapping `FilteringEngine` & `ProcessingPipeline` | `foundation.signal_processing`, `emolab.contracts`, `emolab.tracking` | `splits`, `models`, `eval` |
| `emolab.features` | Per-channel & optional asymmetry/wavelet feature extraction + deterministic caching | `numpy`, `scipy`, `emolab.contracts`, `emolab.tracking` (optional: `PyWavelets`, `antropy`) | `splits`, `models`, `eval` |
| `emolab.splits` | 10-protocol adaptive evaluator, group resolver, 16 leakage checks (`L1`–`L16`), `SplitPlan`, `FoldContext` | `foundation.datasets`, `emolab.contracts`, `emolab.tracking`, `scikit-learn` | `models`, `eval`, `report` |
| `emolab.models` | Model ladder (`L0`–`L7`), `ModelSpec`, registry, and **single training choke point** `emolab/models/pipeline.py` | `emolab.contracts`, `emolab.prep`, `emolab.features`, `emolab.splits`, `scikit-learn` (optional: `xgboost`, `lightgbm`, `pyriemann`, `torch`) | `report` |
| `emolab.eval` | Fold & aggregate metrics, bootstrap CIs, permutation tests, `PermittedClaim` | `foundation.evaluation`, `emolab.contracts`, `emolab.splits`, `scipy`, `scikit-learn` | `report` |
| `emolab.interpret` | Permutation importance, model-native feature importances, channel/band attribution | `emolab.contracts`, `emolab.models`, `emolab.eval` | `report` |
| `emolab.report` | Output directory writer (`runs/<run_id>/`), CSV/JSON/Markdown/figure export | `emolab.contracts`, `emolab.tracking`, `emolab.eval`, `emolab.interpret`, `matplotlib` | None (top leaf) |
| `emolab.cli` (`emolab/__main__.py`) | CLI entry point (`describe`, `inspect`, `run`, `validate`, `report`) | All `emolab.*` orchestration layers | None |

---

## 3. Ownership & Cross-Cutting Contracts

| Concern | Owner | Mechanism |
|---|---|---|
| **Canonical Data & Metadata** | `emolab.contracts` | Single `EEGDataset`, `RawPayload`, `DatasetProfile`, `Field[T]` definitions; no module may invent parallel dataset types. |
| **Configuration** | `emolab.config` | Precedence: CLI flags > Run YAML config > `ProjectSettings` defaults. Unknown competition values remain `FieldState.UNKNOWN` until supplied. |
| **Provenance** | `emolab.tracking` | Wraps `foundation.provenance.provenance` (`canonical_json`, `hash_obj`, `hash_array`, `sha256_of_file`). Every run mints an immutable `run_id` and `ProvenanceRecord`. |
| **Caching** | `emolab.tracking` + `emolab.features` | Content-addressed cache keys over `(dataset_version, prep_config_hash, feature_config_hash, channel_set, sfreq)`. Never caches across different configs or fold-fitted transformers. |
| **Error Handling** | Typed domain exceptions | `IngestError`, `ValidationError`, `LeakageError`, `SplitEligibilityError`, `TrainingError`, `ConfigError` — never silent fallbacks. |
| **Logging** | `emolab.config.logging` | Structured console + per-run file logger (`runs/<run_id>/logs/emolab.log`). |
| **Reproducibility** | `emolab.tracking` + `emolab.config` | Global seed propagation (`numpy`, `scikit-learn`, model `random_state`), pinned `requirements-lock.txt`, immutable run directories. |
| **Foundation Protection** | `emolab._compat` + `.venv` `.pth` | Vendored `foundation/` files are **never modified**; all adaptation occurs in `emolab/`. |
