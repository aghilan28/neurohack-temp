# 02 — System Architecture (`emolab` Modular Monolith)

## 1. Architectural Style
`emolab` is a **CLI-first, CPU-capable Python modular monolith** at `D:\NEUROHACK\emolab` alongside the immutable vendored `D:\NEUROHACK\foundation` package. No web backend, database, or frontend is required.

## 2. Logical Modules (12 Core Modules)
1. `emolab.config` — Settings, YAML/CLI config merge, logging.
2. `emolab.contracts` — Canonical data, metadata, split, model, evaluation, and tracking schemas.
3. `emolab.tracking` — Content-addressed IDs, provenance records, run manager, cache keys.
4. `emolab.ingest` — `readers/` (file → `RawPayload`), `adapters/` (`RawPayload` → `EEGDataset`), `profile.py` (`DatasetProfile`).
5. `emolab.prep` — Conditional preprocessing, QC, parent-aware windowing (wraps `foundation.signal_processing`).
6. `emolab.features` — Deterministic per-sample feature extraction & covariance representations.
7. `emolab.splits` — 10-protocol adaptive evaluator (`P01`–`P10`), `SplitBoundary`, `FoldContext.guard_fit()`, `L01`–`L16` leakage guards.
8. `emolab.models` — Unified model registry (`L0`–`L7`) and single training choke point (`emolab/models/pipeline.py`).
9. `emolab.eval` — Metrics, bootstrap CIs, permutation tests, `PermittedClaim` (wraps `foundation.evaluation`).
10. `emolab.interpret` — Feature/channel/band attribution with physiological/artifact caveats.
11. `emolab.report` — Run artifact writer (`runs/<run_id>/`), figures, prediction/submission exporters.
12. `emolab.cli` — User-facing CLI (`inspect`, `validate`, `run`, `report`, `predict`).
