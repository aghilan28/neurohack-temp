# Phase 5 — Dependency-Aware Implementation Roadmap (Phase 6+)

Implementation strictly follows the acyclic dependency DAG. No model complexity is built before data contracts, profiling, splitting, and leakage guards are tested and green.

| Step | Work Package | Depends On | Parallelizable With | Blocking Gate Before Next Step |
|---|---|---|---|---|
| **6.1** | `emolab.contracts` (`Field[T]`, `RawPayload`, `EEGDataset`, `DatasetProfile`, `SplitPlan`, `FoldContext`, etc.) | Phase 4/5 env | — | Contract unit & serialization tests pass |
| **6.2** | `emolab.tracking` + `emolab.config` (loader, precedence, `ProvenanceRecord`, cache keys) | 6.1 | 6.3 (partial) | Provenance & config precedence tests pass |
| **6.3** | `emolab.ingest` (Foundation container reader/adapter + `profile.py` + `inspect`/`validate` CLI) | 6.1, 6.2 | — | Real EDF/BDF/FIF/SET + adversarial profiling tests pass |
| **6.4** | `emolab.splits` (`P01`–`P10`, resolver, `L01`–`L16` guards, `FoldContext.guard_fit()`) | 6.1, 6.3 | 6.5 | All 10 protocols + all 16 leakage tests pass |
| **6.5** | `emolab.prep` + `emolab.features` (wrapping `foundation.signal_processing`, core features, cache) | 6.1, 6.2 | 6.4 | Non-mutation, Nyquist, cache invalidation, `L13`/`L14` tests pass |
| **6.6** | `emolab.models` (`emolab/models/pipeline.py` choke point + `L0`–`L5` core + conditional `L6`/`L7`) | 6.4, 6.5 | — | Choke-point & fold-local fitting tests pass |
| **6.7** | `emolab.eval` + `emolab.interpret` (metrics, bootstrap CI, permutation, `PermittedClaim`, importances) | 6.4, 6.6 | — | Missing-class, CI, and `PermittedClaim` tests pass |
| **6.8** | `emolab.report` + full `emolab.cli` (`describe`, `inspect`, `validate`, `run`, `report`) | 6.2–6.7 | — | End-to-end synthetic `run` + `report` + immutability tests pass |
| **6.9** | Competition Format Readers (`MAT`, `NPZ/NPY`, `CSV`, `DAT`) & Onsite Intake | 6.3, Competition Data | — | Onsite `inspect` + `validate` pass on real competition dataset |

**Recommended First Implementation Task:** **Step 6.1 (`emolab/contracts/`)** followed immediately by **Step 6.2 (`emolab/tracking/` & `emolab/config/`)**.
