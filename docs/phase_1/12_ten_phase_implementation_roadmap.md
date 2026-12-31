# 12 — Definitive Ten-Phase Implementation Roadmap

1. **Phase 1 — Requirements, System Architecture & Architecture Freeze** *(Current Phase)*: Freeze architecture, contracts, DAG, and roadmap. Exit: 15 docs + consistency check.
2. **Phase 2 — Canonical Data Contracts & Configuration Infrastructure** *(Next, Ready)*: `emolab.contracts` (canonical schemas & validation), `emolab.config` (configuration schemas & validation), and minimum provenance/tracking interfaces required by those contracts (`emolab.tracking` hashing/ID interfaces only; full experiment tracking, run management, and reporting are deferred to Phase 9). Exit: Contract/config/provenance tests pass.
3. **Phase 3 — Dataset Intelligence & Ingestion Engine**: `emolab.ingest` (`readers/`, `adapters/`, `profile.py`). Prereq: Phase 2.
4. **Phase 4 — EEG Preprocessing, Quality Control & Windowing**: `emolab.prep` (wrapping `foundation.signal_processing` + QC + parent-aware windowing). Prereq: Phase 2, 3.
5. **Phase 5 — Feature Engineering & Representation Engine**: `emolab.features` (time/freq/DE/Hjorth/asymmetry/covariance + cache). Prereq: Phase 2, 4.
6. **Phase 6 — Evaluation Protocols & Leakage Prevention**: `emolab.splits` (`P01`–`P10`, `SplitBoundary`, `FoldContext.guard_fit()`, `L01`–`L16`). Prereq: Phase 2, 3.
7. **Phase 7 — Classical ML & Riemannian Model Development**: `emolab.models` (`pipeline.py` choke point, `L0`–`L5` + conditional `L6`). Prereq: Phase 5, 6.
8. **Phase 8 — Deep Learning & Adaptive Model Selection**: Conditional `L7` (`EEGNet`, `ShallowConvNet`, `DeepConvNet`, `TSception`) + adaptive selector. Prereq: Phase 6, 7.
9. **Phase 9 — Statistical Evaluation, Interpretation & Reporting**: `emolab.eval`, `emolab.interpret`, `emolab.report`. Prereq: Phase 6, 7.
10. **Phase 10 — Full-System Integration, Testing & Release**: `emolab.cli`, end-to-end synthetic & competition intake verification. Prereq: Phases 2–9.
