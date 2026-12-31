# 14 — Architectural Risk Register

| ID | Risk | Likelihood | Impact | Severity | Mitigation | Responsible Module | Phase |
|---|---|---|---|---|---|---|---|
| `R-01` | Unknown competition dataset/labels | High | High | Critical | `emolab inspect` + `FieldState.UNKNOWN` stop gate | `ingest`, `contracts` | 2–3 |
| `R-02` | Missing identity metadata (`subject_id`) | Medium | High | High | Downgrade protocol (`P06`–`P10`) + `PermittedClaim` | `splits`, `eval` | 6, 9 |
| `R-03` | Unsupported file formats (`.mat`/`.csv`/`.npz`) | High | High | High | Extensible `READER_REGISTRY` + `ADAPTER_REGISTRY` | `ingest` | 3 |
| `R-04` | Sampling-frequency / unit / Nyquist errors | Medium | High | High | `Field[T]` validation + Nyquist guard in `FilteringEngine` | `prep`, `ingest` | 3–4 |
| `R-05` | Duplicate preprocessing | Medium | Medium | Medium | `PreprocessingState` + `step_fingerprints` check | `prep`, `contracts` | 2, 4 |
| `R-06` | Window / subject / stimulus / transform leakage | Medium | Critical | Critical | `L01`–`L16` + `FoldContext.guard_fit()` + `pipeline.py` | `splits`, `models` | 6–7 |
| `R-07` | Model-selection bias & invalid stats | Medium | High | High | Nested inner-CV + parent-unit bootstrap + Holm-Bonferroni | `models`, `eval` | 7–9 |
| `R-08` | Optional dependency / `_compat` shim / offline failure | Low | Medium | Medium | `find_spec` isolation + `wheelhouse/` + `verify_environment.ps1` | `models`, `scripts` | 7–8 |
| `R-09` | Reproducibility / submission format mismatch | Low | High | Medium | Immutable `runs/<run_id>/` + configurable `SubmissionExporter` | `tracking`, `report` | 2, 9 |
