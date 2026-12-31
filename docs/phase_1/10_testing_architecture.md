# 10 — Testing Architecture

- **Baseline Preserved:** 33/33 existing tests (`tests/unit/`, `tests/integration/`, `tests/adversarial/`) remain untouched and passing.
- **Test Categories & Ownership:**
  - `contracts` & `config`: Schema validation, `FieldState` gates, config precedence (`tests/unit/`).
  - `ingest`: Reader/adapter contracts, corrupted/unsupported files, `.mat` vs `.set`, `inspect`/`validate` (`tests/unit/`, `tests/adversarial/`).
  - `prep` & `features`: Nyquist/short-signal/non-mutation, duplicate-prep guard, `L13` (`y` forbidden), `L14` (no global norm), cache invalidation (`tests/unit/`, `tests/adversarial/`).
  - `splits` & Leakage: `P01`–`P10` eligibility, `L01`–`L16` leakage canaries, `FoldContext.guard_fit()` (`tests/unit/`, `tests/adversarial/`).
  - `models`, `eval`, `interpret`: `L0`–`L5` + conditional `L6`/`L7`, missing-class AUROC, bootstrap CIs, `PermittedClaim` (`tests/unit/`, `tests/integration/`).
  - `tracking`, `report`, `cli`: `run_id` immutability, offline wheelhouse, `_compat` shim, end-to-end synthetic `run`/`report`/`predict` (`tests/integration/`).
- **Scientific Boundary:** Synthetic fixtures verify software correctness and invariants only; they are never presented as real emotion-classification performance.
