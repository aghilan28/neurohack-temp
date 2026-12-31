# Phase 5 — Test & Acceptance Matrix

> **Scientific Distinction:** Synthetic tests verify software correctness, invariants, and leakage guards. They **never** constitute evidence of real EEG emotion-classification performance.

| Module / Area | Minimum Test Scope | Adversarial / Edge Scenarios Required | Acceptance Criterion |
|---|---|---|---|
| `emolab.contracts` | All 14 contracts + `Field[T]` serialization | `UNKNOWN`/`MISSING` states, round-trip JSON | 100% schema validation & deterministic hashing |
| `emolab.ingest` | Readers (`EDF`/`BDF`/`FIF`/`SET`, + Phase 6 `NPZ`/`CSV`/`MAT`), Adapters, `inspect` | Corrupted headers, `.mat` vs `.set` disambiguation, unknown labels, inconsistent channels | Zero silent guessing; typed `IngestFailure` |
| `emolab.ingest.profile` | All ~35 `DatasetProfile` fields | Shared stimuli, duplicate checksums, 1-subject, 2-subject, missing IDs | Exact counts & leakage flags emitted |
| `emolab.splits` | All 10 protocols (`P01`–`P10`) + resolver | Single-class stop gate, unmapped label stop gate, mandated protocol ineligible | Deterministic ranking; zero cross-partition group overlap |
| **Leakage (`L01`–`L16`)** | Every check `L01`–`L16` + `FoldContext.guard_fit()` | Test-correlated noise feature, shifted test-subject mean, overlapping windows, cloned arrays | `LeakageError` raised or fold-local invariance proven |
| `emolab.prep` | Filtering, notch, interpolation, short recordings | `NaN`/`Inf`, `sfreq` Nyquist edge, 12-sample signal, input non-mutation | Finite outputs; input array unchanged |
| `emolab.features` | Core + optional families, cache hit/invalidation | `y` forbidden in signature, missing optional `PyWavelets`, channel-order permutation | Deterministic matrix; cache invalidates on config change |
| `emolab.models` | `L0`–`L5` core + `L6`/`L7` conditional + `pipeline.py` choke point | Missing optional packages, single-fold failure recovery, imbalance | Core runs without `xgboost`/`torch`; choke point enforced |
| `emolab.eval` | Core metrics, bootstrap CI, permutation test, Holm-Bonferroni | Missing class in fold (`auroc=None`), `<5` subjects (`NOT_APPLICABLE` CI), `P10` banner | Zero fabricated CIs or AUROCs |
| `emolab.tracking` & `report` | `run_id` immutability, all output files, `report` command | Re-running with existing `run_id` | Refuses silent overwrite; SHA-256 manifest matches |
| `emolab.cli` | `describe`, `inspect`, `validate`, `run`, `report` | Missing path, invalid config, unmapped labels | Exact documented exit codes (`0`, `2`, `3`, `4`) |
| **Offline / Env** | `.venv`, `wheelhouse/`, `diagnose.py`, `verify_environment.ps1` | Offline install `--no-index` | `33+` tests pass offline; `ruff` clean |
