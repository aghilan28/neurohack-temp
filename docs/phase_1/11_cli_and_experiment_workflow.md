# 11 — CLI and Experiment Workflow

User-facing CLI (`python -m emolab <command>`):
1. `emolab inspect --data <path> [--out <schema_hints.yaml>]` — Read-only discovery, format detection, channel/`sfreq`/label/group inventory, `DatasetProfile` preview, starter `schema_hints.yaml`.
2. `emolab validate --data <path> [--config <config.yaml>]` — Runs ingestion + profiling + `FieldState` gate; fails (exit `3`) if `UNKNOWN`/`MISSING` blockers exist.
3. `emolab run --data <path> --config <config.yaml> [--run-id <id>]` — Executes full pipeline into immutable `runs/<run_id>/` (exit `0` ok, `3` validation/split error, `4` leakage/training error).
4. `emolab report --run-id <id> [--runs-dir <dir>]` — Regenerates Markdown/HTML/figure summaries from saved `runs/<run_id>/` without retraining.
5. `emolab predict --run-id <id> --data <path> --out <predictions.csv>` — Loads saved fold/final artifacts and exports predictions + submission format.
