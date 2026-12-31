# Phase 5 — Configuration & CLI Specification

## 1. Configuration Architecture (`emolab.config`)

Precedence (highest to lowest): **CLI Flags > Run YAML Config > `ProjectSettings` Defaults**.

### Separated Epistemic Sections
1. `dataset`: `path`, `format_hint`, `schema_hints_path`.
2. `declarations` (`DECLARED` user/competition inputs): `label_map`, `channel_map`, `sfreq_hz`, `units`, `powerline_hz`.
3. `competition_mandates`: `mandated_protocol`, `mandated_metric`, `external_data_allowed`, `internet_allowed`.
4. `preprocessing`, `features`, `models`, `evaluation`, `compute` (`seed`, `n_jobs`, `max_train_seconds`), `reporting`.

Unknown competition fields must remain `UNKNOWN` in templates until filled at runtime.

---

## 2. Final CLI Contract (`python -m emolab <command>`)

| Command | Arguments | Exit Codes | Behavior & Output |
|---|---|---|---|
| `describe <data>` | Positional `data` path; `--json` | `0` ok, `2` path error | Quick structural summary of files/formats without full signal decoding. |
| `inspect --data <path>` | `--data` (req), `--out` (opt YAML) | `0` ok, `2` unreadable | Read-only inventory, format detection, channel/`sfreq`/label/group discovery, emits starter `schema_hints.yaml` and `DatasetProfile` preview. |
| `validate --data <data>` | `--data` (req), `--config` (opt) | `0` valid, `3` validation/mapping error | Runs ingestion + profiling + `FieldState` gate; reports any `UNKNOWN`/`MISSING` blockers. |
| `run --data <data> --config <config>` | `--data` (req), `--config` (req), `--run-id` (opt) | `0` ok, `3` validation/split error, `4` leakage/training error | Full end-to-end pipeline into `runs/<run_id>/` (never overwrites existing `run_id`). |
| `report --run-id <id>` | `--run-id` (req), `--runs-dir` (opt) | `0` ok, `2` missing run | Regenerates Markdown/HTML/figure summaries from saved `runs/<run_id>/` artifacts without retraining. |

All commands log to `stderr`/`stdout` via `emolab.config.logging` and (for `run`) persist `runs/<run_id>/logs/emolab.log`.
