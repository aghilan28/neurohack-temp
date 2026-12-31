# Phase 5 — Competition Intake Checklist (NeuroHack 2027 — BioGen)

Complete this checklist when the official NeuroHack 2027 Round 2 / Finals dataset and rules are released. **Do not guess any field.**

| # | Item | Runtime Config Target | Epistemic Gate |
|---|---|---|---|
| 1 | Official dataset path & file format(s) | `dataset.path`, `dataset.format_hint` | Run `python -m emolab inspect --data <path>` |
| 2 | Label definitions & class count (`K >= 2`) | `declarations.label_map` | Must resolve all `UNKNOWN` labels |
| 3 | Channel names, count, and montage | `declarations.channel_map` | Flag inconsistent channels in `DatasetProfile` |
| 4 | Sampling frequency (`sfreq_hz`) & units (`V`/`uV`) | `declarations.sfreq_hz`, `declarations.units` | Must be `VERIFIED` or `DECLARED` |
| 5 | Powerline frequency (`50.0` Hz India vs `60.0` Hz) | `declarations.powerline_hz` | Explicit `DECLARED` required |
| 6 | Group hierarchy (`subject_id`, `session_id`, `trial_id`, `stimulus_id`) | `schema_hints.yaml` | Drives `P01`–`P10` protocol eligibility |
| 7 | Competition-mandated split / evaluation protocol | `competition_mandates.mandated_protocol` | Never silently overridden |
| 8 | Official evaluation metric & baseline | `competition_mandates.mandated_metric` | Used for model selection & reporting |
| 9 | Compute, time limit, internet & external-data rules | `compute.*`, `competition_mandates.*` | Offline wheelhouse ready if internet disabled |
| 10 | Submission format & presentation requirements | `reporting.*` | Exported via `emolab report` |
