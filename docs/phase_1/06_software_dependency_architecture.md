# 06 — Software Dependency Architecture

## Diagram 2: Acyclic Software Dependency Graph (DAG)

```mermaid
flowchart BT
    COMPAT["emolab._compat"] --> SYS["sys.modules (preprocessing, ml.provenance)"]
    CONTRACTS["emolab.contracts"]
    CONFIG["emolab.config"]
    FOUND["foundation/* (immutable)"]

    TRACK["emolab.tracking"] --> FOUND
    TRACK --> CONTRACTS
    TRACK --> CONFIG

    INGEST["emolab.ingest"] --> FOUND
    INGEST --> CONTRACTS
    INGEST --> CONFIG

    PREP["emolab.prep"] --> FOUND
    PREP --> CONTRACTS
    PREP --> TRACK

    FEATURES["emolab.features"] --> CONTRACTS
    FEATURES --> TRACK

    SPLITS["emolab.splits"] --> FOUND
    SPLITS --> CONTRACTS
    SPLITS --> TRACK

    MODELS["emolab.models (pipeline.py)"] --> CONTRACTS
    MODELS --> PREP
    MODELS --> FEATURES
    MODELS --> SPLITS

    EVAL["emolab.eval"] --> FOUND
    EVAL --> CONTRACTS
    EVAL --> SPLITS

    INTERP["emolab.interpret"] --> CONTRACTS
    INTERP --> MODELS
    INTERP --> EVAL

    REPORT["emolab.report"] --> CONTRACTS
    REPORT --> TRACK
    REPORT --> EVAL
    REPORT --> INTERP

    CLI["emolab.cli"] --> CONFIG
    CLI --> INGEST
    CLI --> SPLITS
    CLI --> MODELS
    CLI --> EVAL
    CLI --> REPORT
```

- **Zero Circular Imports:** `contracts` and `config` sit at the base; `tracking` does not block `ingest` schema inspection; `models` never imports `ingest` or `report`.
