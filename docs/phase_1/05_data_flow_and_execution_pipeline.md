# 05 — Data Flow and Execution Pipeline

## Diagram 1: End-to-End Execution Pipeline

```mermaid
flowchart TD
    CFG["1. Configuration Loading (CLI > YAML > Defaults)"] --> DISC["2. Dataset Discovery & File Inventory"]
    DISC --> INSP["3. Dataset Inspection & Profiling"]
    INSP --> READ["4. Format Reader -> RawPayload"]
    READ --> ADAPT["5. Semantic Adapter -> Canonical EEGDataset"]
    ADAPT --> VAL{"6. Canonical Validation Gate"}
    VAL -- "UNKNOWN labels / <2 classes" --> STOP["Controlled Failure (Exit 3)"]
    VAL -- "Valid" --> REP{"Representation Type?"}

    REP -- "continuous_eeg" --> PREP_C["7a. Conditional Preprocessing + QC"]
    PREP_C --> WIN["8. Parent-Aware Windowing (Preserves trial_id & subject_id)"]
    WIN --> FEAT["9a. Stateless Per-Sample Feature Extraction (No y, No Cross-Sample Fit)"]

    REP -- "epoched_eeg" --> PREP_E["7b. Conditional Epoch Prep + Baseline + QC"]
    PREP_E --> FEAT

    REP -- "pre_extracted_features" --> FEAT_V["9b. Feature Schema & Alignment Check (Skip Raw Prep)"]

    FEAT --> SPLIT["10. Adaptive Protocol Selection (P01-P10) -> SplitPlan"]
    FEAT_V --> SPLIT

    SPLIT --> FOLD["11. FoldContext.guard_fit() + FitLedger (Train-Only)"]
    FOLD --> FIT["12. Fold-Local Data-Fitted Transforms + Label-Informed Selection + Model Training (pipeline.py)"]
    FIT --> PRED["13. Out-of-Fold Prediction (X_test)"]
    PRED --> EVAL["14. Metrics + Statistical Analysis + PermittedClaim"]
    EVAL --> INTERP["15. Interpretation (with Artifact Caveats)"]
    INTERP --> TRACK["16. Experiment Tracking & Provenance"]
    TRACK --> REPORT["17. Reporting, Prediction & Submission Export"]
```
