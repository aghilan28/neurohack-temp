# Phase 7 — Classical ML & Riemannian Models (`emolab.models`)

## 1. Architecture & Single Training Choke Point
All classical and Riemannian classifiers implement `BaseEmotionModel` (`fit`, `predict`, `predict_proba`, `get_metadata`), are registered in `ModelRegistry` (`create_default_model_registry()`), and execute exclusively through `FoldTrainingPipeline.fit_predict()` (`emolab/models/pipeline.py`) under Phase 6 `FoldContext.guard_fit()` and `FitLedger`.

## 2. Implemented Models
- **`L0_MAJORITY`** (`MajorityBaselineModel`): `DummyClassifier(strategy="most_frequent")` fitted on training fold only.
- **`L1_LOGREG`** (`LogisticRegressionModel`): `scikit-learn` `LogisticRegression`.
- **`L2_LDA`** (`ShrinkageLDAModel`): `LinearDiscriminantAnalysis` with `solver="lsqr"|"eigen"` and `shrinkage="auto"|float` (rejects `solver="svd"` + `shrinkage`).
- **`L3_SVM`** (`SVMModel`): `SVC` (`linear`/`rbf`, `probability=True/False`).
- **`L6_MDM`** (`RiemannianMDMModel`) & **`L6_TS`** (`RiemannianTangentSpaceModel`): Internal NumPy/SciPy SPD manifold implementations (Log-Euclidean mean + AIRM distance / tangent-space projection + `LogisticRegression`), explicitly distinct from optional `pyriemann`.
- **`L5_XGB`** (`XGBoost`): Registered as `available=False` when `xgboost` is not installed (`ModelUnavailableError`).

## 3. Artifacts & Nested Selection
- `select_best_model_nested()` evaluates candidates strictly on `generate_inner_folds()` of `outer_ctx`.
- `save_model_artifact()` / `load_model_artifact()` persist model, imputer, scaler, and `ModelArtifactMetadata` with 64-char SHA-256 verification.
