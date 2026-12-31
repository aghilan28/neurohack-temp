# Phase 5 — Model & Training Specification (`emolab.models`)

## 1. Model Ladder (`L0`–`L7`)

All models implement a uniform `BaseEmotionModel` interface (`fit(X, y)`, `predict_proba(X)`, `get_feature_importances()`) and execute exclusively through **`emolab/models/pipeline.py`**.

| ID | Model | Tier | Required Packages | Input Representation | Class Imbalance Handling |
|---|---|---|---|---|---|
| `L0` | Majority / Stratified Dummy | Core Baseline | `scikit-learn` | Tabular features `(N, F)` | Empirical prior |
| `L1` | Logistic Regression (`L2` / `ElasticNet`) | Core Linear | `scikit-learn` | Standardized tabular `(N, F)` | `class_weight="balanced"` (optional) |
| `L2` | Shrinkage LDA (`Ledoit-Wolf`) | Core Linear | `scikit-learn` | Standardized tabular `(N, F)` | Empirical or balanced priors |
| `L3` | RBF-SVM (`SVC(probability=True)`) | Core Kernel | `scikit-learn` | Standardized tabular `(N, F)` | `class_weight="balanced"` |
| `L4` | Random Forest / Extra Trees | Core Ensemble | `scikit-learn` | Tabular `(N, F)` | `class_weight="balanced_subsample"` |
| `L5` | Gradient Boosting (`HistGradientBoosting` / `XGBoost` / `LightGBM`) | Core (`HistGB`) / Optional (`xgb`/`lgbm`) | `scikit-learn` (or `xgboost`, `lightgbm`) | Tabular `(N, F)` | Sample weights |
| `L6` | Riemannian Tangent Space + Logistic Regression | Conditional Optional | `pyriemann`, `scikit-learn` | SPD covariance matrices `(N, C, C)` | `class_weight="balanced"` |
| `L7` | EEGNet (CPU-capable) | Conditional Optional | `torch` | Raw/preprocessed epochs `(N, C, T)` | Weighted CrossEntropy |

---

## 2. Training Governance & Failure Policy

1. **Optional Model Isolation**: `L6` and `L7` are registered conditionally via `importlib.util.find_spec`. Missing optional packages never block `L0`–`L5` (`HistGradientBoostingClassifier` serves as the core `L5` fallback).
2. **Hyperparameter Search Limits**: Inner-CV grid/random search is bounded by `ModelSpec.max_train_seconds` and `max_trials` (default `<= 20` configs per outer fold) to guarantee CPU feasibility.
3. **Random Seeds**: Every stochastic estimator receives `random_state = config.seed + fold_id`.
4. **Model Selection Metric**: Configurable (`"macro_f1"` or `"balanced_accuracy"` default; never raw accuracy on imbalanced data unless mandated).
5. **Failure Handling**: If an individual model fails on a fold (e.g. convergence/linalg error), log structured `ModelFailure`, mark fold status `FAILED`, and continue remaining models rather than crashing the entire benchmark.
6. **Serialization & Provenance**: Fitted fold artifacts (when persisted) use `joblib.dump` with SHA-256 checksums recorded in `ProvenanceRecord`.
