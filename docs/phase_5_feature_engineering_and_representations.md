# Phase 5 — Feature Engineering & Representation Engine

## 1. Architecture & Three Representation Paths
`emolab.features` transforms Phase 4 outputs into three model-ready representations without mutating the source `EEGDataset` or fitting global learned transforms across samples:
- **Path A (Tabular Engineered Features):** `TimeDomainExtractor` + `FrequencyDomainExtractor` → `build_feature_dataset()` → canonical `PRE_EXTRACTED_FEATURES` `EEGDataset`.
- **Path B (Covariance / SPD):** `CovarianceExtractor` (`empirical`, `ledoit_wolf`, `oas`, `shrunk`) → `CovarianceResult` with SPD eigenvalue & condition-number validation.
- **Path C (Raw EEG Tensors):** `TensorPreparer` → `TensorResult` with explicit `axis_order` and `dtype` (`float32`/`float64`).
- **Pre-Extracted Features:** Validated directly via `validate_feature_dataset()` without raw-EEG extraction.

## 2. Mathematical Definitions
- **Time-Domain:** `mean`, `var`, `std`, `rms`, `skew`, `kurtosis`, `zcr`, `hjorth_activity` ($\text{Var}(x)$), `hjorth_mobility` ($\sqrt{\text{Var}(x')/\text{Var}(x)}$), `hjorth_complexity` ($\text{Mobility}(x')/\text{Mobility}(x)$). Constant signals yield `NaN` for undefined ratios/moments rather than silent zeroing.
- **Frequency-Domain:** Welch PSD (`scipy.signal.welch`), trapezoidal band power (`abs_power`), `rel_power = abs_power / total_band_power`, `peak_freq`, normalized Shannon `spectral_entropy`.
- **Differential Entropy (Gaussian Assumption):** $DE(X) = \frac{1}{2}\ln(2\pi e \sigma^2)$ for $\sigma^2 > \epsilon$, `NaN` otherwise.
- **Feature Naming:** `<channel>__time__<feature>` and `<channel>__freq__<feature>[__<band>]`.

## 3. Leakage Boundaries & Limitations
- All Phase 5 extractors have `learns_from_data=False` and never receive `y`. Global scaling, PCA, feature selection, and Riemannian reference-point estimation are deferred to Phase 6/7 under `FoldContext.guard_fit()`.
- `PyWavelets` and `pyriemann` are optional and not installed in `.venv`; wavelet features are not enabled in core.
