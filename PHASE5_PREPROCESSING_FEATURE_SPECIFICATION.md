# Phase 5 — Preprocessing & Feature Engineering Specification

## 1. Preprocessing Contract (`emolab.prep`)

Wraps `foundation.signal_processing.filtering.filters.FilteringEngine` and `foundation.signal_processing.preprocessing.pipeline.ProcessingPipeline` **without** mutating inputs.

### Ordered Execution Sequence
1. **Non-finite check & temporal interpolation**: Always runs first (`ArtifactRemovalEngine.interpolation`) so `NaN`/`Inf` do not corrupt IIR filters.
2. **Bad/flat channel repair**: Explicit `bad_channels` only (optional; logged in provenance).
3. **Bandpass filtering**: Validated against `0 < low_hz < high_hz < sfreq / 2.0` (Nyquist guard).
4. **Powerline notch filtering**: `powerline_hz` must be `VERIFIED` or `DECLARED` (e.g., `50.0` Hz for India/Europe, `60.0` Hz for North America); skipped with warning if `powerline_hz >= sfreq / 2.0`.
5. **Re-referencing**: Opt-in only (`average` via `FilteringEngine.reference`); never silently applied to low-channel recordings.
6. **Short & Variable-Length Recordings**: Clamps `padlen` via foundation `_safe_padlen`; recordings shorter than `window_sec` are either padded/flagged or rejected per `PreprocessingConfig.short_recording_policy` (`"error"` | `"skip_with_log"`).
7. **Provenance**: Captures input/output `array_fingerprint`, `FilterConfig`, and `SignalProcessingStep` records.

---

## 2. Feature Engineering Contract (`emolab.features`)

Feature extraction is **purely signal-driven** (`X` only; `y` is never passed — `L13`) and **channel-preserving** (never collapses channels with `mean/std/max` across spatial locations).

### Feature Families
| Family | Required / Optional | Output Naming Convention | Notes |
|---|---|---|---|
| **Relative Band Power** | Core | `rbp__<ch>__<band>` | Welch PSD (`scipy.signal.welch`) normalized by total in-band power; bands configurable (`delta`, `theta`, `alpha`, `beta`, `gamma` as frequency intervals without claiming universal emotion semantics). |
| **Differential Entropy (DE)** | Core | `de__<ch>__<band>` | Gaussian approximation `0.5 * ln(2 * pi * e * var)` on band-filtered signal. |
| **Hjorth Parameters** | Core | `hjorth_act__<ch>`, `hjorth_mob__<ch>`, `hjorth_comp__<ch>` | Activity, Mobility, Complexity in time domain. |
| **Spectral Entropy** | Core | `spec_ent__<ch>` | Normalized Shannon entropy of PSD (`scipy` / `numpy`). |
| **Band-Power Ratios** | Core | `ratio__<ch>__<num>_<den>` | Configurable ratios (e.g. `beta/alpha`, `theta/beta`) with epsilon denominator guard. |
| **Time-Domain Moments** | Core | `skew__<ch>`, `kurt__<ch>` | `scipy.stats.skew`, `scipy.stats.kurtosis` (finite-guarded). |
| **Hemispheric Asymmetry** | Optional (`include_asymmetry`) | `asym_de__<left>_<right>__<band>`, `asym_rbp__<left>_<right>__<band>` | Computed **only** when canonical left/right channel pairs exist (e.g. `F3-F4`, `Fp1-Fp2`, `T7-T8`). |
| **Wavelet Energy/Entropy** | Optional (`include_wavelets`) | `wav__<ch>__<level>` | Requires optional `PyWavelets==1.8.0`; gracefully disabled if absent. |

### Ordering, Shape, Missing Policy & Caching
- **Shape**: `float64` matrix `(n_samples_or_windows, n_features)` paired with ordered `FeatureMetadata(names, channel, family, band)`.
- **Missing-Feature Policy**: Non-finite feature values are recorded as `np.nan` and imputed **fold-locally** inside `FoldTrainingPipeline` (`L07`), never globally.
- **Cache Keys**: `hash_obj({dataset_version, prep_config_hash, feature_config_hash, channel_order, sfreq})`. Invalidates automatically on any parameter or data change.
