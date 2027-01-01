"""Deterministic log-domain spectral ratio EEG feature extractor (ACC-07)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.signal import welch

from emolab.contracts import EEGDataset, RepresentationType

from .base import BaseFeatureExtractor, ExtractedFeatures, ExtractorMetadata
from .exceptions import FeatureExtractionError
from .frequency_domain import _DEFAULT_BANDS, PSDConfig, _channel_labels, _integrate_trapz


class SpectralRatioExtractor(BaseFeatureExtractor):
    """Computes log-domain spectral band power ratios per channel (family: 'ratios')."""

    metadata = ExtractorMetadata(
        extractor_id="spectral_ratios",
        supported_representations=(RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG),
        requires_sfreq=True,
        requires_channels=False,
        learns_from_data=False,
        description="Log-domain spectral ratios (theta/beta, alpha/beta, (theta+alpha)/beta, delta/alpha, alpha/gamma, theta/(alpha+beta))",
    )

    def extract(
        self,
        dataset: EEGDataset,
        config: Optional[dict[str, Any]] = None,
    ) -> ExtractedFeatures:
        self.check_compatibility(dataset)
        cfg = config or {}
        sfreq = float(dataset.sampling_frequency.value)
        nyq = sfreq / 2.0
        bands: dict[str, tuple[float, float]] = dict(cfg.get("bands_hz", _DEFAULT_BANDS))
        for bname, (lo, hi) in bands.items():
            if lo < 0 or hi <= lo or hi > nyq:
                raise FeatureExtractionError(f"Invalid frequency band {bname!r}=({lo}, {hi}) for Nyquist={nyq} Hz")

        arr = np.asarray(dataset.data, dtype=np.float64)
        if dataset.representation_type == RepresentationType.CONTINUOUS_EEG:
            arr = arr[None, :, :]
        n_ep, n_ch, n_samp = arr.shape
        psd_cfg = PSDConfig.model_validate(cfg.get("psd", {}))
        nperseg = min(psd_cfg.nperseg or min(256, n_samp), n_samp)
        if nperseg < 4:
            raise FeatureExtractionError(f"Signal length {n_samp} too short for spectral ratios (need >= 4)")
        noverlap = psd_cfg.noverlap if psd_cfg.noverlap is not None else nperseg // 2
        log_eps = float(cfg.get("log_eps", 1e-12))
        psd_cache = cfg.get("_psd_cache")

        finite_mask = np.isfinite(arr).all(axis=-1)
        with np.errstate(all="ignore"):
            if psd_cache is not None:
                freqs, psd = psd_cache.freqs, psd_cache.psd
            else:
                freqs, psd = welch(
                    arr,
                    fs=sfreq,
                    window=psd_cfg.window,
                    nperseg=nperseg,
                    noverlap=noverlap,
                    nfft=psd_cfg.nfft,
                    detrend=psd_cfg.detrend,
                    scaling=psd_cfg.scaling,
                    axis=-1,
                )
            bp_map: dict[str, np.ndarray] = {}
            for bname, (lo, hi) in bands.items():
                bmask = (freqs >= lo) & (freqs <= hi)
                if bmask.sum() >= 2:
                    bp = _integrate_trapz(psd[..., bmask], freqs[bmask], axis=-1)
                elif bmask.sum() == 1:
                    bp = np.sum(psd[..., bmask], axis=-1)
                else:
                    bp = np.full((n_ep, n_ch), np.nan, dtype=np.float64)
                bp_map[bname] = np.maximum(bp, log_eps)

        ratio_specs: list[tuple[str, np.ndarray]] = []
        if "theta" in bp_map and "beta" in bp_map:
            ratio_specs.append(("theta_beta", np.log(bp_map["theta"]) - np.log(bp_map["beta"])))
        if "alpha" in bp_map and "beta" in bp_map:
            ratio_specs.append(("alpha_beta", np.log(bp_map["alpha"]) - np.log(bp_map["beta"])))
        if "theta" in bp_map and "alpha" in bp_map and "beta" in bp_map:
            ratio_specs.append(("theta_alpha_beta", np.log(bp_map["theta"] + bp_map["alpha"]) - np.log(bp_map["beta"])))
        if "delta" in bp_map and "alpha" in bp_map:
            ratio_specs.append(("delta_alpha", np.log(bp_map["delta"]) - np.log(bp_map["alpha"])))
        if "alpha" in bp_map and "gamma" in bp_map:
            ratio_specs.append(("alpha_gamma", np.log(bp_map["alpha"]) - np.log(bp_map["gamma"])))
        if "theta" in bp_map and "alpha" in bp_map and "beta" in bp_map:
            ratio_specs.append(("theta_alpha_plus_beta", np.log(bp_map["theta"]) - np.log(bp_map["alpha"] + bp_map["beta"])))

        ch_names = _channel_labels(dataset, n_ch)
        col_names: list[str] = []
        cols: list[np.ndarray] = []
        for c_idx, ch in enumerate(ch_names):
            for rname, rmat in ratio_specs:
                col_names.append(f"{ch}__ratio__{rname}")
                col_v = np.where(finite_mask[:, c_idx], rmat[:, c_idx], np.nan)
                cols.append(col_v)

        mat = np.ascontiguousarray(np.stack(cols, axis=1), dtype=np.float64) if cols else np.zeros((n_ep, 0), dtype=np.float64)
        return ExtractedFeatures(
            extractor_id=self.metadata.extractor_id,
            matrix=mat,
            feature_names=tuple(col_names),
            families=tuple("ratios" for _ in col_names),
            params={"ratios": [r[0] for r in ratio_specs]},
            learns_from_data=False,
        )
