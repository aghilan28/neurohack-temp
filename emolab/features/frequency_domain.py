"""Deterministic frequency-domain (Welch PSD, band power, spectral entropy, DE) extractor."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydField
from scipy.signal import welch

from emolab.contracts import EEGDataset, RepresentationType

from .base import BaseFeatureExtractor, ExtractedFeatures, ExtractorMetadata
from .exceptions import FeatureExtractionError

_DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


class PSDConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    window: str = "hann"
    nperseg: Optional[int] = PydField(default=None, ge=4)
    noverlap: Optional[int] = PydField(default=None, ge=0)
    nfft: Optional[int] = PydField(default=None, ge=4)
    detrend: str | bool = "constant"
    scaling: str = "density"


def _integrate_trapz(y: np.ndarray, x: np.ndarray, *, axis: int = -1) -> np.ndarray:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)


def _channel_labels(dataset: EEGDataset, n_ch: int) -> tuple[str, ...]:
    if dataset.channels and len(dataset.channels) == n_ch:
        return tuple(ch.original_label for ch in dataset.channels)
    return tuple(f"ch{i}" for i in range(n_ch))


class FrequencyDomainExtractor(BaseFeatureExtractor):
    """Extracts Welch PSD band powers, relative power, peak freq, spectral entropy, and Gaussian DE."""

    metadata = ExtractorMetadata(
        extractor_id="frequency_domain",
        supported_representations=(RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG),
        requires_sfreq=True,
        requires_channels=False,
        learns_from_data=False,
        description="Welch PSD band powers, spectral entropy, peak frequency, and Gaussian DE",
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
        if not bands:
            raise FeatureExtractionError("bands_hz cannot be empty")
        for bname, (lo, hi) in bands.items():
            if lo < 0 or hi <= lo or hi > nyq:
                raise FeatureExtractionError(
                    f"Invalid frequency band {bname!r}=({lo}, {hi}) for Nyquist={nyq} Hz"
                )

        include_de = bool(cfg.get("include_differential_entropy", True))
        include_spec_ent = bool(cfg.get("include_spectral_entropy", True))
        include_peak_freq = bool(cfg.get("include_peak_frequency", True))
        psd_cfg = PSDConfig.model_validate(cfg.get("psd", {}))

        arr = np.asarray(dataset.data, dtype=np.float64)
        if dataset.representation_type == RepresentationType.CONTINUOUS_EEG:
            arr = arr[None, :, :]
        n_ep, n_ch, n_samp = arr.shape
        nperseg = min(psd_cfg.nperseg or min(256, n_samp), n_samp)
        if nperseg < 4:
            raise FeatureExtractionError(f"Signal length {n_samp} too short for Welch PSD (need >= 4)")
        noverlap = psd_cfg.noverlap if psd_cfg.noverlap is not None else nperseg // 2
        if noverlap >= nperseg:
            raise FeatureExtractionError(f"noverlap ({noverlap}) must be < nperseg ({nperseg})")

        ch_names = _channel_labels(dataset, n_ch)
        col_names: list[str] = []
        for ch in ch_names:
            for bname in bands:
                col_names.append(f"{ch}__freq__abs_power__{bname}")
                col_names.append(f"{ch}__freq__rel_power__{bname}")
            if include_peak_freq:
                col_names.append(f"{ch}__freq__peak_freq")
            if include_spec_ent:
                col_names.append(f"{ch}__freq__spectral_entropy")
            if include_de:
                col_names.append(f"{ch}__freq__differential_entropy")

        total_lo = min(lo for lo, _ in bands.values())
        total_hi = max(hi for _, hi in bands.values())

        finite_mask = np.isfinite(arr).all(axis=-1)
        with np.errstate(all="ignore"):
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
            tot_mask = (freqs >= total_lo) & (freqs <= total_hi)
            tot_power = (
                _integrate_trapz(psd[..., tot_mask], freqs[tot_mask], axis=-1)
                if tot_mask.sum() >= 2
                else np.sum(psd[..., tot_mask], axis=-1)
            )

            per_ch_cols: list[np.ndarray] = []
            for _bname, (lo, hi) in bands.items():
                bmask = (freqs >= lo) & (freqs <= hi)
                if bmask.sum() == 0:
                    nan_col = np.full((n_ep, n_ch), np.nan, dtype=np.float64)
                    per_ch_cols.extend([nan_col, nan_col])
                    continue
                bp = (
                    _integrate_trapz(psd[..., bmask], freqs[bmask], axis=-1)
                    if bmask.sum() >= 2
                    else np.sum(psd[..., bmask], axis=-1)
                )
                rp = np.where(tot_power > 0.0, bp / tot_power, np.nan)
                per_ch_cols.extend([bp, rp])

            if include_peak_freq:
                if tot_mask.any():
                    sub_f = freqs[tot_mask]
                    sub_p = psd[..., tot_mask]
                    pf = np.where(np.max(sub_p, axis=-1) > 0.0, sub_f[np.argmax(sub_p, axis=-1)], np.nan)
                else:
                    pf = np.full((n_ep, n_ch), np.nan, dtype=np.float64)
                per_ch_cols.append(pf)

            if include_spec_ent:
                sub_p = psd[..., tot_mask]
                p_sum = np.sum(sub_p, axis=-1, keepdims=True)
                if sub_p.shape[-1] < 2:
                    se = np.full((n_ep, n_ch), np.nan, dtype=np.float64)
                else:
                    p_norm = np.where(p_sum > 0.0, sub_p / p_sum, 0.0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        log_p = np.where(p_norm > 0.0, p_norm * np.log2(p_norm), 0.0)
                    se = np.where(p_sum[..., 0] > 0.0, -np.sum(log_p, axis=-1) / math.log2(sub_p.shape[-1]), np.nan)
                per_ch_cols.append(se)

            if include_de:
                var_val = np.var(arr, axis=-1)
                de = np.where(var_val > 0.0, 0.5 * np.log(2.0 * np.pi * np.e * var_val), np.nan)
                per_ch_cols.append(de)

        stacked = np.stack(per_ch_cols, axis=-1)
        stacked = np.where(finite_mask[..., None], stacked, np.nan)
        mat = np.ascontiguousarray(stacked.reshape(n_ep, -1), dtype=np.float64)
        return ExtractedFeatures(
            extractor_id=self.metadata.extractor_id,
            matrix=mat,
            feature_names=tuple(col_names),
            params={
                "sfreq_hz": sfreq,
                "bands_hz": bands,
                "psd": psd_cfg.model_dump(),
                "nperseg": nperseg,
                "noverlap": noverlap,
                "de_assumption": "gaussian",
            },
            learns_from_data=False,
        )
