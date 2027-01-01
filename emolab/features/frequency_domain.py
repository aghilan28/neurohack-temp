"""Deterministic frequency-domain (Welch PSD, log band power, spectral entropy, per-band DE) extractor."""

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
    """Extracts Welch PSD log band powers, relative power, peak freq, spectral entropy, and per-band DE."""

    metadata = ExtractorMetadata(
        extractor_id="frequency_domain",
        supported_representations=(RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG),
        requires_sfreq=True,
        requires_channels=False,
        learns_from_data=False,
        description="Welch PSD log band powers, spectral entropy, peak frequency, and per-band Gaussian DE",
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

        power_rep = str(cfg.get("power_representation", "both")).lower()
        if power_rep not in {"both", "log_power", "de"}:
            raise FeatureExtractionError(f"Unsupported power_representation={power_rep!r}; expected 'both', 'log_power', or 'de'")
        include_abs_rel = power_rep in {"both", "log_power"}
        include_de = bool(cfg.get("include_differential_entropy", power_rep in {"both", "de"}))
        if power_rep == "log_power":
            include_de = False
        de_mode = str(cfg.get("de_mode", "per_band" if include_de else "off"))
        log_transform = bool(cfg.get("log_transform", True))
        log_eps = float(cfg.get("log_eps", 1e-12))
        include_spec_ent = bool(cfg.get("include_spectral_entropy", True))
        include_peak_freq = bool(cfg.get("include_peak_frequency", True))
        psd_cfg = PSDConfig.model_validate(cfg.get("psd", {}))
        psd_cache = cfg.get("_psd_cache")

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
        col_families: list[str] = []
        for ch in ch_names:
            for bname in bands:
                if include_abs_rel:
                    col_names.append(f"{ch}__freq__abs_power__{bname}")
                    col_families.append("log_power")
                    col_names.append(f"{ch}__freq__rel_power__{bname}")
                    col_families.append("rel_power")
                if de_mode == "per_band":
                    col_names.append(f"{ch}__freq__de__{bname}")
                    col_families.append("de")
            if include_peak_freq:
                col_names.append(f"{ch}__freq__peak_freq")
                col_families.append("log_power")
            if include_spec_ent:
                col_names.append(f"{ch}__freq__spectral_entropy")
                col_families.append("spec_ent")
            if de_mode == "broadband":
                col_names.append(f"{ch}__freq__de_broadband")
                col_families.append("de")

        total_lo = min(lo for lo, _ in bands.values())
        total_hi = max(hi for _, hi in bands.values())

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
                    if include_abs_rel:
                        per_ch_cols.extend([nan_col, nan_col])
                    if de_mode == "per_band":
                        per_ch_cols.append(nan_col)
                    continue
                bp = (
                    _integrate_trapz(psd[..., bmask], freqs[bmask], axis=-1)
                    if bmask.sum() >= 2
                    else np.sum(psd[..., bmask], axis=-1)
                )
                bp_safe = np.maximum(bp, log_eps)
                if include_abs_rel:
                    bp_out = np.log10(bp_safe) if log_transform else bp
                    rp = np.where(tot_power > 0.0, bp / tot_power, np.nan)
                    per_ch_cols.extend([bp_out, rp])
                if de_mode == "per_band":
                    per_ch_cols.append(0.5 * np.log(2.0 * np.pi * np.e * bp_safe))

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

            if de_mode == "broadband":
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
            families=tuple(col_families),
            params={
                "sfreq_hz": sfreq,
                "bands_hz": bands,
                "psd": psd_cfg.model_dump(),
                "nperseg": nperseg,
                "noverlap": noverlap,
                "log_transform": log_transform,
                "de_mode": de_mode,
                "de_assumption": "gaussian",
            },
            learns_from_data=False,
        )
