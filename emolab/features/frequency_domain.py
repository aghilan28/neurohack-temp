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


def _integrate_trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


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

        rows: list[list[float]] = []
        for i in range(n_ep):
            row: list[float] = []
            for c in range(n_ch):
                x = arr[i, c]
                if not np.isfinite(x).all():
                    row.extend([float("nan")] * (len(bands) * 2 + int(include_peak_freq) + int(include_spec_ent) + int(include_de)))
                    continue

                with np.errstate(all="ignore"):
                    freqs, psd = welch(
                        x,
                        fs=sfreq,
                        window=psd_cfg.window,
                        nperseg=nperseg,
                        noverlap=noverlap,
                        nfft=psd_cfg.nfft,
                        detrend=psd_cfg.detrend,
                        scaling=psd_cfg.scaling,
                    )
                    tot_mask = (freqs >= total_lo) & (freqs <= total_hi)
                    tot_power = _integrate_trapz(psd[tot_mask], freqs[tot_mask]) if tot_mask.sum() >= 2 else float(psd[tot_mask].sum())

                    for bname, (lo, hi) in bands.items():
                        bmask = (freqs >= lo) & (freqs <= hi)
                        if bmask.sum() == 0:
                            row.extend([float("nan"), float("nan")])
                            continue
                        bp = _integrate_trapz(psd[bmask], freqs[bmask]) if bmask.sum() >= 2 else float(psd[bmask].sum())
                        rp = (bp / tot_power) if tot_power > 0.0 else float("nan")
                        row.extend([bp, rp])

                    if include_peak_freq:
                        if tot_mask.any() and np.max(psd[tot_mask]) > 0.0:
                            sub_f = freqs[tot_mask]
                            sub_p = psd[tot_mask]
                            row.append(float(sub_f[int(np.argmax(sub_p))]))
                        else:
                            row.append(float("nan"))

                    if include_spec_ent:
                        sub_p = psd[tot_mask]
                        p_sum = float(np.sum(sub_p))
                        if p_sum <= 0.0 or sub_p.size < 2:
                            row.append(float("nan"))
                        else:
                            p_norm = sub_p / p_sum
                            p_nz = p_norm[p_norm > 0]
                            ent = -float(np.sum(p_nz * np.log2(p_nz))) / math.log2(sub_p.size)
                            row.append(ent)

                    if include_de:
                        # Gaussian assumption: DE(X) = 0.5 * ln(2 * pi * e * sigma^2)
                        var_val = float(np.var(x))
                        if var_val <= 0.0:
                            row.append(float("nan"))
                        else:
                            row.append(0.5 * math.log(2.0 * math.pi * math.e * var_val))
            rows.append(row)

        mat = np.asarray(rows, dtype=np.float64)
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
