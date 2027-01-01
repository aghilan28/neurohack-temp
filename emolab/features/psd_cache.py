"""Shared Welch PSD cache for chunked spectral feature extraction (PERF-03)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import welch


@dataclass(frozen=True)
class PSDCache:
    """Immutable Welch PSD result shared across extractors within a chunk."""

    freqs: np.ndarray
    psd: np.ndarray
    sfreq: float
    nperseg: int
    noverlap: int


def compute_psd_cache(
    arr: np.ndarray,
    sfreq: float,
    psd_cfg: Any,
) -> PSDCache:
    """Compute Welch PSD once for a ``(n_ep, n_ch, n_samp)`` array."""
    n_samp = arr.shape[-1]
    nperseg = min(psd_cfg.nperseg or min(256, n_samp), n_samp)
    noverlap = psd_cfg.noverlap if psd_cfg.noverlap is not None else nperseg // 2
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
    return PSDCache(
        freqs=freqs,
        psd=psd,
        sfreq=float(sfreq),
        nperseg=int(nperseg),
        noverlap=int(noverlap),
    )
