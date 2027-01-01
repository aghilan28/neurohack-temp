"""Deterministic hemispheric asymmetry (DASM / RASM) EEG feature extractor (ACC-07)."""

from __future__ import annotations

from typing import Any, Optional
import warnings

import numpy as np
from scipy.signal import welch

from emolab.contracts import EEGDataset, RepresentationType

from .base import BaseFeatureExtractor, ExtractedFeatures, ExtractorMetadata
from .exceptions import FeatureExtractionError
from .frequency_domain import _DEFAULT_BANDS, PSDConfig, _integrate_trapz

_HOMOLOGOUS_1020: tuple[tuple[str, str], ...] = (
    ("Fp1", "Fp2"),
    ("F3", "F4"),
    ("F7", "F8"),
    ("FC3", "FC4"),
    ("C3", "C4"),
    ("T7", "T8"),
    ("CP3", "CP4"),
    ("P3", "P4"),
    ("P7", "P8"),
    ("O1", "O2"),
)


def _resolve_homologous_pairs(dataset: EEGDataset) -> tuple[tuple[str, int, int], ...]:
    if not dataset.channels:
        return ()
    by_name: dict[str, int] = {}
    for idx, ch in enumerate(dataset.channels):
        if ch.canonical_label:
            by_name.setdefault(ch.canonical_label.strip().upper(), idx)
        by_name.setdefault(ch.original_label.strip().upper(), idx)

    pairs: list[tuple[str, int, int]] = []
    for left, right in _HOMOLOGOUS_1020:
        li = by_name.get(left.upper())
        ri = by_name.get(right.upper())
        if li is not None and ri is not None and li != ri:
            pairs.append((f"{left}_{right}", li, ri))
    return tuple(pairs)


class HemisphericAsymmetryExtractor(BaseFeatureExtractor):
    """Computes DASM (log P_R - log P_L) and RASM (log P_beta - log P_alpha) per pair."""

    metadata = ExtractorMetadata(
        extractor_id="hemispheric_asymmetry",
        supported_representations=(RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG),
        requires_sfreq=True,
        requires_channels=False,
        learns_from_data=False,
        description="Log-domain hemispheric differential asymmetry (DASM) and rational asymmetry (RASM)",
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
        n_ep, _, n_samp = arr.shape

        pairs = _resolve_homologous_pairs(dataset)
        if not pairs:
            warnings.warn(
                "HemisphericAsymmetryExtractor: no homologous pairs resolved from montage; emitting 0 asymmetry columns",
                UserWarning,
                stacklevel=2,
            )
            return ExtractedFeatures(
                extractor_id=self.metadata.extractor_id,
                matrix=np.zeros((n_ep, 0), dtype=np.float64),
                feature_names=(),
                families=(),
                params={"resolved_pairs": []},
                learns_from_data=False,
            )

        psd_cfg = PSDConfig.model_validate(cfg.get("psd", {}))
        nperseg = min(psd_cfg.nperseg or min(256, n_samp), n_samp)
        if nperseg < 4:
            raise FeatureExtractionError(f"Signal length {n_samp} too short for asymmetry PSD (need >= 4)")
        noverlap = psd_cfg.noverlap if psd_cfg.noverlap is not None else nperseg // 2
        log_eps = float(cfg.get("log_eps", 1e-12))
        psd_cache = cfg.get("_psd_cache")

        sel_idx = sorted({idx for _, li, ri in pairs for idx in (li, ri)})
        idx_map = {orig_i: k for k, orig_i in enumerate(sel_idx)}

        with np.errstate(all="ignore"):
            if psd_cache is not None:
                freqs = psd_cache.freqs
                psd = psd_cache.psd[:, sel_idx, :]
            else:
                sub_arr = arr[:, sel_idx, :]
                freqs, psd = welch(
                    sub_arr,
                    fs=sfreq,
                    window=psd_cfg.window,
                    nperseg=nperseg,
                    noverlap=noverlap,
                    nfft=psd_cfg.nfft,
                    detrend=psd_cfg.detrend,
                    scaling=psd_cfg.scaling,
                    axis=-1,
                )
            log_bp: dict[str, np.ndarray] = {}
            for bname, (lo, hi) in bands.items():
                bmask = (freqs >= lo) & (freqs <= hi)
                if bmask.sum() >= 2:
                    bp = _integrate_trapz(psd[..., bmask], freqs[bmask], axis=-1)
                elif bmask.sum() == 1:
                    bp = np.sum(psd[..., bmask], axis=-1)
                else:
                    bp = np.full((n_ep, len(sel_idx)), np.nan, dtype=np.float64)
                log_bp[bname] = np.log(np.maximum(bp, log_eps))

        col_names: list[str] = []
        col_fams: list[str] = []
        cols: list[np.ndarray] = []

        for pair_name, li, ri in pairs:
            lk, rk = idx_map[li], idx_map[ri]
            for bname in bands:
                col_names.append(f"{pair_name}__dasm__{bname}")
                col_fams.append("dasm")
                cols.append(log_bp[bname][:, rk] - log_bp[bname][:, lk])
            if "beta" in log_bp and "alpha" in log_bp:
                col_names.append(f"{pair_name}__rasm__beta_alpha")
                col_fams.append("rasm")
                r_ratio = log_bp["beta"][:, rk] - log_bp["alpha"][:, rk]
                l_ratio = log_bp["beta"][:, lk] - log_bp["alpha"][:, lk]
                cols.append(r_ratio - l_ratio)

        mat = np.ascontiguousarray(np.stack(cols, axis=1), dtype=np.float64) if cols else np.zeros((n_ep, 0), dtype=np.float64)
        return ExtractedFeatures(
            extractor_id=self.metadata.extractor_id,
            matrix=mat,
            feature_names=tuple(col_names),
            families=tuple(col_fams),
            params={"resolved_pairs": [p[0] for p in pairs]},
            learns_from_data=False,
        )
