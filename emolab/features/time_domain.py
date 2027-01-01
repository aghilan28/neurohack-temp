"""Deterministic per-sample time-domain EEG feature extractor."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from emolab.contracts import EEGDataset, RepresentationType

from .base import BaseFeatureExtractor, ExtractedFeatures, ExtractorMetadata
from .exceptions import FeatureExtractionError

_ALL_TIME_FEATURES = (
    "mean",
    "var",
    "std",
    "rms",
    "skew",
    "kurtosis",
    "zcr",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
)

_ANALYTIC_DUPLICATES: dict[str, str] = {
    "mean": "identically ~0 after high-pass filtering",
    "rms": "== std when mean ~ 0",
    "hjorth_activity": "== var by definition",
}


def _channel_labels(dataset: EEGDataset, n_ch: int) -> tuple[str, ...]:
    if dataset.channels and len(dataset.channels) == n_ch:
        return tuple(ch.original_label for ch in dataset.channels)
    return tuple(f"ch{i}" for i in range(n_ch))


class TimeDomainExtractor(BaseFeatureExtractor):
    """Extracts per-channel time-domain and Hjorth features without global fitting."""

    metadata = ExtractorMetadata(
        extractor_id="time_domain",
        supported_representations=(RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG),
        requires_sfreq=False,
        requires_channels=False,
        learns_from_data=False,
        description="Deterministic per-channel statistical, ZCR, and Hjorth features",
    )

    def extract(
        self,
        dataset: EEGDataset,
        config: Optional[dict[str, Any]] = None,
    ) -> ExtractedFeatures:
        self.check_compatibility(dataset)
        cfg = config or {}
        raw_feats = tuple(cfg.get("features", _ALL_TIME_FEATURES))
        for f in raw_feats:
            if f not in _ALL_TIME_FEATURES:
                raise FeatureExtractionError(f"Unsupported time-domain feature: {f!r}")

        drop_redundant = bool(cfg.get("drop_redundant", True))
        dropped: dict[str, str] = {}
        if drop_redundant:
            has_std = "std" in raw_feats
            has_var = "var" in raw_feats
            kept: list[str] = []
            for f in raw_feats:
                if f == "mean":
                    dropped[f] = _ANALYTIC_DUPLICATES[f]
                    continue
                if f in {"rms", "hjorth_activity"} and (has_std or has_var):
                    dropped[f] = _ANALYTIC_DUPLICATES[f]
                    continue
                if f == "var" and has_std:
                    dropped[f] = "== std**2 (monotone duplicate of std)"
                    continue
                kept.append(f)
            feats = tuple(kept) if kept else raw_feats
        else:
            feats = raw_feats

        arr = np.asarray(dataset.data, dtype=np.float64)
        if dataset.representation_type == RepresentationType.CONTINUOUS_EEG:
            arr = arr[None, :, :]  # (1, C, T)

        n_ep, n_ch, n_samp = arr.shape
        if n_samp < 3 and any(f.startswith("hjorth_") for f in feats):
            raise FeatureExtractionError(f"Signal length {n_samp} too short for Hjorth features (need >= 3)")
        ch_names = _channel_labels(dataset, n_ch)
        col_names = tuple(f"{ch}__time__{f}" for ch in ch_names for f in feats)
        col_families = tuple(
            ("hjorth" if f.startswith("hjorth_") else "moments")
            for _ in ch_names
            for f in feats
        )

        finite_mask = np.isfinite(arr).all(axis=-1)
        with np.errstate(all="ignore"):
            mean_v = np.mean(arr, axis=-1)
            var_v = np.var(arr, axis=-1)
            std_v = np.sqrt(var_v)
            dx = np.diff(arr, axis=-1) if n_samp >= 2 else np.zeros((n_ep, n_ch, 0), dtype=np.float64)
            var_dx = np.var(dx, axis=-1) if n_samp >= 2 else np.zeros((n_ep, n_ch), dtype=np.float64)

            cols: list[np.ndarray] = []
            for f in feats:
                if f == "mean":
                    cols.append(mean_v)
                elif f == "var":
                    cols.append(var_v)
                elif f == "std":
                    cols.append(std_v)
                elif f == "rms":
                    cols.append(np.sqrt(np.mean(arr * arr, axis=-1)))
                elif f == "skew":
                    if n_samp < 3:
                        cols.append(np.full((n_ep, n_ch), np.nan, dtype=np.float64))
                    else:
                        d = arr - mean_v[..., None]
                        m2 = np.mean(d * d, axis=-1)
                        m3 = np.mean(d * d * d, axis=-1)
                        del d
                        g1 = m3 / np.power(m2, 1.5)
                        bias_corr = np.sqrt(n_samp * (n_samp - 1.0)) / (n_samp - 2.0)
                        cols.append(np.where(std_v > 0.0, bias_corr * g1, np.nan))
                elif f == "kurtosis":
                    if n_samp < 4:
                        cols.append(np.full((n_ep, n_ch), np.nan, dtype=np.float64))
                    else:
                        d = arr - mean_v[..., None]
                        d2 = d * d
                        del d
                        m2 = np.mean(d2, axis=-1)
                        m4 = np.mean(d2 * d2, axis=-1)
                        del d2
                        g2_biased = (m4 / (m2 * m2)) - 3.0
                        k_corr = ((n_samp - 1.0) / ((n_samp - 2.0) * (n_samp - 3.0))) * ((n_samp + 1.0) * g2_biased + 6.0)
                        cols.append(np.where(std_v > 0.0, k_corr, np.nan))
                elif f == "zcr":
                    if n_samp < 2:
                        cols.append(np.full((n_ep, n_ch), np.nan, dtype=np.float64))
                    else:
                        signs = np.signbit(arr)
                        cols.append(np.sum(signs[..., :-1] != signs[..., 1:], axis=-1) / (n_samp - 1))
                elif f == "hjorth_activity":
                    cols.append(var_v)
                elif f == "hjorth_mobility":
                    cols.append(np.where(var_v > 0.0, np.sqrt(var_dx / var_v), np.nan))
                elif f == "hjorth_complexity":
                    if n_samp < 3:
                        cols.append(np.full((n_ep, n_ch), np.nan, dtype=np.float64))
                    else:
                        ddx = np.diff(dx, axis=-1)
                        var_ddx = np.var(ddx, axis=-1)
                        mob_x = np.sqrt(var_dx / var_v)
                        mob_dx = np.sqrt(var_ddx / var_dx)
                        cols.append(np.where((var_v > 0.0) & (var_dx > 0.0), mob_dx / mob_x, np.nan))

        stacked = np.stack(cols, axis=-1)
        stacked = np.where(finite_mask[..., None], stacked, np.nan)
        mat = np.ascontiguousarray(stacked.reshape(n_ep, -1), dtype=np.float64)
        return ExtractedFeatures(
            extractor_id=self.metadata.extractor_id,
            matrix=mat,
            feature_names=col_names,
            families=col_families,
            params={"features": list(feats), "dropped_columns": dropped},
            learns_from_data=False,
        )
