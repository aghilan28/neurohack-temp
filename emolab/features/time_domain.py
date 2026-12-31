"""Deterministic per-sample time-domain EEG feature extractor."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.stats import kurtosis, skew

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


def _channel_labels(dataset: EEGDataset, n_ch: int) -> tuple[str, ...]:
    if dataset.channels and len(dataset.channels) == n_ch:
        return tuple(ch.original_label for ch in dataset.channels)
    return tuple(f"ch{i}" for i in range(n_ch))


def _compute_1d(x: np.ndarray, feats: tuple[str, ...]) -> list[float]:
    n = x.size
    if n < 3 and any(f.startswith("hjorth") for f in feats):
        raise FeatureExtractionError(f"Hjorth parameters require >= 3 samples, got {n}")
    if not np.isfinite(x).all():
        return [float("nan")] * len(feats)

    with np.errstate(all="ignore"):
        var_val = float(np.var(x))
        std_val = float(np.std(x))
        dx = np.diff(x) if n >= 2 else np.array([], dtype=np.float64)
        var_dx = float(np.var(dx)) if dx.size else 0.0

        out: list[float] = []
        for f in feats:
            if f == "mean":
                out.append(float(np.mean(x)))
            elif f == "var":
                out.append(var_val)
            elif f == "std":
                out.append(std_val)
            elif f == "rms":
                out.append(float(np.sqrt(np.mean(x ** 2))))
            elif f == "skew":
                out.append(float("nan") if std_val <= 0.0 else float(skew(x, bias=False)))
            elif f == "kurtosis":
                out.append(float("nan") if std_val <= 0.0 else float(kurtosis(x, bias=False)))
            elif f == "zcr":
                if n < 2:
                    out.append(float("nan"))
                else:
                    signs = np.signbit(x)
                    out.append(float(np.sum(signs[:-1] != signs[1:]) / (n - 1)))
            elif f == "hjorth_activity":
                out.append(var_val)
            elif f == "hjorth_mobility":
                out.append(float("nan") if var_val <= 0.0 else float(np.sqrt(var_dx / var_val)))
            elif f == "hjorth_complexity":
                if var_val <= 0.0 or var_dx <= 0.0:
                    out.append(float("nan"))
                else:
                    ddx = np.diff(dx)
                    var_ddx = float(np.var(ddx))
                    mob_x = np.sqrt(var_dx / var_val)
                    mob_dx = np.sqrt(var_ddx / var_dx)
                    out.append(float(mob_dx / mob_x))
            else:
                raise FeatureExtractionError(f"Unknown time-domain feature: {f!r}")
    return out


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
        feats = tuple(cfg.get("features", _ALL_TIME_FEATURES))
        for f in feats:
            if f not in _ALL_TIME_FEATURES:
                raise FeatureExtractionError(f"Unsupported time-domain feature: {f!r}")

        arr = np.asarray(dataset.data, dtype=np.float64)
        if dataset.representation_type == RepresentationType.CONTINUOUS_EEG:
            arr = arr[None, :, :]  # (1, C, T)

        n_ep, n_ch, _ = arr.shape
        ch_names = _channel_labels(dataset, n_ch)
        col_names = tuple(f"{ch}__time__{f}" for ch in ch_names for f in feats)

        rows = []
        for i in range(n_ep):
            row: list[float] = []
            for c in range(n_ch):
                row.extend(_compute_1d(arr[i, c], feats))
            rows.append(row)

        mat = np.asarray(rows, dtype=np.float64)
        return ExtractedFeatures(
            extractor_id=self.metadata.extractor_id,
            matrix=mat,
            feature_names=col_names,
            params={"features": list(feats)},
            learns_from_data=False,
        )
