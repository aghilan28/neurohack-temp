"""Covariance and SPD representation engine for Riemannian learning (Path B)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydField
from sklearn.covariance import EmpiricalCovariance, LedoitWolf, OAS, ShrunkCovariance

from emolab.contracts import EEGDataset, RepresentationType, SampleRef

from .exceptions import CovarianceValidationError


class SPDValidationStatus(str, Enum):
    POSITIVE_DEFINITE = "positive_definite"
    POSITIVE_SEMIDEFINITE = "positive_semidefinite"
    ILL_CONDITIONED = "ill_conditioned"
    INVALID = "invalid"


class CovarianceConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    estimator: str = "ledoit_wolf"  # empirical | ledoit_wolf | oas | shrunk
    shrinkage: float = PydField(default=0.1, ge=0.0, le=1.0)
    cond_threshold: float = PydField(default=1e10, gt=0.0)


@dataclass(frozen=True)
class CovarianceResult:
    matrices: np.ndarray  # (n_samples, n_channels, n_channels)
    channel_names: tuple[str, ...]
    estimator: str
    params: dict[str, Any]
    spd_statuses: tuple[SPDValidationStatus, ...]
    min_eigenvalues: tuple[float, ...]
    condition_numbers: tuple[float, ...]
    samples: tuple[SampleRef, ...]
    dataset_id: str
    valid: bool


def _validate_spd(mat: np.ndarray, cond_threshold: float) -> tuple[SPDValidationStatus, float, float]:
    if not np.isfinite(mat).all():
        return SPDValidationStatus.INVALID, float("nan"), float("nan")
    if not np.allclose(mat, mat.T, atol=1e-10):
        return SPDValidationStatus.INVALID, float("nan"), float("nan")
    eigvals = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    min_ev = float(np.min(eigvals))
    max_ev = float(np.max(eigvals))
    if min_ev < -1e-10:
        return SPDValidationStatus.INVALID, min_ev, float("inf")
    if min_ev <= 1e-12:
        return SPDValidationStatus.POSITIVE_SEMIDEFINITE, min_ev, float("inf")
    cond = max_ev / min_ev
    if cond > cond_threshold:
        return SPDValidationStatus.ILL_CONDITIONED, min_ev, float(cond)
    return SPDValidationStatus.POSITIVE_DEFINITE, min_ev, float(cond)


class CovarianceExtractor:
    """Computes per-sample SPD covariance matrices (no global reference point)."""

    def extract(
        self,
        dataset: EEGDataset,
        config: Optional[CovarianceConfig] = None,
    ) -> CovarianceResult:
        if dataset.representation_type not in (RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG):
            raise CovarianceValidationError(
                f"Covariance extraction requires continuous_eeg or epoched_eeg, got {dataset.representation_type.value}"
            )

        cfg = config or CovarianceConfig()
        arr = np.asarray(dataset.data, dtype=np.float64)
        if dataset.representation_type == RepresentationType.CONTINUOUS_EEG:
            arr = arr[None, :, :]

        n_ep, n_ch, n_samp = arr.shape
        if n_samp < 2 or n_ch < 2:
            raise CovarianceValidationError(
                f"Covariance requires >= 2 channels and >= 2 samples, got shape {arr.shape}"
            )

        ch_names = (
            tuple(ch.original_label for ch in dataset.channels)
            if dataset.channels and len(dataset.channels) == n_ch
            else tuple(f"ch{i}" for i in range(n_ch))
        )

        mats: list[np.ndarray] = []
        statuses: list[SPDValidationStatus] = []
        min_evs: list[float] = []
        conds: list[float] = []

        for i in range(n_ep):
            X_tc = arr[i].T  # (n_samples, n_channels)
            if not np.isfinite(X_tc).all():
                raise CovarianceValidationError(f"Non-finite values in sample {i}; cannot estimate covariance")

            est_name = cfg.estimator.lower()
            if est_name == "empirical":
                est = EmpiricalCovariance(assume_centered=False)
            elif est_name == "ledoit_wolf":
                est = LedoitWolf(assume_centered=False)
            elif est_name == "oas":
                est = OAS(assume_centered=False)
            elif est_name == "shrunk":
                est = ShrunkCovariance(shrinkage=cfg.shrinkage, assume_centered=False)
            else:
                raise CovarianceValidationError(f"Unsupported covariance estimator: {cfg.estimator!r}")

            est.fit(X_tc)
            cov = np.asarray(est.covariance_, dtype=np.float64)
            st, min_ev, cond = _validate_spd(cov, cfg.cond_threshold)
            mats.append(cov)
            statuses.append(st)
            min_evs.append(min_ev)
            conds.append(cond)

        valid = all(s != SPDValidationStatus.INVALID for s in statuses)
        return CovarianceResult(
            matrices=np.stack(mats, axis=0),
            channel_names=ch_names,
            estimator=cfg.estimator,
            params=cfg.model_dump(),
            spd_statuses=tuple(statuses),
            min_eigenvalues=tuple(min_evs),
            condition_numbers=tuple(conds),
            samples=dataset.samples,
            dataset_id=dataset.identity.dataset_id,
            valid=valid,
        )
