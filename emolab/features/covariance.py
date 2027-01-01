"""Covariance and SPD representation engine for Riemannian learning (Path B)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydField
from sklearn.covariance import EmpiricalCovariance, OAS, ShrunkCovariance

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
    riemannian_usable: bool = False
    invalid_indices: tuple[int, ...] = ()


def _validate_spd(mat: np.ndarray, cond_threshold: float) -> tuple[SPDValidationStatus, float, float]:
    if not np.isfinite(mat).all():
        return SPDValidationStatus.INVALID, float("nan"), float("nan")
    if not np.allclose(mat, mat.T, atol=1e-10):
        return SPDValidationStatus.INVALID, float("nan"), float("nan")
    eigvals = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    min_ev = float(np.min(eigvals))
    max_ev = float(np.max(eigvals))
    neg_tol = max(1e-18, 1e-10 * max(0.0, max_ev))
    pos_tol = max(1e-18, 1e-12 * max(0.0, max_ev))
    if min_ev < -neg_tol:
        return SPDValidationStatus.INVALID, min_ev, float("inf")
    if min_ev <= pos_tol or max_ev <= 0.0:
        return SPDValidationStatus.POSITIVE_SEMIDEFINITE, min_ev, float("inf")
    cond = max_ev / min_ev
    if cond > cond_threshold:
        return SPDValidationStatus.ILL_CONDITIONED, min_ev, float(cond)
    return SPDValidationStatus.POSITIVE_DEFINITE, min_ev, float(cond)


def _validate_spd_batch(mats: np.ndarray, cond_threshold: float) -> tuple[tuple[SPDValidationStatus, ...], tuple[float, ...], tuple[float, ...]]:
    n_ep = mats.shape[0]
    finite_mask = np.isfinite(mats).all(axis=(1, 2))
    sym_mask = np.abs(mats - mats.transpose(0, 2, 1)).max(axis=(1, 2)) <= 1e-10
    valid_in = finite_mask & sym_mask

    statuses: list[SPDValidationStatus] = [SPDValidationStatus.INVALID] * n_ep
    min_evs: list[float] = [float("nan")] * n_ep
    conds: list[float] = [float("nan")] * n_ep

    if np.any(valid_in):
        sub = mats[valid_in]
        eigvals = np.linalg.eigvalsh(0.5 * (sub + sub.transpose(0, 2, 1)))
        sub_min = eigvals[:, 0]
        sub_max = eigvals[:, -1]
        neg_tol = np.maximum(1e-18, 1e-10 * np.maximum(0.0, sub_max))
        pos_tol = np.maximum(1e-18, 1e-12 * np.maximum(0.0, sub_max))
        for k, idx in enumerate(np.flatnonzero(valid_in)):
            mn = float(sub_min[k])
            mx = float(sub_max[k])
            min_evs[idx] = mn
            if mn < -float(neg_tol[k]):
                statuses[idx] = SPDValidationStatus.INVALID
                conds[idx] = float("inf")
            elif mn <= float(pos_tol[k]) or mx <= 0.0:
                statuses[idx] = SPDValidationStatus.POSITIVE_SEMIDEFINITE
                conds[idx] = float("inf")
            else:
                c = mx / mn
                conds[idx] = float(c)
                statuses[idx] = (
                    SPDValidationStatus.ILL_CONDITIONED if c > cond_threshold else SPDValidationStatus.POSITIVE_DEFINITE
                )
    return tuple(statuses), tuple(min_evs), tuple(conds)


def _ledoit_wolf_batch(arr: np.ndarray) -> np.ndarray:
    """Vectorized Ledoit-Wolf shrinkage covariance for ``(N, C, T)`` matching sklearn."""
    n_ep, n_ch, n_samp = arr.shape
    xc = arr - np.mean(arr, axis=-1, keepdims=True)
    emp = np.einsum("nct,ndt->ncd", xc, xc) / float(n_samp)
    eye = np.eye(n_ch, dtype=np.float64)[None, :, :]
    mu = np.trace(emp, axis1=1, axis2=2) / float(n_ch)
    xc2 = xc * xc
    beta = np.sum((np.einsum("nct,ndt->ncd", xc2, xc2) / float(n_samp)) - (emp * emp), axis=(1, 2)) / float(n_samp * n_ch)
    delta = np.sum((emp - mu[:, None, None] * eye) ** 2, axis=(1, 2)) / float(n_ch)
    shrink = np.where(delta > 0.0, np.minimum(beta / delta, 1.0), 0.0)
    return (1.0 - shrink)[:, None, None] * emp + (shrink * mu)[:, None, None] * eye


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

        if not np.isfinite(arr).all():
            bad_ep = int(np.flatnonzero(~np.isfinite(arr).all(axis=(1, 2)))[0])
            raise CovarianceValidationError(f"Non-finite values in sample {bad_ep}; cannot estimate covariance")

        est_name = cfg.estimator.lower()
        if est_name == "ledoit_wolf":
            stacked = _ledoit_wolf_batch(arr)
        elif est_name in {"empirical", "oas", "shrunk"}:
            if est_name == "empirical":
                est = EmpiricalCovariance(assume_centered=False)
            elif est_name == "oas":
                est = OAS(assume_centered=False)
            else:
                est = ShrunkCovariance(shrinkage=cfg.shrinkage, assume_centered=False)
            mats = [np.asarray(est.fit(arr[i].T).covariance_, dtype=np.float64) for i in range(n_ep)]
            stacked = np.stack(mats, axis=0)
        else:
            raise CovarianceValidationError(f"Unsupported covariance estimator: {cfg.estimator!r}")

        statuses, min_evs, conds = _validate_spd_batch(stacked, cfg.cond_threshold)
        bad_idx = tuple(i for i, s in enumerate(statuses) if s != SPDValidationStatus.POSITIVE_DEFINITE)
        is_strict_spd = len(bad_idx) == 0
        return CovarianceResult(
            matrices=stacked,
            channel_names=ch_names,
            estimator=cfg.estimator,
            params=cfg.model_dump(),
            spd_statuses=statuses,
            min_eigenvalues=min_evs,
            condition_numbers=conds,
            samples=dataset.samples,
            dataset_id=dataset.identity.dataset_id,
            valid=is_strict_spd,
            riemannian_usable=is_strict_spd,
            invalid_indices=bad_idx,
        )
