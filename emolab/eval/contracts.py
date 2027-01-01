"""Canonical evaluation-result contracts normalizing Phase 7 & Phase 8 outputs."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, field_serializer, field_validator, model_validator

from emolab.splits import PermittedClaim

from .exceptions import MetricValidationError


class FoldEvaluationRecord(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    fold_id: int
    sample_ids: tuple[str, ...]
    group_ids: tuple[str, ...] = ()
    stimulus_ids: tuple[str, ...] = ()
    parent_trial_ids: tuple[Optional[str], ...] = ()
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: Optional[np.ndarray] = None

    @field_validator("y_true", "y_pred", "y_proba", mode="before")
    @classmethod
    def _coerce_ndarray(cls, v: Any) -> Any:
        if v is None or isinstance(v, np.ndarray):
            return v
        return np.asarray(v)

    @field_serializer("y_true", "y_pred", "y_proba")
    def _serialize_ndarray(self, v: Optional[np.ndarray]) -> Any:
        return v.tolist() if v is not None else None

    @model_validator(mode="after")
    def _validate_alignment(self) -> "FoldEvaluationRecord":
        n = len(self.sample_ids)
        if len(self.y_true) != n or len(self.y_pred) != n:
            raise MetricValidationError(
                f"Fold {self.fold_id} length mismatch: sample_ids={n}, y_true={len(self.y_true)}, y_pred={len(self.y_pred)}"
            )
        if self.group_ids and len(self.group_ids) != n:
            raise MetricValidationError(f"Fold {self.fold_id}: group_ids length ({len(self.group_ids)}) != {n}")
        if self.stimulus_ids and len(self.stimulus_ids) != n:
            raise MetricValidationError(f"Fold {self.fold_id}: stimulus_ids length ({len(self.stimulus_ids)}) != {n}")
        if self.y_proba is not None and self.y_proba.shape[0] != n:
            raise MetricValidationError(f"Fold {self.fold_id}: y_proba rows ({self.y_proba.shape[0]}) != {n}")
        return self


class ModelEvaluationBundle(BaseModel):
    """Unified evaluation bundle across Classical, Riemannian, and Deep-Learning models."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    run_id: str
    dataset_id: str
    dataset_fingerprint: str
    config_fingerprint: str = ""
    model_id: str
    model_family: str
    representation: str
    protocol_id: str
    class_names: tuple[str, ...]
    seed: int = 42
    permitted_claim: PermittedClaim
    folds: tuple[FoldEvaluationRecord, ...]
    model_params: dict[str, Any] = {}
    is_repeated_split: bool = False

    @model_validator(mode="after")
    def _validate_folds(self) -> "ModelEvaluationBundle":
        if not self.folds:
            raise MetricValidationError("ModelEvaluationBundle requires at least 1 fold")
        return self

    @property
    def has_repeated_samples(self) -> bool:
        sids = [s for f in self.folds for s in f.sample_ids]
        return len(sids) != len(set(sids))

    def pooled_arrays(self) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], tuple[str, ...], tuple[str, ...]]:
        """Return concatenated fold ``(y_true, y_pred, y_proba, sample_ids, group_ids)``."""
        yt = np.concatenate([f.y_true for f in self.folds])
        yp = np.concatenate([f.y_pred for f in self.folds])
        has_proba = all(f.y_proba is not None for f in self.folds)
        ypr = np.vstack([f.y_proba for f in self.folds]) if has_proba else None
        sids = tuple(s for f in self.folds for s in f.sample_ids)
        if not self.permitted_claim.exploratory_only and any(not f.group_ids for f in self.folds):
            raise MetricValidationError(
                "Genuine group_ids are required on every fold for non-exploratory evaluation; "
                "cannot fabricate groups from sample_ids"
            )
        gids = tuple(g for f in self.folds for g in (f.group_ids if f.group_ids else f.sample_ids))
        return yt, yp, ypr, sids, gids
