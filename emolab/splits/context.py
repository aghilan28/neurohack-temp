"""FoldContext and guard_fit() enforcing strict training-only access."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from emolab.tracking import hash_obj, short_id

from .boundary import SplitBoundary
from .exceptions import FitAuthorizationError
from .ledger import FitLedger, FitLedgerEntry, OperationCategory


@dataclass(frozen=True)
class GuardedTrainData:
    """Training-only slice exposed inside ``FoldContext.guard_fit()``."""

    fit_id: str
    X_train: np.ndarray
    y_train: Optional[np.ndarray]
    train_indices: tuple[int, ...]
    fold_id: int


class FoldContext:
    """Fold-scoped execution context governing all stateful fit operations."""

    def __init__(
        self,
        boundary: SplitBoundary,
        ledger: Optional[FitLedger] = None,
        *,
        dataset_fingerprint: str = "",
        config_fingerprint: str = "",
    ) -> None:
        self.boundary = boundary
        self.ledger = ledger or FitLedger()
        self.dataset_fingerprint = dataset_fingerprint
        self.config_fingerprint = config_fingerprint
        self._active = True

    def authorize_fit(
        self,
        *,
        component_name: str,
        operation_category: OperationCategory,
        sample_indices: tuple[int, ...] | list[int] | np.ndarray,
        fold_id: Optional[int] = None,
    ) -> FitLedgerEntry:
        """Verify that ``sample_indices`` lie strictly inside ``boundary.train_indices``."""
        idx_tuple = tuple(int(i) for i in sample_indices)
        idx_set = set(idx_tuple)
        train_set = set(self.boundary.train_indices)
        held_out_set = set(self.boundary.test_indices) | set(self.boundary.val_indices)

        fit_id = short_id("fit", {
            "exp": self.boundary.experiment_id,
            "fold": self.boundary.fold_id,
            "comp": component_name,
            "n": len(self.ledger.entries),
        })
        sample_fp = hash_obj(sorted(idx_tuple))

        def _reject(reason: str) -> FitAuthorizationError:
            self.ledger.record(FitLedgerEntry(
                fit_id=fit_id,
                component_name=component_name,
                operation_category=operation_category,
                experiment_id=self.boundary.experiment_id,
                protocol_id=self.boundary.protocol_id,
                fold_id=self.boundary.fold_id,
                train_sample_fingerprint=sample_fp,
                config_fingerprint=self.config_fingerprint,
                dataset_fingerprint=self.dataset_fingerprint,
                authorized=False,
                executed=False,
                reason=reason,
            ))
            return FitAuthorizationError(reason, context={"component": component_name, "fold_id": self.boundary.fold_id})

        if not self._active:
            raise _reject("FoldContext is inactive")
        if fold_id is not None and fold_id != self.boundary.fold_id:
            raise _reject(f"FoldContext mismatch: expected fold {self.boundary.fold_id}, got {fold_id}")
        if not idx_set:
            raise _reject("Cannot fit on empty sample_indices")
        if idx_set & held_out_set:
            raise _reject(
                f"Leakage detected in {component_name!r}: held-out val/test indices {sorted(idx_set & held_out_set)} included in fit"
            )
        if not idx_set.issubset(train_set):
            raise _reject(
                f"Unauthorized indices {sorted(idx_set - train_set)} outside train_indices in {component_name!r}"
            )

        entry = FitLedgerEntry(
            fit_id=fit_id,
            component_name=component_name,
            operation_category=operation_category,
            experiment_id=self.boundary.experiment_id,
            protocol_id=self.boundary.protocol_id,
            fold_id=self.boundary.fold_id,
            train_sample_fingerprint=sample_fp,
            train_sample_fingerprint_indices=idx_tuple,
            config_fingerprint=self.config_fingerprint,
            dataset_fingerprint=self.dataset_fingerprint,
            authorized=True,
            executed=False,
            reason="authorized",
        )
        self.ledger.record(entry)
        return entry

    @contextmanager
    def guard_fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        *,
        sample_indices: Optional[tuple[int, ...] | list[int] | np.ndarray] = None,
        component_name: str,
        operation_category: OperationCategory = OperationCategory.LEARNED_TRANSFORM,
        fold_id: Optional[int] = None,
    ) -> Iterator[GuardedTrainData]:
        """Context manager authorizing and slicing strictly train-only data."""
        indices = tuple(int(i) for i in (sample_indices if sample_indices is not None else self.boundary.train_indices))
        entry = self.authorize_fit(
            component_name=component_name,
            operation_category=operation_category,
            sample_indices=indices,
            fold_id=fold_id,
        )
        X_tr = X[list(indices)]
        y_tr = y[list(indices)] if y is not None else None
        yield GuardedTrainData(
            fit_id=entry.fit_id,
            X_train=X_tr,
            y_train=y_tr,
            train_indices=indices,
            fold_id=self.boundary.fold_id,
        )
        self.ledger.mark_executed(entry.fit_id)

    @contextmanager
    def guard_indices(
        self,
        *,
        sample_indices: Optional[tuple[int, ...] | list[int] | np.ndarray] = None,
        component_name: str,
        operation_category: OperationCategory = OperationCategory.LEARNED_TRANSFORM,
        fold_id: Optional[int] = None,
    ) -> Iterator[tuple[tuple[int, ...], FitLedgerEntry]]:
        """Authorize and yield ``(indices, entry)`` without copying the underlying matrix (ACC-11)."""
        indices = tuple(int(i) for i in (sample_indices if sample_indices is not None else self.boundary.train_indices))
        entry = self.authorize_fit(
            component_name=component_name,
            operation_category=operation_category,
            sample_indices=indices,
            fold_id=fold_id,
        )
        yield indices, entry
        self.ledger.mark_executed(entry.fit_id)
