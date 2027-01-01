"""Auditable FitLedger for stateful fitting operations."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict

from .exceptions import FitAuthorizationError


class OperationCategory(str, Enum):
    DETERMINISTIC_PER_SAMPLE = "deterministic_per_sample"
    WITHIN_SUBJECT_TRANSFORM = "within_subject_transform"
    LEARNED_TRANSFORM = "learned_transform"
    SUPERVISED_SELECTION = "supervised_selection"
    TUNING_CALIBRATION = "tuning_calibration"
    MODEL_FIT = "model_fit"


class FitLedgerEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    fit_id: str
    component_name: str
    operation_category: OperationCategory
    experiment_id: str
    protocol_id: str
    fold_id: int
    train_sample_fingerprint: str
    train_sample_fingerprint_indices: tuple[int, ...] = ()
    config_fingerprint: str = ""
    dataset_fingerprint: str = ""
    authorized: bool
    executed: bool = False
    reason: str = ""


class FitLedger:
    """In-memory auditable ledger distinguishing authorized, executed, and rejected fits."""

    def __init__(self) -> None:
        self._entries: list[FitLedgerEntry] = []

    def record(self, entry: FitLedgerEntry) -> None:
        self._entries.append(entry)

    def mark_executed(self, fit_id: str) -> None:
        for i, e in enumerate(self._entries):
            if e.fit_id == fit_id:
                if not e.authorized:
                    raise FitAuthorizationError(f"Cannot mark unauthorized fit {fit_id!r} as executed")
                self._entries[i] = e.model_copy(update={"executed": True})
                return
        raise FitAuthorizationError(f"Unknown fit_id in ledger: {fit_id!r}")

    @property
    def entries(self) -> tuple[FitLedgerEntry, ...]:
        return tuple(self._entries)

    def entries_for_fold(self, fold_id: int) -> tuple[FitLedgerEntry, ...]:
        return tuple(e for e in self._entries if e.fold_id == fold_id)

    def rejected_entries(self) -> tuple[FitLedgerEntry, ...]:
        return tuple(e for e in self._entries if not e.authorized)

    def assert_fold_clean(
        self,
        fold_id: int,
        required_components: Optional[tuple[str, ...]] = None,
        *,
        subject_labels: Optional[tuple[str, ...]] = None,
    ) -> None:
        fold_entries = self.entries_for_fold(fold_id)
        rejected = [e for e in fold_entries if not e.authorized]
        if rejected:
            raise FitAuthorizationError(
                f"Fold {fold_id} has {len(rejected)} unauthorized fit attempt(s): {[r.component_name for r in rejected]}"
            )
        if subject_labels is not None:
            for e in self._entries:
                if e.operation_category == OperationCategory.WITHIN_SUBJECT_TRANSFORM and e.train_sample_fingerprint_indices:
                    subjs = {subject_labels[i] for i in e.train_sample_fingerprint_indices}
                    if len(subjs) > 1:
                        raise FitAuthorizationError(
                            f"WITHIN_SUBJECT_TRANSFORM entry {e.fit_id!r} spans multiple subjects: {sorted(subjs)}"
                        )
        if required_components:
            executed_names = {e.component_name for e in fold_entries if e.authorized and e.executed}
            missing = [c for c in required_components if c not in executed_names]
            if missing:
                raise FitAuthorizationError(
                    f"Fold {fold_id} missing FitLedger execution records for: {missing}"
                )
