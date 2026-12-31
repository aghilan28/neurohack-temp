"""Nested evaluation infrastructure strictly isolating outer test partitions."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.model_selection import GroupKFold, StratifiedKFold

from emolab.contracts import EEGDataset

from .boundary import SplitBoundary
from .context import FoldContext
from .exceptions import LeakageError, SplitEligibilityError
from .grouping import resolve_groups
from .leakage import run_leakage_checks


class NestedSplitPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    outer_fold_id: int
    inner_boundaries: tuple[SplitBoundary, ...]


def generate_inner_folds(
    outer_ctx: FoldContext,
    dataset: EEGDataset,
    *,
    n_inner_splits: int = 3,
    seed: int = 42,
) -> NestedSplitPlan:
    """Generate inner development folds strictly from ``outer_ctx.boundary.train_indices``."""
    if n_inner_splits < 2:
        raise SplitEligibilityError(f"n_inner_splits must be >= 2, got {n_inner_splits}")
    if dataset.labels is None:
        raise SplitEligibilityError("Labels required for nested inner fold generation")

    outer_tr = np.asarray(outer_ctx.boundary.train_indices, dtype=int)
    outer_tr_set = set(int(i) for i in outer_tr)
    outer_te_set = set(outer_ctx.boundary.test_indices)
    keys = outer_ctx.boundary.enforced_disjoint_keys
    grp = resolve_groups(dataset, keys)

    y_tr = np.asarray(dataset.labels)[outer_tr]
    g_tr = np.asarray([grp.group_labels[i] for i in outer_tr])
    n_unique_g = len(set(g_tr))

    X_dummy = np.zeros((outer_tr.size, 1), dtype=np.float64)
    if keys and n_unique_g >= 2:
        k = min(n_inner_splits, n_unique_g)
        raw_inner = list(GroupKFold(n_splits=k).split(X_dummy, y_tr, g_tr))
    elif any(pt is not None for pt in grp.parent_trial_keys):
        parent_g = np.asarray(
            [grp.parent_trial_keys[i] if grp.parent_trial_keys[i] is not None else f"row_{i}" for i in outer_tr]
        )
        n_unique_pg = len(set(parent_g))
        if n_unique_pg < 2:
            raise SplitEligibilityError("Inner split requires >= 2 distinct parent trials")
        k = min(n_inner_splits, n_unique_pg)
        raw_inner = list(GroupKFold(n_splits=k).split(X_dummy, y_tr, parent_g))
    else:
        _, cls_counts = np.unique(y_tr, return_counts=True)
        min_cls = int(cls_counts.min())
        if min_cls < 2:
            raise SplitEligibilityError(f"Inner StratifiedKFold requires >= 2 samples per class, found {min_cls}")
        k = min(n_inner_splits, min_cls)
        raw_inner = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X_dummy, y_tr))

    inner_bounds: list[SplitBoundary] = []
    for idx, (in_tr_rel, in_val_rel) in enumerate(raw_inner):
        abs_tr = tuple(int(outer_tr[i]) for i in in_tr_rel)
        abs_val = tuple(int(outer_tr[i]) for i in in_val_rel)
        if not set(abs_tr).issubset(outer_tr_set) or not set(abs_val).issubset(outer_tr_set):
            raise LeakageError("Nested inner fold indices must be strictly contained within outer train_indices")
        if set(abs_tr) & outer_te_set or set(abs_val) & outer_te_set:
            raise LeakageError("Nested inner fold accessed outer test indices")
        if np.unique(np.asarray(dataset.labels)[list(abs_tr)]).size < 2:
            raise SplitEligibilityError(
                f"Nested inner fold {idx} of outer fold {outer_ctx.boundary.fold_id} has < 2 training classes"
            )
        ib = SplitBoundary(
            experiment_id=outer_ctx.boundary.experiment_id,
            protocol_id=f"{outer_ctx.boundary.protocol_id}_inner",
            fold_id=idx,
            train_indices=abs_tr,
            test_indices=abs_val,
            train_sample_ids=tuple(grp.sample_ids[i] for i in abs_tr),
            test_sample_ids=tuple(grp.sample_ids[i] for i in abs_val),
            enforced_disjoint_keys=keys,
            parent_isolation_enforced=outer_ctx.boundary.parent_isolation_enforced,
            validated=True,
        )
        run_leakage_checks(dataset, ib, grp, raise_on_violation=True)
        inner_bounds.append(ib)

    return NestedSplitPlan(outer_fold_id=outer_ctx.boundary.fold_id, inner_boundaries=tuple(inner_bounds))
