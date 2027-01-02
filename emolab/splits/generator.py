"""Adaptive protocol selection and deterministic split generation."""

from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)

from emolab.config import EmolabConfig
from emolab.contracts import EEGDataset
from emolab.tracking import compute_dataset_fingerprint, config_fingerprint, short_id

from .boundary import SplitBoundary, SplitManifest
from .claims import PermittedClaim, derive_permitted_claim
from .exceptions import SplitEligibilityError
from .grouping import GroupingResolution, resolve_axis_values, resolve_groups
from .leakage import run_leakage_checks
from .protocols import ProtocolID, ProtocolRegistry, create_default_protocol_registry

_ALLOWED_GROUP_KEYS = frozenset({"subject_id", "session_id", "trial_id", "stimulus_id", "group_id"})

_AUTO_RANK = (
    ProtocolID.P01_LOSO,
    ProtocolID.P04_STRATIFIED_GROUP_KFOLD,
    ProtocolID.P03_GROUP_KFOLD,
    ProtocolID.P05_GROUP_SHUFFLE_SPLIT,
    ProtocolID.P08_STIMULUS_DISJOINT,
    ProtocolID.P06_SESSION_DISJOINT,
    ProtocolID.P07_TRIAL_DISJOINT,
    ProtocolID.P10_EXPLORATORY,
)


class SplitPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    manifest: SplitManifest
    permitted_claim: PermittedClaim
    n_folds: int
    n_groups: int


class AdaptiveSplitSelector:
    """Selects and generates leakage-safe evaluation splits from canonical ``EEGDataset``."""

    def __init__(self, registry: Optional[ProtocolRegistry] = None) -> None:
        self.registry = registry or create_default_protocol_registry()

    def _resolve_protocol_group_keys(
        self,
        pid: ProtocolID,
        config: Optional[EmolabConfig],
    ) -> tuple[str, ...]:
        spec = self.registry.get(pid)
        if pid == ProtocolID.P02_LEAVE_ONE_GROUP_OUT and config and config.evaluation.group_key:
            gk = config.evaluation.group_key
            if gk not in _ALLOWED_GROUP_KEYS:
                raise SplitEligibilityError(
                    f"Unsupported evaluation.group_key={gk!r}; allowed={sorted(_ALLOWED_GROUP_KEYS)}"
                )
            return (gk,)
        return spec.required_keys

    def select_protocol(
        self,
        dataset: EEGDataset,
        config: Optional[EmolabConfig] = None,
    ) -> ProtocolID:
        """Select highest-ranked eligible protocol, or validate a mandated protocol."""
        if config and config.evaluation.protocol_id:
            pid = ProtocolID(config.evaluation.protocol_id.upper())
            spec = self.registry.get(pid)
            group_keys = self._resolve_protocol_group_keys(pid, config)
            grp = resolve_groups(dataset, group_keys)
            if grp.n_unique_groups < spec.min_groups:
                raise SplitEligibilityError(
                    f"Mandated protocol {pid.value} requires >= {spec.min_groups} groups, found {grp.n_unique_groups}"
                )
            return pid

        for pid in _AUTO_RANK:
            spec = self.registry.get(pid)
            try:
                group_keys = self._resolve_protocol_group_keys(pid, config)
                grp = resolve_groups(dataset, group_keys)
                if grp.n_unique_groups >= spec.min_groups:
                    return pid
            except SplitEligibilityError:
                continue

        return ProtocolID.P10_EXPLORATORY

    def generate_splits(
        self,
        dataset: EEGDataset,
        config: Optional[EmolabConfig] = None,
        *,
        protocol_id: Optional[str | ProtocolID] = None,
        experiment_id: Optional[str] = None,
    ) -> SplitPlan:
        """Generate deterministic, leakage-checked ``SplitPlan`` and ``SplitManifest``."""
        if dataset.labels is None:
            raise SplitEligibilityError("Labels are required for classification split generation")
        y = np.asarray(dataset.labels)
        unique_classes = np.unique(y)
        if unique_classes.size < 2:
            raise SplitEligibilityError(f"At least 2 classes required for splitting, found {unique_classes.size}")

        req_proto = str(protocol_id) if protocol_id else (config.evaluation.protocol_id if config and config.evaluation.protocol_id else "auto")
        if protocol_id is not None:
            pid = protocol_id if isinstance(protocol_id, ProtocolID) else ProtocolID(str(protocol_id).upper())
        else:
            pid = self.select_protocol(dataset, config)

        spec = self.registry.get(pid)
        group_keys = self._resolve_protocol_group_keys(pid, config)

        grp: GroupingResolution = resolve_groups(dataset, group_keys)
        if grp.n_unique_groups < spec.min_groups:
            raise SplitEligibilityError(
                f"Protocol {pid.value} ({spec.name}) requires >= {spec.min_groups} groups, found {grp.n_unique_groups}"
            )

        seed = config.evaluation.seed if config else 42
        n_splits = config.evaluation.n_splits if config else 5
        n_obs = dataset.data.shape[0]
        X_dummy = np.zeros((n_obs, 1), dtype=np.float64)
        groups_arr = np.asarray(grp.group_labels)

        skipped_cells: list[dict[str, str]] = []
        if pid in {ProtocolID.P01_LOSO, ProtocolID.P02_LEAVE_ONE_GROUP_OUT}:
            splitter = LeaveOneGroupOut()
            raw_folds = list(splitter.split(X_dummy, y, groups_arr))
        elif pid == ProtocolID.P09_DOUBLE_DISJOINT:
            subj_vals = resolve_axis_values(dataset, "subject_id")
            stim_vals = resolve_axis_values(dataset, "stimulus_id")
            unique_subj = sorted(set(subj_vals))
            unique_stim = sorted(set(stim_vals))
            if len(unique_subj) < 3 or len(unique_stim) < 3:
                raise SplitEligibilityError(
                    f"Protocol P09 (DoubleDisjoint) requires >= 3 subjects and >= 3 stimuli, "
                    f"found subjects={len(unique_subj)}, stimuli={len(unique_stim)}"
                )
            # O(n_obs) pre-indexing so 123x24 = 2,952 cells do not scan n_obs repeatedly
            by_cell: dict[tuple[object, object], list[int]] = {}
            by_subj: dict[object, set[int]] = {s: set() for s in unique_subj}
            by_stim: dict[object, set[int]] = {t: set() for t in unique_stim}
            all_idx = set(range(n_obs))
            for i in range(n_obs):
                sv, tv = subj_vals[i], stim_vals[i]
                by_cell.setdefault((sv, tv), []).append(i)
                by_subj[sv].add(i)
                by_stim[tv].add(i)
            raw_folds = []
            for s in unique_subj:
                excl_s = by_subj[s]
                for t in unique_stim:
                    cell_idxs = by_cell.get((s, t), [])
                    if not cell_idxs:
                        skipped_cells.append({"subject_id": str(s), "stimulus_id": str(t), "reason": "empty_test"})
                        continue
                    te_idx = np.asarray(cell_idxs, dtype=int)
                    excl = excl_s | by_stim[t]
                    tr_list = sorted(all_idx - excl)
                    if not tr_list:
                        skipped_cells.append({"subject_id": str(s), "stimulus_id": str(t), "reason": "empty_train"})
                        continue
                    tr_idx = np.asarray(tr_list, dtype=int)
                    if np.unique(y[tr_idx]).size < 2:
                        skipped_cells.append({"subject_id": str(s), "stimulus_id": str(t), "reason": "single_class_train"})
                        continue
                    raw_folds.append((tr_idx, te_idx))
            if len(raw_folds) < 2:
                raise SplitEligibilityError(
                    f"Protocol P09 (DoubleDisjoint) requires >= 2 valid rectangular folds with >= 2 training classes, "
                    f"found {len(raw_folds)}"
                )
        elif pid in {ProtocolID.P03_GROUP_KFOLD, ProtocolID.P06_SESSION_DISJOINT, ProtocolID.P07_TRIAL_DISJOINT, ProtocolID.P08_STIMULUS_DISJOINT}:
            k = min(n_splits, grp.n_unique_groups)
            splitter = GroupKFold(n_splits=k)
            raw_folds = list(splitter.split(X_dummy, y, groups_arr))
        elif pid == ProtocolID.P04_STRATIFIED_GROUP_KFOLD:
            k = min(n_splits, grp.n_unique_groups)
            splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            raw_folds = list(splitter.split(X_dummy, y, groups_arr))
        elif pid == ProtocolID.P05_GROUP_SHUFFLE_SPLIT:
            splitter = GroupShuffleSplit(n_splits=n_splits, test_size=0.25, random_state=seed)
            raw_folds = list(splitter.split(X_dummy, y, groups_arr))
        elif pid == ProtocolID.P10_EXPLORATORY:
            # Even in exploratory mode, keep parent_trial_keys together via StratifiedGroupKFold if parent trials exist
            if any(pt is not None for pt in grp.parent_trial_keys):
                if grp.n_unique_groups < 2:
                    raise SplitEligibilityError(
                        "Protocol P10 cannot split when all samples belong to a single parent trial"
                    )
                k = min(n_splits, grp.n_unique_groups)
                raw_folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X_dummy, y, groups_arr))
            else:
                _, cls_counts = np.unique(y, return_counts=True)
                min_cls = int(cls_counts.min())
                if min_cls < 2:
                    raise SplitEligibilityError(
                        f"Protocol P10 StratifiedKFold requires >= 2 samples in smallest class, found {min_cls}"
                    )
                k = min(n_splits, min_cls)
                raw_folds = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X_dummy, y))
        else:
            raise SplitEligibilityError(f"Unsupported protocol {pid.value}")

        for fold_idx, (tr_idx, te_idx) in enumerate(raw_folds):
            if len(tr_idx) == 0 or len(te_idx) == 0:
                raise SplitEligibilityError(
                    f"Protocol {pid.value} fold {fold_idx} produced an empty train or test split"
                )
            if np.unique(y[tr_idx]).size < 2:
                raise SplitEligibilityError(
                    f"Protocol {pid.value} fold {fold_idx} training split has < 2 classes"
                )

        exp_id = experiment_id or short_id("exp", {"ds": dataset.identity.dataset_id, "proto": pid.value, "seed": seed})
        boundaries: list[SplitBoundary] = []
        for fold_idx, (tr_idx, te_idx) in enumerate(raw_folds):
            tr_t = tuple(int(i) for i in tr_idx)
            te_t = tuple(int(i) for i in te_idx)
            b = SplitBoundary(
                experiment_id=exp_id,
                protocol_id=pid.value,
                fold_id=fold_idx,
                train_indices=tr_t,
                test_indices=te_t,
                train_sample_ids=tuple(grp.sample_ids[i] for i in tr_t),
                test_sample_ids=tuple(grp.sample_ids[i] for i in te_t),
                enforced_disjoint_keys=group_keys,
                parent_isolation_enforced=(pid != ProtocolID.P10_EXPLORATORY or any(pt is not None for pt in grp.parent_trial_keys)),
                validated=True,
            )
            run_leakage_checks(dataset, b, grp, raise_on_violation=True)
            boundaries.append(b)

        ds_fp = compute_dataset_fingerprint(dataset)
        cfg_fp = config_fingerprint(config) if config else ""

        manifest = SplitManifest(
            experiment_id=exp_id,
            protocol_id=pid.value,
            seed=seed,
            dataset_id=dataset.identity.dataset_id,
            dataset_fingerprint=ds_fp,
            config_fingerprint=cfg_fp,
            enforced_disjoint_keys=group_keys,
            folds=tuple(boundaries),
            skipped_cells=tuple(skipped_cells),
        )
        stim_confounded = False
        fallback_used = bool(
            (dataset.metadata or {}).get("stimulus_id_fallback_used")
            or (dataset.metadata or {}).get("stimulus_id_missing")
        )
        if fallback_used:
            stim_confounded = True
        else:
            try:
                stim_vals = resolve_axis_values(dataset, "stimulus_id")
                if any(v is not None for v in stim_vals):
                    for b in boundaries:
                        tr_st = {stim_vals[i] for i in b.train_indices if stim_vals[i] is not None}
                        te_st = {stim_vals[i] for i in b.test_indices if stim_vals[i] is not None}
                        if tr_st & te_st:
                            stim_confounded = True
                            break
            except Exception:
                stim_confounded = False

        claim = derive_permitted_claim(
            requested_protocol=req_proto,
            executed_protocol=pid,
            enforced_keys=group_keys,
            n_groups=grp.n_unique_groups,
            shared_stimulus_uncontrolled=stim_confounded,
        )
        return SplitPlan(
            manifest=manifest,
            permitted_claim=claim,
            n_folds=len(boundaries),
            n_groups=grp.n_unique_groups,
        )
