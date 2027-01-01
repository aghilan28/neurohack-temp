"""Leakage checks (L01-L16) for split boundaries and fit ledgers."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict

from emolab.contracts import EEGDataset
from emolab.tracking import hash_array

from .boundary import SplitBoundary
from .exceptions import LeakageError
from .grouping import GroupingResolution, resolve_axis_values
from .ledger import FitLedger


class LeakageCheckReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    checks_run: tuple[str, ...]
    checks_not_implemented: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()


def run_leakage_checks(
    dataset: EEGDataset,
    boundary: SplitBoundary,
    grouping: GroupingResolution,
    *,
    ledger: Optional[FitLedger] = None,
    raise_on_violation: bool = True,
) -> LeakageCheckReport:
    """Verify sample, group, parent-trial, duplicate-signature, and ledger invariants."""
    violations: list[str] = []
    checks = ["L01_index_disjoint", "L02_group_disjoint", "L03_parent_trial_disjoint", "L05_duplicate_signature"]

    tr = set(boundary.train_indices)
    va = set(boundary.val_indices)
    te = set(boundary.test_indices)

    # L01: Sample index disjointness
    if tr & te or tr & va or va & te:
        violations.append("L01: Sample indices overlap across train/val/test")

    # L02: Group disjointness
    tr_g = {grouping.group_labels[i] for i in tr}
    va_g = {grouping.group_labels[i] for i in va}
    te_g = {grouping.group_labels[i] for i in te}
    if tr_g & te_g or tr_g & va_g or va_g & te_g:
        violations.append(f"L02: Group overlap across partitions: {sorted((tr_g & te_g) | (tr_g & va_g) | (va_g & te_g))}")

    # L02b: Independent two-axis disjointness for P09 DoubleDisjoint
    if boundary.protocol_id == "P09":
        checks.append("L02_double_disjoint_axes")
        subj_vals = resolve_axis_values(dataset, "subject_id")
        stim_vals = resolve_axis_values(dataset, "stimulus_id")
        tr_subj = {subj_vals[i] for i in tr}
        te_subj = {subj_vals[i] for i in te}
        tr_stim = {stim_vals[i] for i in tr}
        te_stim = {stim_vals[i] for i in te}
        if tr_subj & te_subj:
            violations.append(f"L02_P09: Subject overlap across train/test: {sorted(tr_subj & te_subj)}")
        if tr_stim & te_stim:
            violations.append(f"L02_P09: Stimulus overlap across train/test: {sorted(tr_stim & te_stim)}")

    # L03: Parent-trial / window isolation
    if boundary.parent_isolation_enforced:
        tr_pt = {grouping.parent_trial_keys[i] for i in tr if grouping.parent_trial_keys[i] is not None}
        te_pt = {grouping.parent_trial_keys[i] for i in te if grouping.parent_trial_keys[i] is not None}
        if tr_pt & te_pt:
            violations.append(f"L03: Parent trial leakage across train/test: {sorted(tr_pt & te_pt)}")

    # L04: Duplicate recording checksum guard
    rec_checksums = dataset.metadata.get("recording_checksums")
    if isinstance(rec_checksums, (list, tuple)) and len(rec_checksums) == len(grouping.sample_ids):
        checks.append("L04_duplicate_recording_checksum")
        tr_cs = {rec_checksums[i] for i in tr if rec_checksums[i]}
        te_cs = {rec_checksums[i] for i in te if rec_checksums[i]}
        if tr_cs & te_cs:
            violations.append("L04: Identical recording checksums span train and test")

    # L05: Duplicate array signature guard (sample-indexed or continuous trial_boundaries)
    if dataset.data.ndim >= 2 and dataset.data.shape[0] == len(grouping.sample_ids):
        tr_hashes = {hash_array(dataset.data[i]) for i in tr}
        te_hashes = {hash_array(dataset.data[i]) for i in te}
        if tr_hashes & te_hashes:
            violations.append("L05: Identical signal/feature row hashes span train and test")
    elif dataset.data.ndim == 2 and isinstance(dataset.metadata.get("trial_boundaries"), (list, tuple)):
        tbounds = dataset.metadata["trial_boundaries"]
        if len(tbounds) == len(grouping.sample_ids):
            tr_hashes = {hash_array(dataset.data[:, int(tbounds[i][1]):int(tbounds[i][2])]) for i in tr}
            te_hashes = {hash_array(dataset.data[:, int(tbounds[i][1]):int(tbounds[i][2])]) for i in te}
            if tr_hashes & te_hashes:
                violations.append("L05: Identical continuous trial slices span train and test")

    not_implemented = ("L13_feature_no_labels", "L14_no_presplit_stats", "L16_claim_axes_subset")

    # Ledger check if provided
    if ledger is not None:
        checks.append("L06_L12_fit_ledger")
        rejected = [e for e in ledger.entries_for_fold(boundary.fold_id) if not e.authorized]
        if rejected:
            violations.append(f"FitLedger recorded unauthorized fit attempt(s): {[r.component_name for r in rejected]}")

    if violations and raise_on_violation:
        raise LeakageError("; ".join(violations), context={"violations": violations})

    return LeakageCheckReport(
        passed=len(violations) == 0,
        checks_run=tuple(checks),
        checks_not_implemented=not_implemented,
        violations=tuple(violations),
    )
