"""Composite identity and grouping resolution from canonical EEGDataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from emolab.contracts import EEGDataset, FieldState, SampleRef

from .exceptions import SplitEligibilityError


@dataclass(frozen=True)
class GroupingResolution:
    group_labels: tuple[str, ...]
    parent_trial_keys: tuple[Optional[str], ...]
    sample_ids: tuple[str, ...]
    resolved_keys: tuple[str, ...]
    n_unique_groups: int


def _extract_key(sample: SampleRef, key_name: str) -> Optional[str]:
    if key_name == "subject_id":
        f = sample.subject_id
    elif key_name == "session_id":
        f = sample.session_id
    elif key_name == "trial_id":
        f = sample.trial_id
    elif key_name == "stimulus_id":
        f = sample.stimulus_id
    elif key_name == "window_id":
        f = sample.window_id
    elif key_name == "group_id":
        f = sample.group_id
    else:
        return None
    if f.state in {FieldState.KNOWN, FieldState.DECLARED} and f.value is not None:
        return str(f.value)
    return None


def resolve_axis_values(dataset: EEGDataset, key_name: str) -> tuple[str, ...]:
    """Resolve a single verified identity axis across all samples, or raise ``SplitEligibilityError``."""
    n_obs = dataset.data.shape[0]
    if not dataset.samples or len(dataset.samples) != n_obs:
        raise SplitEligibilityError(
            f"Dataset must provide SampleRef metadata matching n_obs={n_obs} for axis {key_name!r}"
        )
    vals: list[str] = []
    for idx, s in enumerate(dataset.samples):
        val = _extract_key(s, key_name)
        if val is None:
            raise SplitEligibilityError(
                f"Missing or unverified identity axis {key_name!r} on sample {s.sample_id!r} (index {idx})",
                context={"sample_id": s.sample_id, "missing_key": key_name},
            )
        vals.append(val)
    return tuple(vals)


def resolve_groups(
    dataset: EEGDataset,
    group_keys: tuple[str, ...],
) -> GroupingResolution:
    """Resolve composite grouping keys and parent-trial keys from ``dataset.samples``.

    Raises ``SplitEligibilityError`` if ``samples`` are missing or any required
    grouping key is missing/unverified (never fabricates missing group IDs).
    """
    n_obs = dataset.data.shape[0]
    if not dataset.samples or len(dataset.samples) != n_obs:
        raise SplitEligibilityError(
            f"Dataset must provide SampleRef metadata matching n_obs={n_obs} for group resolution"
        )

    sample_ids = tuple(s.sample_id for s in dataset.samples)
    parent_trials: list[Optional[str]] = []
    for s in dataset.samples:
        tval = _extract_key(s, "trial_id")
        if tval is not None:
            subj = _extract_key(s, "subject_id") or "_"
            sess = _extract_key(s, "session_id") or "_"
            parent_trials.append(f"{subj}::{sess}::{tval}")
        else:
            parent_trials.append(None)

    if not group_keys:
        # Exploratory: each sample is its own unit unless parent trial exists
        labels = tuple(pt if pt is not None else sid for pt, sid in zip(parent_trials, sample_ids))
        return GroupingResolution(
            group_labels=labels,
            parent_trial_keys=tuple(parent_trials),
            sample_ids=sample_ids,
            resolved_keys=(),
            n_unique_groups=len(set(labels)),
        )

    groups: list[str] = []
    for idx, s in enumerate(dataset.samples):
        parts: list[str] = []
        for k in group_keys:
            val = _extract_key(s, k)
            if val is None:
                raise SplitEligibilityError(
                    f"Missing or unverified grouping key {k!r} on sample {s.sample_id!r} (index {idx})",
                    context={"sample_id": s.sample_id, "missing_key": k},
                )
            parts.append(f"{k}={val}")
        groups.append("|".join(parts))

    return GroupingResolution(
        group_labels=tuple(groups),
        parent_trial_keys=tuple(parent_trials),
        sample_ids=sample_ids,
        resolved_keys=group_keys,
        n_unique_groups=len(set(groups)),
    )
