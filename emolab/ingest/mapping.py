"""Helpers to build and merge SemanticMapping from EmolabConfig."""

from __future__ import annotations

from typing import Optional

from emolab.config import EmolabConfig

from .adapters.base import SemanticMapping


def semantic_mapping_from_config(cfg: EmolabConfig) -> SemanticMapping:
    """Build a ``SemanticMapping`` from a validated ``EmolabConfig``."""
    return SemanticMapping(
        subject_field=cfg.metadata.subject_field,
        session_field=cfg.metadata.session_field,
        trial_field=cfg.metadata.trial_field,
        stimulus_field=cfg.metadata.stimulus_field,
        group_field=cfg.metadata.group_field,
        label_field=cfg.labels.target_field,
        label_mapping=cfg.labels.mapping,
        class_names=cfg.labels.class_names,
        feature_columns=cfg.metadata.feature_columns,
        array_key=cfg.dataset.array_key,
        label_key=cfg.dataset.label_key,
        subject_key=cfg.dataset.subject_key,
        session_key=cfg.dataset.session_key,
        trial_key=cfg.dataset.trial_key,
        stimulus_key=cfg.dataset.stimulus_key,
        group_key=cfg.dataset.group_key,
        sidecar_path=cfg.dataset.sidecar_path,
        require_labels=cfg.dataset.require_labels,
        sampling_frequency_hz=cfg.signal.sfreq_hz,
        units=cfg.signal.units,
        channel_labels=cfg.signal.channels,
    )


def merge_semantic_mappings(
    base: Optional[SemanticMapping],
    override: Optional[SemanticMapping],
) -> SemanticMapping:
    """Merge an explicit ``override`` mapping onto a config-derived ``base`` mapping."""
    if base is None and override is None:
        return SemanticMapping()
    if base is None:
        return override  # type: ignore[return-value]
    if override is None:
        return base
    merged = base.model_dump()
    for field_name in override.model_fields_set:
        merged[field_name] = getattr(override, field_name)
    return SemanticMapping(**merged)
