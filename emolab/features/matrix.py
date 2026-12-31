"""Feature matrix assembly into canonical PRE_EXTRACTED_FEATURES EEGDataset."""

from __future__ import annotations

import numpy as np

from emolab.contracts import (
    DatasetIdentity,
    EEGDataset,
    Field,
    ProvenanceRecord,
    RepresentationType,
)
from emolab.tracking import build_provenance_record, hash_array, short_id

from .base import ExtractedFeatures
from .exceptions import FeatureValidationError


def build_feature_dataset(
    source_dataset: EEGDataset,
    extracted: tuple[ExtractedFeatures, ...],
    *,
    config_fingerprint_hex: str = "",
) -> EEGDataset:
    """Assemble deterministic ``ExtractedFeatures`` into a canonical ``EEGDataset``.

    Preserves sample/window/parent identities and labels without mutating
    ``source_dataset``. Allows NaN for mathematically undefined features
    (e.g. constant-signal skewness) so Phase 6+ can handle them fold-locally.
    """
    if not extracted:
        raise FeatureValidationError("Cannot build feature dataset from empty extracted tuple")

    n_samples = extracted[0].matrix.shape[0]
    all_names: list[str] = []
    mats: list[np.ndarray] = []
    extractor_ids: list[str] = []
    extractor_params: dict[str, dict] = {}

    for item in extracted:
        if item.learns_from_data:
            raise FeatureValidationError(
                f"Extractor {item.extractor_id!r} learns from data and cannot run globally in Phase 5"
            )
        if item.matrix.ndim != 2 or item.matrix.shape[0] != n_samples:
            raise FeatureValidationError(
                f"Sample count mismatch in {item.extractor_id!r}: expected {n_samples}, got {item.matrix.shape}"
            )
        if item.matrix.shape[1] != len(item.feature_names):
            raise FeatureValidationError(
                f"Feature name count ({len(item.feature_names)}) != columns ({item.matrix.shape[1]})"
            )
        mats.append(item.matrix)
        all_names.extend(item.feature_names)
        extractor_ids.append(item.extractor_id)
        extractor_params[item.extractor_id] = item.params

    if len(set(all_names)) != len(all_names):
        raise FeatureValidationError("Duplicate feature names across extractors")

    X = np.hstack(mats) if len(mats) > 1 else mats[0]
    if X.size == 0:
        raise FeatureValidationError("Assembled feature matrix is empty")

    history = tuple(list(source_dataset.provenance.transformation_history) + extractor_ids) if source_dataset.provenance else tuple(extractor_ids)
    prov: ProvenanceRecord = build_provenance_record(
        source_id=source_dataset.identity.dataset_id,
        component="emolab.features",
        dataset_id=source_dataset.identity.dataset_id,
        parent_artifact_id=source_dataset.provenance.output_id if source_dataset.provenance else None,
        transformation_history=history,
        config_fingerprint_hex=config_fingerprint_hex,
        output_id=short_id("feat", {"ds": source_dataset.identity.dataset_id, "arr": hash_array(X)}),
    )

    return EEGDataset(
        identity=DatasetIdentity(
            dataset_id=f"{source_dataset.identity.dataset_id}_features",
            dataset_version=source_dataset.identity.dataset_version,
            logical_name=source_dataset.identity.logical_name,
        ),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=X,
        axes=("samples", "features"),
        sampling_frequency=Field.not_applicable("pre_extracted_features"),
        feature_names=tuple(all_names),
        samples=source_dataset.samples,
        trials=source_dataset.trials,
        windows=source_dataset.windows,
        labels=source_dataset.labels,
        label_spec=source_dataset.label_spec,
        provenance=prov,
        metadata={
            **source_dataset.metadata,
            "feature_extraction": {
                "extractors": extractor_ids,
                "params": extractor_params,
                "source_representation": source_dataset.representation_type.value,
            },
        },
        allow_nonfinite=True,
    )
