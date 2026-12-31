"""Default semantic adapters for container EEG, tabular features, and array EEG."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from emolab.config import EmolabConfig
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    LabelSpec,
    PreprocessingState,
    RepresentationType,
    SampleRef,
    TaskType,
)

from ..exceptions import MappingValidationError
from ..payload import RawPayload
from .base import AdapterRegistry, BaseDatasetAdapter, MappingProposal, SemanticMapping


class ContainerEEGAdapter(BaseDatasetAdapter):
    """Adapts EDF/EDF+/BDF/BDF+/FIF/SET ``RawPayload`` into ``EEGDataset``."""

    adapter_id = "container_eeg"

    def can_adapt(self, payload: RawPayload) -> bool:
        return payload.physical_format in {"EDF", "EDF+", "BDF", "BDF+", "FIF", "SET"}

    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        return MappingProposal(
            adapter_id=self.adapter_id,
            proposed_representation="continuous_eeg",
            field_mappings={"sampling_frequency": "container_header", "channels": "container_header"},
            unresolved_fields=("labels",) if not payload.annotations else (),
            requires_confirmation=not bool(payload.annotations),
        )

    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        if payload.data is None:
            raise MappingValidationError("RawPayload.data is None; call reader.read() before adapt()")

        ch_names = payload.channel_labels.value or ()
        ch_units = payload.channel_units.value or ()
        channels = tuple(
            ChannelMeta(
                index=i,
                original_label=lab,
                channel_type="eeg",
                unit=Field.known(ch_units[i], source="container_header") if i < len(ch_units) else Field.unknown(),
            )
            for i, lab in enumerate(ch_names)
        )
        sfreq = (
            Field.declared(mapping.sampling_frequency_hz, source="mapping")
            if mapping.sampling_frequency_hz is not None
            else payload.sampling_frequency
        )
        ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(payload.source_path).stem
        ver = payload.checksum_sha256[:16] if payload.checksum_sha256 else "unhashed"

        return EEGDataset(
            identity=DatasetIdentity(dataset_id=ds_id, dataset_version=ver, logical_name=Path(payload.source_path).name),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=payload.data,
            axes=("channels", "time"),
            sampling_frequency=sfreq,
            units=Field.declared(mapping.units, source="mapping") if mapping.units else (
                Field.known(ch_units[0], source="container_header") if ch_units else Field.unknown()
            ),
            channels=channels,
            preprocessing_state=PreprocessingState(original_sfreq=sfreq, current_sfreq=sfreq),
            provenance=payload.provenance,
            metadata={"annotations": payload.annotations, "raw_metadata": payload.raw_metadata},
        )


class TabularFeatureAdapter(BaseDatasetAdapter):
    """Adapts CSV/TSV tabular ``RawPayload`` into ``PRE_EXTRACTED_FEATURES`` ``EEGDataset``."""

    adapter_id = "tabular_features"

    def can_adapt(self, payload: RawPayload) -> bool:
        return payload.physical_format == "CSV" and payload.tabular_data is not None

    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        num_cols = payload.raw_metadata.get("numeric_columns", ())
        return MappingProposal(
            adapter_id=self.adapter_id,
            proposed_representation="pre_extracted_features",
            field_mappings={},
            unresolved_fields=("feature_columns", "label_field") if not num_cols else ("label_field",),
            requires_confirmation=True,
        )

    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        df = payload.tabular_data
        if df is None:
            raise MappingValidationError("CSV RawPayload has no tabular_data")

        feat_cols = list(mapping.feature_columns)
        if not feat_cols:
            exclude = {c for c in (mapping.subject_field, mapping.session_field, mapping.trial_field, mapping.stimulus_field, mapping.label_field) if c}
            feat_cols = [c for c in payload.raw_metadata.get("numeric_columns", ()) if c not in exclude]
        if not feat_cols:
            raise MappingValidationError("No feature_columns specified or discovered in CSV")

        missing_cols = [c for c in feat_cols if c not in df.columns]
        if missing_cols:
            raise MappingValidationError(f"feature_columns not found in CSV: {missing_cols}")

        X = df[feat_cols].to_numpy(dtype=np.float64)

        labels_arr = None
        label_spec = None
        if mapping.label_field:
            if mapping.label_field not in df.columns:
                raise MappingValidationError(f"label_field {mapping.label_field!r} not found in CSV")
            raw_vals = df[mapping.label_field].tolist()
            if mapping.label_mapping:
                unknown = sorted({str(v) for v in raw_vals if str(v) not in mapping.label_mapping})
                if unknown:
                    raise MappingValidationError(f"Unmapped label values in {mapping.label_field!r}: {unknown}")
                labels_arr = np.array([mapping.label_mapping[str(v)] for v in raw_vals], dtype=np.int64)
                c_names = mapping.class_names or tuple(sorted(mapping.label_mapping.keys(), key=lambda k: mapping.label_mapping[k]))
                c_ids = tuple(range(len(c_names)))
                label_spec = LabelSpec(
                    target_name=mapping.label_field,
                    task_type=TaskType.BINARY_CLASSIFICATION if len(c_names) == 2 else TaskType.MULTICLASS_CLASSIFICATION,
                    original_values=tuple(sorted({str(v) for v in raw_vals})),
                    canonical_mapping=mapping.label_mapping,
                    class_names=c_names,
                    class_ids=c_ids,
                    label_source=mapping.label_field,
                )
            else:
                labels_arr = df[mapping.label_field].to_numpy()

        samples = []
        for idx in range(len(df)):
            subj = Field.known(str(df.iloc[idx][mapping.subject_field]), source="csv") if mapping.subject_field and mapping.subject_field in df.columns else Field.missing("no subject_field")
            sess = Field.known(str(df.iloc[idx][mapping.session_field]), source="csv") if mapping.session_field and mapping.session_field in df.columns else Field.missing("no session_field")
            trial = Field.known(str(df.iloc[idx][mapping.trial_field]), source="csv") if mapping.trial_field and mapping.trial_field in df.columns else Field.missing("no trial_field")
            samples.append(SampleRef(sample_id=f"row_{idx}", subject_id=subj, session_id=sess, trial_id=trial))

        ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(payload.source_path).stem
        ver = payload.checksum_sha256[:16] if payload.checksum_sha256 else "unhashed"

        return EEGDataset(
            identity=DatasetIdentity(dataset_id=ds_id, dataset_version=ver, logical_name=Path(payload.source_path).name),
            representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
            data=X,
            axes=("samples", "features"),
            sampling_frequency=Field.not_applicable("pre_extracted_features"),
            feature_names=tuple(feat_cols),
            samples=tuple(samples),
            labels=labels_arr,
            label_spec=label_spec,
            provenance=payload.provenance,
        )


class ArrayEEGAdapter(BaseDatasetAdapter):
    """Adapts NPY/NPZ/MAT/HDF5 array ``RawPayload`` with explicit declarations."""

    adapter_id = "array_eeg"

    def can_adapt(self, payload: RawPayload) -> bool:
        return payload.physical_format in {"NPY", "NPZ", "MAT", "HDF5"}

    def inspect_mapping(self, payload: RawPayload) -> MappingProposal:
        return MappingProposal(
            adapter_id=self.adapter_id,
            proposed_representation=None,
            unresolved_fields=("representation", "sampling_frequency_hz", "channel_labels"),
            requires_confirmation=True,
            notes=("Array container requires explicit representation and metadata declaration.",),
        )

    def adapt(
        self,
        payload: RawPayload,
        mapping: SemanticMapping,
        config: Optional[EmolabConfig] = None,
    ) -> EEGDataset:
        arr = payload.data
        if arr is None and mapping.array_key:
            arr = payload.named_arrays.get(mapping.array_key)
        if arr is None:
            raise MappingValidationError("ArrayEEGAdapter requires payload.data or mapping.array_key")

        rep = config.dataset.representation if config and config.dataset.representation else None
        if rep is None:
            if arr.ndim == 3:
                rep = RepresentationType.EPOCHED_EEG
            else:
                raise MappingValidationError("2D array requires explicit dataset.representation in config")

        if mapping.sampling_frequency_hz is None and rep != RepresentationType.PRE_EXTRACTED_FEATURES:
            raise MappingValidationError("sampling_frequency_hz must be explicitly declared for array EEG")

        sfreq = Field.declared(mapping.sampling_frequency_hz, source="mapping") if mapping.sampling_frequency_hz else Field.not_applicable()
        axes = ("trials", "channels", "time") if rep == RepresentationType.EPOCHED_EEG else (
            ("channels", "time") if rep == RepresentationType.CONTINUOUS_EEG else ("samples", "features")
        )
        channels = tuple(ChannelMeta(index=i, original_label=lab) for i, lab in enumerate(mapping.channel_labels)) if rep != RepresentationType.PRE_EXTRACTED_FEATURES else ()
        ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(payload.source_path).stem
        ver = payload.checksum_sha256[:16] if payload.checksum_sha256 else "unhashed"

        return EEGDataset(
            identity=DatasetIdentity(dataset_id=ds_id, dataset_version=ver, logical_name=Path(payload.source_path).name),
            representation_type=rep,
            data=arr,
            axes=axes,
            sampling_frequency=sfreq,
            units=Field.declared(mapping.units, source="mapping") if mapping.units else Field.unknown(),
            channels=channels,
            preprocessing_state=PreprocessingState(original_sfreq=sfreq, current_sfreq=sfreq) if rep != RepresentationType.PRE_EXTRACTED_FEATURES else PreprocessingState(),
            provenance=payload.provenance,
        )


def create_default_adapter_registry() -> AdapterRegistry:
    reg = AdapterRegistry()
    reg.register(ContainerEEGAdapter())
    reg.register(TabularFeatureAdapter())
    reg.register(ArrayEEGAdapter())
    return reg
