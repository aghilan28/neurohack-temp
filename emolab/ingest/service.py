"""Canonical ingestion service coordinating discovery, reading, adaptation, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from emolab.config import EmolabConfig, get_logger
from emolab.contracts import (
    DatasetIdentity,
    DatasetValidationResult,
    EEGDataset,
    Field,
    FieldState,
    OperationStatus,
    ProvenanceRecord,
    RepresentationType,
    SampleRef,
    WindowRef,
)
from emolab.tracking import full_sha256_bytes

from .adaptability_pipeline import AdaptabilityIngestionResult, AdaptabilityPipeline
from .adapters import (
    AdapterRegistry,
    MappingProposal,
    SemanticMapping,
    create_default_adapter_registry,
)
from .detection import RepresentationConfidence, RepresentationDetectionResult, detect_representation
from .discovery import DatasetDiscoveryResult, FileRole, discover_dataset
from .exceptions import AmbiguousRepresentationError, IngestionValidationError
from .harmonization import IdentityOverride, TargetTransformSpec
from .inspection import (
    DatasetInspectionReport,
    DatasetProfile,
    InspectionMode,
    inspect_dataset,
    inspect_dataset_full,
)
from .profile import DatasetProfileConfig, generate_draft_profile, save_dataset_profile
from .mapping import merge_semantic_mappings, semantic_mapping_from_config
from .readers import ReaderRegistry, create_default_reader_registry


_logger = get_logger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    dataset: Optional[EEGDataset]
    profile: DatasetProfile
    reader_id: str
    adapter_id: str
    mapping: SemanticMapping
    validation: DatasetValidationResult
    provenance: Optional[ProvenanceRecord]
    representation_detection: RepresentationDetectionResult
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionService:
    """High-level Phase 3 ingestion coordinator (decoupled from experiment tracking)."""

    def __init__(
        self,
        reader_registry: Optional[ReaderRegistry] = None,
        adapter_registry: Optional[AdapterRegistry] = None,
    ) -> None:
        self.readers = reader_registry or create_default_reader_registry()
        self.adapters = adapter_registry or create_default_adapter_registry()

    def inspect(
        self,
        source: str | Path,
        *,
        mode: InspectionMode = InspectionMode.STRUCTURAL,
    ) -> DatasetProfile:
        """Inspect a dataset without creating an experiment run."""
        return inspect_dataset(source, mode=mode, registry=self.readers)

    def inspect_full(
        self,
        source: str | Path,
        *,
        mode: InspectionMode = InspectionMode.STRUCTURAL,
        include_draft_profile: bool = True,
    ) -> DatasetInspectionReport:
        """Run full Phase 2 discovery, bounded structural inspection, and draft profile generation."""
        return inspect_dataset_full(
            source,
            mode=mode,
            registry=self.readers,
            include_draft_profile=include_draft_profile,
        )

    def write_draft_profile(
        self,
        source: str | Path,
        out_path: str | Path,
        *,
        mode: InspectionMode = InspectionMode.STRUCTURAL,
    ) -> DatasetProfileConfig:
        """Inspect ``source`` and write a reviewable draft YAML profile to ``out_path``."""
        rep = self.inspect_full(source, mode=mode, include_draft_profile=False)
        draft = generate_draft_profile(rep)
        save_dataset_profile(draft, out_path)
        return draft

    def ingest_with_profile(
        self,
        source: str | Path,
        *,
        profile: Optional[DatasetProfileConfig] = None,
        profile_path: Optional[str | Path] = None,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        overrides: tuple[IdentityOverride, ...] = (),
        target_transform: Optional[TargetTransformSpec] = None,
        channel_policy: str = "strict",
        allow_positional_identity: bool = False,
        require_confirmed_profile: bool = True,
    ) -> AdaptabilityIngestionResult:
        """Ingest and normalize a dataset governed by a confirmed YAML Dataset Profile."""
        return AdaptabilityPipeline().ingest(
            source,
            profile=profile,
            profile_path=profile_path,
            config=config,
            mapping=mapping,
            overrides=overrides,
            target_transform=target_transform,
            channel_policy=channel_policy,
            allow_positional_identity=allow_positional_identity,
            require_confirmed_profile=require_confirmed_profile,
        )

    def validate(
        self,
        source: str | Path,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        adapter_id: Optional[str] = None,
    ) -> MappingProposal:
        """Inspect mapping readiness and surface unresolved fields before full ingestion."""
        disc: DatasetDiscoveryResult = discover_dataset(source)
        if disc.is_single_file:
            target_file = disc.files[0].path
        else:
            raw_cands = [
                f for f in disc.candidate_data_files
                if f.role in {FileRole.RAW_EEG, FileRole.PREPROCESSED_EEG}
            ]
            target_file = raw_cands[0].path if raw_cands else disc.candidate_data_files[0].path
        reader, _ = self.readers.select_for_file(target_file)
        payload = reader.inspect(target_file)
        eff_adapter_id = adapter_id or (config.dataset.adapter_id if config else None)
        adapter = self.adapters.select(payload, adapter_id=eff_adapter_id)
        proposal = adapter.inspect_mapping(payload)
        base_map = semantic_mapping_from_config(config) if config is not None else None
        eff_map = merge_semantic_mappings(base_map, mapping)
        resolved_fields = dict(proposal.field_mappings)
        remaining_unresolved: list[str] = []
        for uf in proposal.unresolved_fields:
            if uf == "feature_columns" and eff_map.feature_columns:
                resolved_fields["feature_columns"] = "config_or_mapping"
            elif uf == "label_field" and eff_map.label_field:
                resolved_fields["label_field"] = eff_map.label_field
            elif uf == "labels" and (eff_map.label_field or eff_map.label_key or eff_map.label_mapping):
                resolved_fields["labels"] = "config_or_mapping"
            elif uf == "representation" and config is not None and config.dataset.representation is not None:
                resolved_fields["representation"] = config.dataset.representation.value
            elif uf == "sampling_frequency_hz" and eff_map.sampling_frequency_hz is not None:
                resolved_fields["sampling_frequency_hz"] = str(eff_map.sampling_frequency_hz)
            elif uf == "channel_labels" and eff_map.channel_labels:
                resolved_fields["channel_labels"] = f"{len(eff_map.channel_labels)} channels"
            else:
                remaining_unresolved.append(uf)
        return MappingProposal(
            adapter_id=proposal.adapter_id,
            proposed_representation=(
                config.dataset.representation.value
                if config is not None and config.dataset.representation is not None
                else proposal.proposed_representation
            ),
            field_mappings=resolved_fields,
            unresolved_fields=tuple(remaining_unresolved),
            requires_confirmation=bool(remaining_unresolved),
            notes=proposal.notes,
        )

    def ingest(
        self,
        source: str | Path,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        reader_id: Optional[str] = None,
        adapter_id: Optional[str] = None,
        reader_options: Optional[dict[str, Any]] = None,
        require_labels: Optional[bool] = None,
    ) -> IngestionResult:
        """Discover, read, detect representation, adapt, and validate into ``EEGDataset``."""
        disc = discover_dataset(source)
        if disc.is_single_file:
            candidates = disc.files
        else:
            raw_cands = [
                f for f in disc.candidate_data_files
                if f.role in {FileRole.RAW_EEG, FileRole.PREPROCESSED_EEG}
            ]
            if raw_cands:
                candidates = raw_cands
            else:
                role_cands = [
                    f for f in disc.candidate_data_files
                    if f.role in {
                        FileRole.PRE_EXTRACTED_FEATURES,
                        FileRole.UNRECOGNIZED,
                    }
                ]
                candidates = role_cands if role_cands else disc.candidate_data_files
        if not candidates:
            raise IngestionValidationError(f"No readable candidate data files found under {source}")

        base_mapping = semantic_mapping_from_config(config) if config is not None else None
        effective_mapping = merge_semantic_mappings(base_mapping, mapping)
        if require_labels is not None:
            effective_mapping = effective_mapping.model_copy(update={"require_labels": require_labels})
        eff_adapter_id = adapter_id or (config.dataset.adapter_id if config else None)
        declared_rep = config.dataset.representation if config else None
        opts = dict(reader_options or {})
        has_extra_keys = any((
            effective_mapping.label_key,
            effective_mapping.subject_key,
            effective_mapping.session_key,
            effective_mapping.trial_key,
            effective_mapping.stimulus_key,
            effective_mapping.group_key,
        ))
        if effective_mapping.array_key and "array_key" not in opts and not has_extra_keys:
            opts["array_key"] = effective_mapping.array_key

        def _ingest_one(
            fpath: str,
            *,
            role: Any = None,
        ) -> tuple[EEGDataset, DatasetProfile, str, str, RepresentationDetectionResult]:
            prof = inspect_dataset(fpath, mode=InspectionMode.STRUCTURAL, registry=self.readers)
            rdr, _ = self.readers.select_for_file(fpath, reader_id=reader_id)
            pld = rdr.read(fpath, options=opts)
            rdet = detect_representation(pld, declared_representation=declared_rep)
            if rdet.confidence in (
                RepresentationConfidence.AMBIGUOUS,
                RepresentationConfidence.UNKNOWN,
                RepresentationConfidence.INCOMPATIBLE,
            ):
                raise AmbiguousRepresentationError(
                    f"Cannot ingest {fpath}: {rdet.reason}",
                    context={"path": fpath, "candidates": [c.value for c in rdet.candidates]},
                )
            adp = self.adapters.select(pld, adapter_id=eff_adapter_id, role=role)
            ds_one = adp.adapt(pld, effective_mapping, config=config)
            return ds_one, prof, rdr.reader_id, adp.adapter_id, rdet

        if disc.is_single_file:
            target_file = candidates[0].path
            dataset, profile, rdr_id, adp_id, rep_det = _ingest_one(target_file, role=candidates[0].role)
            extra_meta: dict[str, Any] = {}
        else:
            datasets: list[EEGDataset] = []
            file_provs: list[dict[str, Any]] = []
            profile = inspect_dataset(candidates[0].path, mode=InspectionMode.STRUCTURAL, registry=self.readers)
            rdr_id, adp_id, rep_det = "", "", None
            total_files = len(candidates)
            for f_idx, cand in enumerate(candidates, start=1):
                _logger.info("[%d/%d] Ingesting %s", f_idx, total_files, Path(cand.path).name)
                ds_i, _, r_i, a_i, rd_i = _ingest_one(cand.path, role=cand.role)
                if ds_i.representation_type == RepresentationType.CONTINUOUS_EEG and config is not None:
                    if config.signal.units and ds_i.units.value and ds_i.units.value != config.signal.units:
                        from emolab.prep.units import convert_units

                        u_res = convert_units(ds_i.data, ds_i.units, config.signal.units)
                        ds_i = replace(
                            ds_i,
                            data=u_res.data,
                            units=Field.declared(u_res.target_unit, source="unit_conversion"),
                        )
                    if config.preprocessing.resample_hz and ds_i.sampling_frequency.value and float(ds_i.sampling_frequency.value) != float(config.preprocessing.resample_hz):
                        from emolab.prep.resampling import apply_resampling

                        _logger.info(
                            "[%d/%d] Resampling %s (%.1f Hz -> %.1f Hz)",
                            f_idx, total_files, Path(cand.path).name,
                            float(ds_i.sampling_frequency.value), float(config.preprocessing.resample_hz),
                        )
                        rs_res = apply_resampling(
                            ds_i.data,
                            ds_i.representation_type,
                            ds_i.sampling_frequency,
                            target_sfreq=float(config.preprocessing.resample_hz),
                        )
                        if rs_res.resampled:
                            new_sf = Field.declared(rs_res.target_sfreq, source="resampling")
                            ds_i = replace(
                                ds_i,
                                data=rs_res.data,
                                sampling_frequency=new_sf,
                                preprocessing_state=ds_i.preprocessing_state.model_copy(
                                    update={
                                        "current_sfreq": new_sf,
                                        "resampling_status": OperationStatus.PERFORMED,
                                    }
                                ),
                            )
                if not rdr_id:
                    rdr_id, adp_id, rep_det = r_i, a_i, rd_i
                prefix = f"f{f_idx - 1}_{Path(cand.path).stem}::"
                prefixed_samples = tuple(
                    SampleRef(
                        sample_id=f"{prefix}{s.sample_id}",
                        subject_id=s.subject_id,
                        session_id=s.session_id,
                        trial_id=s.trial_id,
                        stimulus_id=s.stimulus_id,
                        window_id=(
                            Field(
                                state=s.window_id.state,
                                value=f"{prefix}{s.window_id.value}",
                                source=s.window_id.source,
                                reason=s.window_id.reason,
                            )
                            if s.window_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.window_id.value is not None
                            else s.window_id
                        ),
                        group_id=s.group_id,
                    )
                    for s in ds_i.samples
                )
                prefixed_windows = tuple(
                    WindowRef(
                        window_id=f"{prefix}{w.window_id}",
                        parent_recording_id=w.parent_recording_id,
                        start_sample=w.start_sample,
                        end_sample=w.end_sample,
                    )
                    for w in ds_i.windows
                )
                datasets.append(replace(ds_i, samples=prefixed_samples, windows=prefixed_windows))
                file_provs.append({"path": cand.path, "sha256": ds_i.provenance.source_sha256 if ds_i.provenance else None})

            ref = datasets[0]
            for f_idx, other in enumerate(datasets[1:], start=1):
                offending = candidates[f_idx].path
                if other.representation_type != ref.representation_type:
                    raise IngestionValidationError(
                        f"Mixed representations in directory ({offending}): {ref.representation_type.value} vs {other.representation_type.value}"
                    )
                if other.sampling_frequency.value != ref.sampling_frequency.value:
                    raise IngestionValidationError(
                        f"Mismatched sampling_frequency in directory ({offending}): {ref.sampling_frequency.value} vs {other.sampling_frequency.value}"
                    )
                if tuple(c.original_label for c in other.channels) != tuple(c.original_label for c in ref.channels):
                    raise IngestionValidationError(f"Mismatched channel names/order in directory ({offending})")
                if tuple(c.channel_type for c in other.channels) != tuple(c.channel_type for c in ref.channels):
                    raise IngestionValidationError(f"Mismatched channel types in directory ({offending})")
                if other.units.value != ref.units.value:
                    raise IngestionValidationError(f"Mismatched units in directory ({offending}): {ref.units.value} vs {other.units.value}")
                if other.feature_names != ref.feature_names:
                    raise IngestionValidationError(f"Mismatched feature_names in directory ({offending})")
                if (other.label_spec is None) != (ref.label_spec is None) or (
                    other.label_spec and ref.label_spec and other.label_spec.class_names != ref.label_spec.class_names
                ):
                    raise IngestionValidationError(f"Mismatched label_spec in directory ({offending})")

            if ref.representation_type == RepresentationType.CONTINUOUS_EEG:
                from emolab.prep import WindowingConfig, WindowingEngine
                w_sec = config.features.window_sec if config else 4.0
                w_ov = config.features.overlap if config else 0.5
                w_cfg = WindowingConfig(window_sec=w_sec, overlap=w_ov)
                we = WindowingEngine()
                windowed_list: list[EEGDataset] = []
                for f_idx, ds_c in enumerate(datasets):
                    fpath = candidates[f_idx].path
                    has_ev = bool(ds_c.metadata.get("event_annotations") and ds_c.metadata.get("label_mapping_resolved"))
                    if effective_mapping.require_labels and ds_c.labels is None and not has_ev:
                        raise IngestionValidationError(
                            f"Unlabeled continuous recording in supervised directory: {fpath}"
                        )
                    if has_ev:
                        w_ds = we.segment_by_annotations(
                            ds_c, w_cfg, ds_c.metadata["event_annotations"], ds_c.metadata["label_mapping_resolved"]
                        ).dataset
                    else:
                        w_ds = we.segment(ds_c, w_cfg).dataset
                    _logger.info(
                        "[%d/%d] Windowed %s -> %d windows",
                        f_idx + 1, len(datasets), Path(fpath).name, len(w_ds.samples),
                    )
                    prefix = f"f{f_idx}_{Path(fpath).stem}::"
                    prefixed_w_samples = tuple(
                        SampleRef(
                            sample_id=f"{prefix}{s.sample_id}",
                            subject_id=s.subject_id,
                            session_id=s.session_id,
                            trial_id=s.trial_id,
                            stimulus_id=s.stimulus_id,
                            window_id=(
                                Field(
                                    state=s.window_id.state,
                                    value=f"{prefix}{s.window_id.value}",
                                    source=s.window_id.source,
                                    reason=s.window_id.reason,
                                )
                                if s.window_id.state in {FieldState.KNOWN, FieldState.DECLARED} and s.window_id.value is not None
                                else s.window_id
                            ),
                            group_id=s.group_id,
                        )
                        for s in w_ds.samples
                    )
                    windowed_list.append(replace(w_ds, samples=prefixed_w_samples))
                datasets = windowed_list
                ref = datasets[0]
            else:
                for f_idx, other in enumerate(datasets[1:], start=1):
                    offending = candidates[f_idx].path
                    if other.data.shape[1:] != ref.data.shape[1:]:
                        raise IngestionValidationError(f"Mismatched sample shape in directory ({offending}): {ref.data.shape[1:]} vs {other.data.shape[1:]}")
                    if (other.labels is None) != (ref.labels is None):
                        raise IngestionValidationError(f"Mixed labeled and unlabeled files in directory ({offending})")

            merged_data = np.concatenate([d.data for d in datasets], axis=0)
            merged_labels = np.concatenate([d.labels for d in datasets], axis=0) if ref.labels is not None else None
            merged_samples = tuple(s for d in datasets for s in d.samples)
            ds_id = config.dataset.dataset_id if config and config.dataset.dataset_id != "unspecified" else Path(source).name
            merged_sha = full_sha256_bytes(
                "|".join(str(p.get("sha256") or p["path"]) for p in file_provs).encode("utf-8")
            )
            dir_provenance = ProvenanceRecord(
                source_id=Path(source).name,
                source_path=str(source),
                source_sha256=merged_sha,
                component="ingestion_directory_merge",
                transformation_history=("directory_merge",),
                parameters={"file_count": len(file_provs)},
            )
            dataset = EEGDataset(
                identity=DatasetIdentity(dataset_id=ds_id, dataset_version="dir_merged", logical_name=Path(source).name),
                representation_type=ref.representation_type,
                data=merged_data,
                axes=ref.axes,
                sampling_frequency=ref.sampling_frequency,
                units=ref.units,
                channels=ref.channels,
                feature_names=ref.feature_names,
                samples=merged_samples,
                labels=merged_labels,
                label_spec=ref.label_spec,
                preprocessing_state=ref.preprocessing_state,
                provenance=dir_provenance,
                metadata={"directory_files": file_provs, "source_files": [c.path for c in candidates]},
            )
            extra_meta = {"directory_files": file_provs}

        validation = dataset.validate()
        if not validation.valid:
            raise IngestionValidationError(
                f"Canonical EEGDataset validation failed: {list(validation.errors)}",
                context={"errors": list(validation.errors)},
            )

        return IngestionResult(
            dataset=dataset,
            profile=profile,
            reader_id=rdr_id,
            adapter_id=adp_id,
            mapping=effective_mapping,
            validation=validation,
            provenance=dataset.provenance,
            representation_detection=rep_det,
            warnings=validation.warnings,
            metadata=extra_meta,
        )
