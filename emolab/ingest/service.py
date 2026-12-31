"""Canonical ingestion service coordinating discovery, reading, adaptation, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from emolab.config import EmolabConfig
from emolab.contracts import DatasetValidationResult, EEGDataset, ProvenanceRecord

from .adapters import (
    AdapterRegistry,
    MappingProposal,
    SemanticMapping,
    create_default_adapter_registry,
)
from .detection import RepresentationConfidence, RepresentationDetectionResult, detect_representation
from .discovery import DatasetDiscoveryResult, discover_dataset
from .exceptions import AmbiguousRepresentationError, IngestionValidationError
from .inspection import DatasetProfile, InspectionMode, inspect_dataset
from .readers import ReaderRegistry, create_default_reader_registry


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
        target_file = disc.files[0].path if disc.is_single_file else disc.candidate_data_files[0].path
        reader, _ = self.readers.select_for_file(target_file)
        payload = reader.inspect(target_file)
        adapter = self.adapters.select(payload, adapter_id=adapter_id)
        return adapter.inspect_mapping(payload)

    def ingest(
        self,
        source: str | Path,
        *,
        config: Optional[EmolabConfig] = None,
        mapping: Optional[SemanticMapping] = None,
        reader_id: Optional[str] = None,
        adapter_id: Optional[str] = None,
        reader_options: Optional[dict[str, Any]] = None,
    ) -> IngestionResult:
        """Discover, read, detect representation, adapt, and validate into ``EEGDataset``."""
        disc = discover_dataset(source)
        candidates = disc.files if disc.is_single_file else disc.candidate_data_files
        if not candidates:
            raise IngestionValidationError(f"No readable candidate data files found under {source}")
        target_file = candidates[0].path

        profile = inspect_dataset(target_file, mode=InspectionMode.STRUCTURAL, registry=self.readers)
        reader, _ = self.readers.select_for_file(target_file, reader_id=reader_id)
        opts = dict(reader_options or {})
        if mapping and mapping.array_key and "array_key" not in opts:
            opts["array_key"] = mapping.array_key
        payload = reader.read(target_file, options=opts)

        declared_rep = config.dataset.representation if config else None
        rep_det = detect_representation(payload, declared_representation=declared_rep)
        if rep_det.confidence in (
            RepresentationConfidence.AMBIGUOUS,
            RepresentationConfidence.UNKNOWN,
            RepresentationConfidence.INCOMPATIBLE,
        ):
            raise AmbiguousRepresentationError(
                f"Cannot ingest {target_file}: {rep_det.reason}",
                context={"path": target_file, "candidates": [c.value for c in rep_det.candidates]},
            )

        effective_mapping = mapping or SemanticMapping()
        eff_adapter_id = adapter_id or (config.dataset.adapter_id if config else None)
        adapter = self.adapters.select(payload, adapter_id=eff_adapter_id)
        dataset = adapter.adapt(payload, effective_mapping, config=config)

        validation = dataset.validate()
        if not validation.valid:
            raise IngestionValidationError(
                f"Canonical EEGDataset validation failed: {list(validation.errors)}",
                context={"errors": list(validation.errors)},
            )

        return IngestionResult(
            dataset=dataset,
            profile=profile,
            reader_id=reader.reader_id,
            adapter_id=adapter.adapter_id,
            mapping=effective_mapping,
            validation=validation,
            provenance=dataset.provenance,
            representation_detection=rep_det,
            warnings=validation.warnings,
        )
