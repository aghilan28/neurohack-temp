"""Public API for Phase 3 Dataset Intelligence & Ingestion Engine."""

from __future__ import annotations

from .adapters import (
    AdapterRegistry,
    ArrayEEGAdapter,
    BaseDatasetAdapter,
    ContainerEEGAdapter,
    MappingProposal,
    SemanticMapping,
    TabularFeatureAdapter,
    create_default_adapter_registry,
)
from .detection import (
    RepresentationConfidence,
    RepresentationDetectionResult,
    detect_representation,
)
from .discovery import (
    DatasetDiscoveryResult,
    FileCategory,
    FileInventoryEntry,
    discover_dataset,
)
from .exceptions import (
    AdapterNotFoundError,
    AmbiguousAdapterError,
    AmbiguousFormatError,
    AmbiguousRepresentationError,
    DatasetDiscoveryError,
    IngestionError,
    IngestionValidationError,
    MalformedDatasetError,
    MappingValidationError,
    ReaderExecutionError,
    ReaderNotFoundError,
    RepresentationDetectionError,
    UnsafeDatasetError,
    UnsupportedFormatError,
)
from .inspection import DatasetProfile, InspectionMode, inspect_dataset
from .mapping import merge_semantic_mappings, semantic_mapping_from_config
from .payload import RawPayload
from .readers import (
    BaseReader,
    CsvReader,
    FormatDetectionResult,
    FoundationContainerReader,
    Hdf5Reader,
    MatReader,
    NpyReader,
    NpzReader,
    ReaderRegistry,
    create_default_reader_registry,
    detect_file_format,
)
from .service import IngestionResult, IngestionService

__all__ = [
    "AdapterNotFoundError",
    "AdapterRegistry",
    "AmbiguousAdapterError",
    "AmbiguousFormatError",
    "AmbiguousRepresentationError",
    "ArrayEEGAdapter",
    "BaseDatasetAdapter",
    "BaseReader",
    "ContainerEEGAdapter",
    "CsvReader",
    "DatasetDiscoveryError",
    "DatasetDiscoveryResult",
    "DatasetProfile",
    "FileCategory",
    "FileInventoryEntry",
    "FormatDetectionResult",
    "FoundationContainerReader",
    "Hdf5Reader",
    "IngestionError",
    "IngestionResult",
    "IngestionService",
    "IngestionValidationError",
    "InspectionMode",
    "MalformedDatasetError",
    "MappingProposal",
    "MappingValidationError",
    "MatReader",
    "NpyReader",
    "NpzReader",
    "RawPayload",
    "ReaderExecutionError",
    "ReaderNotFoundError",
    "ReaderRegistry",
    "RepresentationConfidence",
    "RepresentationDetectionError",
    "RepresentationDetectionResult",
    "SemanticMapping",
    "TabularFeatureAdapter",
    "UnsafeDatasetError",
    "UnsupportedFormatError",
    "create_default_adapter_registry",
    "create_default_reader_registry",
    "detect_file_format",
    "detect_representation",
    "discover_dataset",
    "inspect_dataset",
    "merge_semantic_mappings",
    "semantic_mapping_from_config",
]
