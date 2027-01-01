"""Domain-specific exceptions for emolab.ingest."""

from __future__ import annotations


class IngestionError(Exception):
    """Base exception for all Phase 3 dataset discovery, reading, and adaptation errors."""

    def __init__(self, message: str, *, context: dict | None = None) -> None:
        self.context = context or {}
        super().__init__(message)


class DatasetDiscoveryError(IngestionError):
    """Raised when dataset discovery fails (e.g. missing path, empty directory)."""


class UnsupportedFormatError(IngestionError):
    """Raised when a file format is unsupported or unrecognized."""


class AmbiguousFormatError(IngestionError):
    """Raised when multiple incompatible formats or readers claim the same file."""


class ReaderNotFoundError(IngestionError):
    """Raised when no registered reader can handle the detected format."""


class ReaderExecutionError(IngestionError):
    """Raised when a reader fails to inspect or parse a file."""


class MalformedDatasetError(IngestionError):
    """Raised when a dataset or container is corrupted or structurally invalid."""


class RepresentationDetectionError(IngestionError):
    """Raised when representation detection fails or is incompatible."""


class AmbiguousRepresentationError(IngestionError):
    """Raised when representation is ambiguous and requires explicit declaration."""


class AdapterNotFoundError(IngestionError):
    """Raised when no registered adapter can handle the dataset."""


class AmbiguousAdapterError(IngestionError):
    """Raised when multiple adapters claim the same dataset without explicit selection."""


class MappingValidationError(IngestionError):
    """Raised when semantic field or label mapping fails validation."""


class IngestionValidationError(IngestionError):
    """Raised when canonical EEGDataset validation fails."""


class UnsafeDatasetError(IngestionError):
    """Raised when untrusted input violates safety policies (e.g. pickle/object arrays)."""


class InterpretationError(IngestionError):
    """Raised when structural dataset interpretation fails or is ambiguous."""


class CompatibilityValidationError(IngestionError):
    """Raised when interpreted/resolved data fails canonical compatibility checks."""


class IdentityConflictError(MappingValidationError):
    """Raised when multiple identity sources disagree without an explicit override."""


class MetadataJoinError(MappingValidationError):
    """Raised when an explicit metadata table join fails key, type, or cardinality checks."""


class ChannelCompatibilityError(CompatibilityValidationError):
    """Raised when channel names, order, types, or selection violate the declared channel policy."""
