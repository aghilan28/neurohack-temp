"""Physical file-format readers and default registry."""

from __future__ import annotations

from .base import BaseReader, FormatDetectionResult, ReaderRegistry, detect_file_format
from .csv_reader import CsvReader
from .foundation_reader import FoundationContainerReader
from .mat_hdf5_reader import Hdf5Reader, MatReader
from .numpy_reader import NpyReader, NpzReader


def create_default_reader_registry() -> ReaderRegistry:
    """Create a ``ReaderRegistry`` pre-populated with all verified Phase 3 readers."""
    reg = ReaderRegistry()
    reg.register(FoundationContainerReader())
    reg.register(NpyReader())
    reg.register(NpzReader())
    reg.register(CsvReader())
    reg.register(MatReader())
    reg.register(Hdf5Reader())
    return reg


__all__ = [
    "BaseReader",
    "CsvReader",
    "FormatDetectionResult",
    "FoundationContainerReader",
    "Hdf5Reader",
    "MatReader",
    "NpyReader",
    "NpzReader",
    "ReaderRegistry",
    "create_default_reader_registry",
    "detect_file_format",
]
