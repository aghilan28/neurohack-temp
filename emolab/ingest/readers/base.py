"""Base reader interface, format detection, and ReaderRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ..exceptions import AmbiguousFormatError, ReaderExecutionError, ReaderNotFoundError, UnsupportedFormatError
from ..payload import RawPayload


@dataclass(frozen=True)
class FormatDetectionResult:
    """Separates signature-detected format from advisory extension."""

    detected_format: Optional[str]
    probable_format: Optional[str]
    declared_format: Optional[str]
    confidence: str  # "confirmed" | "probable" | "ambiguous" | "unsupported"
    reason: str = ""


class BaseReader(ABC):
    """Abstract base class for physical file-format readers."""

    reader_id: str = ""
    supported_formats: tuple[str, ...] = ()

    @abstractmethod
    def can_read(self, source: str | Path) -> bool:
        """Return True if this reader can handle ``source`` based on content/structure."""

    @abstractmethod
    def inspect(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        """Inspect metadata/structure without unnecessarily loading full numerical arrays."""

    @abstractmethod
    def read(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        """Read full physical payload into ``RawPayload``."""


def detect_file_format(source: str | Path) -> FormatDetectionResult:
    """Detect physical format from magic bytes/headers rather than extension alone."""
    path = Path(source)
    if not path.exists() or not path.is_file():
        return FormatDetectionResult(None, None, None, "unsupported", f"File not found: {path}")

    ext = path.suffix.lower()
    with open(path, "rb") as fh:
        header = fh.read(1024)

    # NumPy .npy magic: \x93NUMPY
    if header.startswith(b"\x93NUMPY"):
        return FormatDetectionResult("NPY", "NPY", ext.lstrip(".").upper() or "NPY", "confirmed", "NumPy NPY magic bytes")

    # ZIP / NPZ magic: PK\x03\x04
    if header.startswith(b"PK\x03\x04") and ext == ".npz":
        return FormatDetectionResult("NPZ", "NPZ", "NPZ", "confirmed", "ZIP archive with .npz extension")

    # Lazy import of foundation sniffer (pulls in mne) only for non-NPY/NPZ/CSV candidates
    if ext in {".csv", ".tsv"} and not header.startswith((b"0       ", b"\x89HDF", b"MATLAB", b"FIFF")):
        return FormatDetectionResult("CSV", "CSV", ext.lstrip(".").upper(), "confirmed", "Delimited tabular text file")

    try:
        from foundation.eeg_ingestion.ingestion import detect_format as foundation_detect_format
    except ImportError as exc:
        if ext in {".edf", ".bdf", ".fif", ".set"}:
            raise ReaderExecutionError(
                "Optional dependency 'mne' is required to inspect/read EEG container formats (EDF/BDF/FIF/SET)",
                context={"path": str(path), "missing_dependency": "mne"},
            ) from exc
        det_enum, decl_enum = None, None
    else:
        det_enum, decl_enum = foundation_detect_format(str(path))

    det_val = det_enum.value if det_enum is not None else None
    decl_val = decl_enum.value if decl_enum is not None else (ext.lstrip(".").upper() if ext else None)

    # Disambiguate MATLAB (.mat) and HDF5 (.h5/.hdf5) vs EEGLAB (.set) — all share HDF5/MATLAB magic bytes
    if det_val == "SET" and ext == ".mat":
        return FormatDetectionResult("MAT", "MAT", "MAT", "confirmed", "MATLAB header with .mat extension")
    if det_val == "SET" and ext in {".h5", ".hdf5"}:
        return FormatDetectionResult("HDF5", "HDF5", "HDF5", "confirmed", "HDF5 header with .h5/.hdf5 extension")
    if det_val is not None:
        if decl_val and decl_val != det_val and not (det_val.startswith(decl_val)):
            return FormatDetectionResult(
                det_val, det_val, decl_val, "confirmed",
                f"Header signature ({det_val}) overrides misleading extension ({ext})",
            )
        return FormatDetectionResult(det_val, det_val, decl_val, "confirmed", "Matched foundation signature")

    # HDF5 magic: \x89HDF\r\n\x1a\n (when not .set/.mat)
    if header.startswith(b"\x89HDF\r\n\x1a\n"):
        fmt = "MAT" if ext == ".mat" else "HDF5"
        return FormatDetectionResult(fmt, fmt, decl_val, "confirmed", "HDF5 signature")

    # CSV/TSV text heuristic (only if extension matches and bytes are valid UTF-8/ASCII text)
    if ext in {".csv", ".tsv"}:
        try:
            text_sample = header.decode("utf-8")
            if "\x00" not in text_sample:
                fmt = "CSV"
                return FormatDetectionResult(fmt, fmt, fmt, "probable", "UTF-8 delimited text")
        except UnicodeDecodeError:
            pass

    return FormatDetectionResult(None, None, decl_val, "unsupported", f"Unrecognized file signature for {path.name}")


class ReaderRegistry:
    """Registry mapping physical formats to ``BaseReader`` instances."""

    def __init__(self) -> None:
        self._readers: dict[str, BaseReader] = {}
        self._format_map: dict[str, list[str]] = {}

    def register(self, reader: BaseReader) -> None:
        if not reader.reader_id:
            raise ValueError("Reader must define a non-empty reader_id")
        if reader.reader_id in self._readers:
            raise ValueError(f"Duplicate reader registration: {reader.reader_id!r}")
        self._readers[reader.reader_id] = reader
        for fmt in reader.supported_formats:
            key = fmt.upper()
            self._format_map.setdefault(key, []).append(reader.reader_id)

    def get(self, reader_id: str) -> BaseReader:
        if reader_id not in self._readers:
            raise ReaderNotFoundError(f"Reader not registered: {reader_id!r}")
        return self._readers[reader_id]

    def list_readers(self) -> tuple[str, ...]:
        return tuple(sorted(self._readers.keys()))

    def select_for_file(
        self,
        source: str | Path,
        *,
        reader_id: Optional[str] = None,
        declared_format: Optional[str] = None,
    ) -> tuple[BaseReader, FormatDetectionResult]:
        if reader_id is not None:
            reader = self.get(reader_id)
            det = detect_file_format(source)
            return reader, det

        det = detect_file_format(source)
        fmt = det.detected_format or (declared_format.upper() if declared_format else None)
        if fmt is None:
            raise UnsupportedFormatError(
                f"Unsupported or unrecognized format for {source}: {det.reason}",
                context={"path": str(source), "declared_format": det.declared_format},
            )

        candidates = [self._readers[rid] for rid in self._format_map.get(fmt.upper(), []) if self._readers[rid].can_read(source)]
        if not candidates:
            raise ReaderNotFoundError(
                f"No registered reader can read format {fmt!r} for {source}",
                context={"path": str(source), "format": fmt},
            )
        if len(candidates) > 1:
            raise AmbiguousFormatError(
                f"Multiple readers {[c.reader_id for c in candidates]} claim {source}; specify reader_id explicitly",
                context={"path": str(source), "candidates": [c.reader_id for c in candidates]},
            )
        return candidates[0], det
