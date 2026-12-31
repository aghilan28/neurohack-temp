"""Foundation-backed container reader for EDF, EDF+, BDF, BDF+, FIF, and SET."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from emolab.contracts import Field, ProvenanceRecord

from ..exceptions import MalformedDatasetError, ReaderExecutionError
from ..payload import RawPayload
from .base import BaseReader, detect_file_format


class FoundationContainerReader(BaseReader):
    """Wraps ``foundation.eeg_ingestion`` and ``foundation.signal_processing`` loaders."""

    reader_id = "foundation_mne_container"
    supported_formats = ("EDF", "EDF+", "BDF", "BDF+", "FIF", "SET")

    def can_read(self, source: str | Path) -> bool:
        det = detect_file_format(source)
        return det.detected_format in self.supported_formats

    def inspect(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, preload_signal=False)

    def read(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, preload_signal=True)

    def _load(self, source: str | Path, *, preload_signal: bool) -> RawPayload:
        try:
            from foundation.eeg_ingestion.ingestion import load_eeg as foundation_load_eeg
            from foundation.signal_processing.preprocessing.loader import (
                RawSignalLoadError,
                load_raw_signal as foundation_load_raw_signal,
            )
        except ImportError as exc:
            raise ReaderExecutionError(
                "Optional dependency 'mne' is required to read EEG container files (EDF/BDF/FIF/SET)",
                context={"path": str(source), "reader": self.reader_id, "missing_dependency": "mne"},
            ) from exc
        path = str(source)
        parsed = foundation_load_eeg(path)
        if not parsed.parse_ok or parsed.detected_format is None:
            raise MalformedDatasetError(
                f"Foundation reader failed to parse {path}: {parsed.error}",
                context={"path": path, "reader": self.reader_id, "error": parsed.error},
            )

        fmt_val = parsed.detected_format.value
        fmt_family = parsed.detected_format.family
        ch_labels = tuple(ch.label for ch in parsed.channels)
        ch_units = tuple(ch.unit or "unknown" for ch in parsed.channels)
        ch_sfreqs = tuple(float(ch.sampling_frequency) for ch in parsed.channels)

        data = None
        axes = ("channels", "time")
        if preload_signal:
            try:
                data, sfreq, raw_ch_names = foundation_load_raw_signal(path, fmt_family)
                ch_labels = raw_ch_names
            except RawSignalLoadError as exc:
                raise ReaderExecutionError(
                    f"Failed to decode signal bytes for {path}: {exc}",
                    context={"path": path, "format": fmt_val},
                ) from exc
        else:
            sfreq = float(parsed.sampling_frequency)

        prov = ProvenanceRecord(
            source_id=Path(path).name,
            source_path=path,
            source_sha256=parsed.checksum_sha256 or None,
            component=self.reader_id,
        )

        return RawPayload(
            source_path=path,
            physical_format=fmt_val,
            reader_id=self.reader_id,
            checksum_sha256=parsed.checksum_sha256,
            data=data,
            axes=axes,
            sampling_frequency=Field.known(sfreq, source="container_header"),
            channel_labels=Field.known(ch_labels, source="container_header"),
            channel_units=Field.known(ch_units, source="container_header"),
            channel_sampling_frequencies=ch_sfreqs,
            annotations=parsed.annotations,
            raw_metadata={
                "source_metadata": parsed.source_metadata,
                "n_samples": parsed.n_samples,
                "duration_seconds": parsed.duration_seconds,
                "recording_start_time": parsed.recording_start_time,
                "patient_identifier": parsed.patient_identifier,
                "declared_format": parsed.declared_format.value if parsed.declared_format else None,
            },
            provenance=prov,
            parse_ok=True,
        )
