"""Foundation-backed container reader for EDF, EDF+, BDF, BDF+, FIF, and SET."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from emolab.contracts import Field, ProvenanceRecord

from ..exceptions import MalformedDatasetError, ReaderExecutionError
from ..payload import RawPayload
from .base import BaseReader, detect_file_format


def _normalize_annotations(raw_annotations: Any, duration_seconds: Optional[float], path: str) -> tuple[dict[str, Any], ...]:
    """Normalize tuple/dict annotations into canonical ``{onset_sec, duration_sec, description}`` dicts."""
    if not raw_annotations:
        return ()
    norm: list[dict[str, Any]] = []
    for idx, ann in enumerate(raw_annotations):
        if isinstance(ann, dict):
            onset = ann.get("onset_sec", ann.get("onset"))
            dur = ann.get("duration_sec", ann.get("duration", 0.0))
            desc = ann.get("description", "")
        elif isinstance(ann, (tuple, list)) and len(ann) >= 3:
            onset, dur, desc = ann[0], ann[1], ann[2]
        else:
            raise MalformedDatasetError(
                f"Unsupported annotation format at index {idx} in {path}: {ann!r}"
            )
        try:
            onset_f = float(onset)
            dur_f = float(dur)
        except (TypeError, ValueError) as exc:
            raise MalformedDatasetError(f"Non-numeric annotation timing at index {idx} in {path}: {ann!r}") from exc
        if not np.isfinite(onset_f) or not np.isfinite(dur_f) or onset_f < 0.0 or dur_f < 0.0:
            raise MalformedDatasetError(f"Invalid annotation timing (onset={onset_f}, duration={dur_f}) in {path}")
        if duration_seconds is not None and onset_f > float(duration_seconds) + 1e-6:
            raise MalformedDatasetError(
                f"Annotation onset {onset_f}s exceeds recording duration {duration_seconds}s in {path}"
            )
        desc_s = str(desc).strip()
        if not desc_s:
            raise MalformedDatasetError(f"Empty annotation description at index {idx} in {path}")
        norm.append({"onset_sec": onset_f, "duration_sec": dur_f, "description": desc_s})
    return tuple(norm)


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
        header_ch_units = tuple(ch.unit or "unknown" for ch in parsed.channels)
        ch_units = header_ch_units
        ch_sfreqs = tuple(float(ch.sampling_frequency) for ch in parsed.channels)

        data = None
        axes = ("channels", "time")
        if preload_signal:
            try:
                data, sfreq, raw_ch_names = foundation_load_raw_signal(path, fmt_family)
                ch_labels = raw_ch_names
                # NV-02: MNE raw.get_data() always returns SI Volts ('V') regardless of container header unit.
                ch_units = tuple("V" for _ in ch_labels)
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
            annotations=_normalize_annotations(parsed.annotations, parsed.duration_seconds, path),
            raw_metadata={
                "source_metadata": parsed.source_metadata,
                "header_channel_units": header_ch_units,
                "n_samples": parsed.n_samples,
                "duration_seconds": parsed.duration_seconds,
                "recording_start_time": parsed.recording_start_time,
                "patient_identifier": parsed.patient_identifier,
                "declared_format": parsed.declared_format.value if parsed.declared_format else None,
            },
            provenance=prov,
            parse_ok=True,
        )
