"""Dataset inspection and DatasetProfile generation."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from emolab.contracts import Field

from .discovery import DatasetDiscoveryResult, discover_dataset
from .readers import ReaderRegistry, create_default_reader_registry


class InspectionMode(str, Enum):
    METADATA_ONLY = "metadata_only"
    STRUCTURAL = "structural"
    SAMPLED = "sampled"
    FULL_VALIDATION = "full_validation"


class DatasetProfile(BaseModel):
    """Machine-readable & human-summarizable profile of an unfamiliar dataset."""

    model_config = ConfigDict(frozen=True)

    dataset_root: str
    inspection_mode: InspectionMode
    file_count: int
    total_size_bytes: int
    directory_count: int
    detected_formats: dict[str, int]
    file_inventory: tuple[dict[str, Any], ...]
    signal_candidates: tuple[dict[str, Any], ...] = ()
    feature_candidates: tuple[dict[str, Any], ...] = ()
    candidate_columns: tuple[str, ...] = ()
    candidate_subject_fields: tuple[str, ...] = ()
    candidate_session_fields: tuple[str, ...] = ()
    candidate_trial_fields: tuple[str, ...] = ()
    candidate_stimulus_fields: tuple[str, ...] = ()
    candidate_label_fields: tuple[str, ...] = ()
    sampling_frequencies_observed: tuple[float, ...] = ()
    channel_counts_observed: tuple[int, ...] = ()
    missing_value_columns: dict[str, int] = {}
    quality_observations: tuple[str, ...] = ()
    representation_candidates: tuple[str, ...] = ()
    certainty_summary: dict[str, str] = {}

    def to_summary_text(self) -> str:
        lines = [
            f"Dataset Root: {self.dataset_root}",
            f"Files: {self.file_count} ({self.total_size_bytes} bytes) | Formats: {self.detected_formats}",
            f"Representation Candidates: {list(self.representation_candidates)}",
            f"Observed sfreq: {list(self.sampling_frequencies_observed)} | Channels: {list(self.channel_counts_observed)}",
            f"Candidate Label Fields: {list(self.candidate_label_fields)}",
        ]
        if self.quality_observations:
            lines.append(f"Quality Observations: {list(self.quality_observations)}")
        return "\n".join(lines)


_SUBJ_HINTS = ("subject", "participant", "subj", "pid")
_SESS_HINTS = ("session", "sess", "ses")
_TRIAL_HINTS = ("trial", "epoch", "segment")
_STIM_HINTS = ("stimulus", "stim", "video", "clip")
_LABEL_HINTS = ("label", "target", "emotion", "valence", "arousal", "class", "y")


def inspect_dataset(
    source: str | Path,
    *,
    mode: InspectionMode = InspectionMode.STRUCTURAL,
    registry: Optional[ReaderRegistry] = None,
) -> DatasetProfile:
    """Inspect a file or directory without running full training or tracking."""
    reg = registry or create_default_reader_registry()
    disc: DatasetDiscoveryResult = discover_dataset(source)

    formats: dict[str, int] = {}
    inv_records: list[dict[str, Any]] = []
    sig_cands: list[dict[str, Any]] = []
    feat_cands: list[dict[str, Any]] = []
    cols: list[str] = []
    sfreqs: set[float] = set()
    ch_counts: set[int] = set()
    missing_cols: dict[str, int] = {}
    quality_obs: list[str] = list(disc.warnings)
    rep_cands: set[str] = set()

    for entry in disc.files:
        inv_records.append({
            "relative_path": entry.relative_path,
            "size_bytes": entry.size_bytes,
            "category": entry.category.value,
            "accessible": entry.accessible,
        })
        if not entry.accessible:
            quality_obs.append(f"Inaccessible file: {entry.relative_path} ({entry.error})")
            continue
        if entry.size_bytes == 0:
            quality_obs.append(f"Empty file: {entry.relative_path}")

        if mode == InspectionMode.METADATA_ONLY:
            continue

        try:
            reader, det = reg.select_for_file(entry.path)
            fmt = det.detected_format or "UNKNOWN"
            formats[fmt] = formats.get(fmt, 0) + 1
            payload = reader.inspect(entry.path)
        except Exception as exc:
            formats["UNSUPPORTED_OR_ERROR"] = formats.get("UNSUPPORTED_OR_ERROR", 0) + 1
            quality_obs.append(f"{entry.relative_path}: {exc}")
            continue

        if payload.sampling_frequency.value is not None:
            sfreqs.add(float(payload.sampling_frequency.value))
        if payload.channel_labels.value is not None:
            ch_counts.add(len(payload.channel_labels.value))

        if payload.physical_format in {"EDF", "EDF+", "BDF", "BDF+", "FIF", "SET"}:
            sig_cands.append({
                "file": entry.relative_path,
                "format": payload.physical_format,
                "n_channels": len(payload.channel_labels.value or ()),
                "sfreq": payload.sampling_frequency.value,
            })
            rep_cands.add("continuous_eeg")
        elif payload.array_inventory:
            for k, (shape, dtype) in payload.array_inventory.items():
                sig_cands.append({"file": entry.relative_path, "key": k, "shape": shape, "dtype": dtype})
                if len(shape) == 3:
                    rep_cands.add("epoched_eeg")
                elif len(shape) == 2:
                    rep_cands.add("ambiguous_2d_matrix")
        elif payload.column_names:
            cols.extend(c for c in payload.column_names if c not in cols)
            feat_cands.append({
                "file": entry.relative_path,
                "n_columns": len(payload.column_names),
                "numeric_columns": len(payload.raw_metadata.get("numeric_columns", ())),
            })
            for mc, cnt in payload.raw_metadata.get("missing_counts", {}).items():
                missing_cols[mc] = missing_cols.get(mc, 0) + int(cnt)
            rep_cands.add("pre_extracted_features")

    subj_fields = tuple(c for c in cols if any(h in c.lower() for h in _SUBJ_HINTS))
    sess_fields = tuple(c for c in cols if any(h in c.lower() for h in _SESS_HINTS))
    trial_fields = tuple(c for c in cols if any(h in c.lower() for h in _TRIAL_HINTS))
    stim_fields = tuple(c for c in cols if any(h in c.lower() for h in _STIM_HINTS))
    label_fields = tuple(c for c in cols if any(h in c.lower() for h in _LABEL_HINTS))

    certainty = {
        "sampling_frequency": Field.known(sorted(sfreqs)).state.value if sfreqs else "unknown",
        "channels": Field.known(sorted(ch_counts)).state.value if ch_counts else "unknown",
        "representation": "ambiguous" if len(rep_cands) > 1 or "ambiguous_2d_matrix" in rep_cands else ("inferred" if rep_cands else "unknown"),
    }

    return DatasetProfile(
        dataset_root=disc.root_path,
        inspection_mode=mode,
        file_count=disc.total_files,
        total_size_bytes=sum(f.size_bytes for f in disc.files),
        directory_count=len(disc.directories),
        detected_formats=formats,
        file_inventory=tuple(inv_records),
        signal_candidates=tuple(sig_cands),
        feature_candidates=tuple(feat_cands),
        candidate_columns=tuple(cols),
        candidate_subject_fields=subj_fields,
        candidate_session_fields=sess_fields,
        candidate_trial_fields=trial_fields,
        candidate_stimulus_fields=stim_fields,
        candidate_label_fields=label_fields,
        sampling_frequencies_observed=tuple(sorted(sfreqs)),
        channel_counts_observed=tuple(sorted(ch_counts)),
        missing_value_columns=missing_cols,
        quality_observations=tuple(quality_obs),
        representation_candidates=tuple(sorted(rep_cands)),
        certainty_summary=certainty,
    )
