"""Dataset inspection and DatasetProfile generation."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
import re
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from emolab.contracts import Field

from .discovery import DatasetDiscoveryResult, FileCategory, FileRole, discover_dataset
from .profile import generate_draft_profile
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


class ReadinessStatus(str, Enum):
    READY_FOR_PROFILE_REVIEW = "ready_for_profile_review"
    REQUIRES_CONFIGURATION = "requires_configuration"
    PARTIALLY_INSPECTABLE = "partially_inspectable"
    UNSUPPORTED = "unsupported"
    INSPECTION_FAILED = "inspection_failed"


class DatasetInspectionReport(BaseModel):
    """Structured Phase 2 inspection report distinguishing observed, inferred, and unresolved findings."""

    model_config = ConfigDict(frozen=True)

    dataset_summary: dict[str, Any]
    file_inventory: tuple[dict[str, Any], ...]
    file_role_classifications: dict[str, tuple[str, ...]]
    supported_formats: dict[str, int]
    unsupported_formats: tuple[str, ...]
    signal_characteristics: dict[str, Any]
    channel_info: dict[str, Any]
    sampling_info: dict[str, Any]
    mat_hdf5_structures: tuple[dict[str, Any], ...] = ()
    candidate_trial_organization: dict[str, Any] = {}
    label_and_rating_info: dict[str, Any] = {}
    identity_and_metadata_info: dict[str, Any] = {}
    preprocessing_indicators: dict[str, Any] = {}
    uncertainties: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    ingestion_blockers: tuple[str, ...] = ()
    required_user_decisions: tuple[str, ...] = ()
    readiness_status: ReadinessStatus
    draft_profile: Optional[dict[str, Any]] = None
    limit_reached: bool = False


_RATING_HINTS = ("valence", "arousal", "dominance", "liking", "rating", "score")
_SUBJ_PATH_RE = re.compile(r"(?:^|[/\\_-])(sub(?:j|ject)?[-_]?[A-Za-z0-9]+|s\d{1,4})(?:[/\\_-]|$)", re.IGNORECASE)
_SESS_PATH_RE = re.compile(r"(?:^|[/\\_-])(ses(?:s|sion)?[-_]?[A-Za-z0-9]+)(?:[/\\_-]|$)", re.IGNORECASE)


def _inspect_mat_hdf5_structure(
    path: str,
    fmt: str,
    *,
    max_depth: int = 4,
    max_entries: int = 64,
) -> dict[str, Any]:
    """Bounded structural inspection for MAT v5/v7.3 and HDF5 without loading full signals or pickles."""
    info: dict[str, Any] = {
        "file": Path(path).name,
        "format": fmt,
        "variables": [],
        "groups": [],
        "has_cell_arrays": False,
        "has_struct_arrays": False,
        "has_hdf5_references": False,
        "variable_length_candidates": [],
        "truncated": False,
        "limitations": [],
    }
    try:
        with open(path, "rb") as fh:
            is_h5 = fh.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError as exc:
        info["limitations"].append(f"Cannot open file: {exc}")
        return info

    if is_h5:
        try:
            import h5py

            with h5py.File(path, "r") as hf:
                groups: list[str] = []
                datasets: list[dict[str, Any]] = []
                count = 0

                def _visit(name: str, obj: Any) -> None:
                    nonlocal count
                    depth = len(name.split("/"))
                    if depth > max_depth or count >= max_entries:
                        info["truncated"] = True
                        return
                    count += 1
                    if isinstance(obj, h5py.Group):
                        groups.append(name)
                    elif isinstance(obj, h5py.Dataset):
                        dtype_str = str(obj.dtype)
                        is_ref = "ref" in dtype_str.lower() or h5py.check_ref_dtype(obj.dtype) is not None
                        if is_ref:
                            info["has_hdf5_references"] = True
                            info["variable_length_candidates"].append(name)
                        datasets.append({"name": name, "shape": tuple(int(d) for d in obj.shape), "dtype": dtype_str})

                hf.visititems(_visit)
                info["groups"] = groups
                info["variables"] = datasets
        except Exception as exc:
            info["limitations"].append(f"HDF5 inspection error: {exc}")
    else:
        try:
            from scipy.io import whosmat

            entries = whosmat(path)
            if len(entries) > max_entries:
                info["truncated"] = True
                entries = entries[:max_entries]
            vars_out: list[dict[str, Any]] = []
            for name, shape, dtype_cls in entries:
                if name.startswith("__"):
                    continue
                dcls = str(dtype_cls)
                if "cell" in dcls.lower():
                    info["has_cell_arrays"] = True
                    info["variable_length_candidates"].append(name)
                if "struct" in dcls.lower():
                    info["has_struct_arrays"] = True
                vars_out.append({"name": name, "shape": tuple(int(d) for d in shape), "dtype_class": dcls})
            info["variables"] = vars_out
        except Exception as exc:
            info["limitations"].append(f"MAT v5 inspection error: {exc}")
    return info


def _inspect_metadata_table(payload: Any, rel_path: str) -> dict[str, Any]:
    """Inspect a tabular CSV/TSV payload without performing joins."""
    df = payload.tabular_data
    cols = list(payload.column_names)
    dtypes = {str(c): str(df[c].dtype) for c in df.columns} if df is not None else {}
    n_rows = int(len(df)) if df is not None else 0
    missing = dict(payload.raw_metadata.get("missing_counts", {}))
    dup_keys = []
    if df is not None and n_rows > 0:
        for c in cols:
            if any(h in c.lower() for h in (*_SUBJ_HINTS, *_SESS_HINTS, *_TRIAL_HINTS, "id", "file")):
                if df[c].dropna().duplicated().any():
                    dup_keys.append(c)
    return {
        "file": rel_path,
        "columns": cols,
        "dtypes": dtypes,
        "row_count": n_rows,
        "missing_counts": missing,
        "duplicate_candidate_keys": dup_keys,
        "candidate_join_keys": [c for c in cols if any(h in c.lower() for h in (*_SUBJ_HINTS, "id", "file", "path"))],
    }


def inspect_dataset_full(
    source: str | Path,
    *,
    mode: InspectionMode = InspectionMode.STRUCTURAL,
    registry: Optional[ReaderRegistry] = None,
    include_draft_profile: bool = True,
    max_files: int = 10_000,
    max_depth: int = 16,
    max_struct_entries: int = 64,
    discovery: Optional[DatasetDiscoveryResult] = None,
) -> DatasetInspectionReport:
    """Comprehensive Phase 2 dataset discovery, bounded structural inspection, and draft profile generation."""
    reg = registry or create_default_reader_registry()
    if discovery is not None:
        disc = discovery
    else:
        try:
            disc = discover_dataset(source, max_files=max_files, max_depth=max_depth, allow_empty=True)
        except Exception as exc:
            return DatasetInspectionReport(
                dataset_summary={"dataset_root": str(source), "file_count": 0},
                file_inventory=(),
                file_role_classifications={},
                supported_formats={},
                unsupported_formats=(),
                signal_characteristics={},
                channel_info={},
                sampling_info={},
                ingestion_blockers=(str(exc),),
                readiness_status=ReadinessStatus.INSPECTION_FAILED,
            )

    if not disc.files:
        return DatasetInspectionReport(
            dataset_summary={"dataset_root": disc.root_path, "file_count": 0},
            file_inventory=(),
            file_role_classifications={},
            supported_formats={},
            unsupported_formats=(),
            signal_characteristics={},
            channel_info={},
            sampling_info={},
            warnings=disc.warnings,
            ingestion_blockers=("Dataset directory contains 0 discoverable files",),
            readiness_status=ReadinessStatus.UNSUPPORTED,
            limit_reached=disc.limit_reached,
        )

    role_map: dict[str, list[str]] = {}
    inv_records: list[dict[str, Any]] = []
    supported_fmts: dict[str, int] = {}
    unsupported_files: list[str] = []
    sfreqs: set[float] = set()
    units_set: set[str] = set()
    ch_counts: set[int] = set()
    ch_names_sample: tuple[str, ...] = ()
    rep_cands: set[str] = set()
    mat_h5_structs: list[dict[str, Any]] = []
    meta_tables: list[dict[str, Any]] = []
    cand_cols: list[str] = []
    rating_cols: list[str] = []
    subj_patterns: set[str] = set()
    sess_patterns: set[str] = set()
    warnings: list[str] = list(disc.warnings)
    uncertainties: list[str] = []
    blockers: list[str] = []
    decisions: list[str] = []
    prep_notes: list[str] = []

    for entry in disc.files:
        role_map.setdefault(entry.role.value, []).append(entry.relative_path)
        m_sub = _SUBJ_PATH_RE.search(entry.relative_path)
        if m_sub:
            subj_patterns.add(m_sub.group(1))
        m_ses = _SESS_PATH_RE.search(entry.relative_path)
        if m_ses:
            sess_patterns.add(m_ses.group(1))

        rec: dict[str, Any] = {
            "relative_path": entry.relative_path,
            "filename": entry.filename,
            "extension": entry.extension,
            "size_bytes": entry.size_bytes,
            "category": entry.category.value,
            "role": entry.role.value,
            "confidence": entry.confidence.value,
            "accessible": entry.accessible,
            "reader": None,
            "inspection_status": "skipped",
        }
        if not entry.accessible:
            rec["inspection_status"] = "inaccessible"
            warnings.append(f"Inaccessible file: {entry.relative_path} ({entry.error})")
            inv_records.append(rec)
            continue

        if entry.category in {FileCategory.UNSUPPORTED, FileCategory.IGNORED}:
            if entry.category == FileCategory.UNSUPPORTED:
                unsupported_files.append(entry.relative_path)
            inv_records.append(rec)
            continue

        if mode == InspectionMode.METADATA_ONLY:
            inv_records.append(rec)
            continue

        try:
            reader, det = reg.select_for_file(entry.path)
            fmt = det.detected_format or "UNKNOWN"
            rec["reader"] = reader.reader_id
            rec["detected_format"] = fmt
            supported_fmts[fmt] = supported_fmts.get(fmt, 0) + 1
            payload = reader.inspect(entry.path)
            rec["inspection_status"] = "ok"
        except Exception as exc:
            rec["inspection_status"] = "error"
            rec["error"] = str(exc)
            unsupported_files.append(entry.relative_path)
            warnings.append(f"{entry.relative_path}: {exc}")
            inv_records.append(rec)
            continue

        if payload.sampling_frequency.value is not None:
            sfreqs.add(float(payload.sampling_frequency.value))
        if payload.channel_units.value:
            for u in payload.channel_units.value:
                if u and str(u).lower() != "unknown":
                    units_set.add(str(u))
        if payload.channel_labels.value is not None:
            ch_counts.add(len(payload.channel_labels.value))
            if not ch_names_sample:
                ch_names_sample = tuple(payload.channel_labels.value)

        if payload.physical_format in {"EDF", "EDF+", "BDF", "BDF+", "FIF", "SET"}:
            rep_cands.add("continuous_eeg")
            if payload.raw_metadata.get("filter_info"):
                prep_notes.append(f"{entry.relative_path}: {payload.raw_metadata['filter_info']}")
        elif payload.physical_format in {"MAT", "HDF5"}:
            st = _inspect_mat_hdf5_structure(entry.path, payload.physical_format, max_entries=max_struct_entries)
            mat_h5_structs.append(st)
            if st["truncated"]:
                warnings.append(f"Structural inspection truncated at {max_struct_entries} entries for {entry.relative_path}")
            for v in st.get("variables", []):
                shp = v.get("shape", ())
                if len(shp) == 3:
                    rep_cands.add("epoched_eeg")
                elif len(shp) == 2:
                    rep_cands.add("ambiguous_2d_matrix")
        elif payload.array_inventory:
            for _, (shape, _) in payload.array_inventory.items():
                if len(shape) == 3:
                    rep_cands.add("epoched_eeg")
                elif len(shape) == 2:
                    rep_cands.add("ambiguous_2d_matrix")
        elif payload.column_names:
            cand_cols.extend(c for c in payload.column_names if c not in cand_cols)
            rating_cols.extend(c for c in payload.column_names if any(h in c.lower() for h in _RATING_HINTS) and c not in rating_cols)
            meta_tables.append(_inspect_metadata_table(payload, entry.relative_path))
            if entry.role == FileRole.PRE_EXTRACTED_FEATURES:
                rep_cands.add("pre_extracted_features")

        inv_records.append(rec)

    subj_fields = tuple(c for c in cand_cols if any(h in c.lower() for h in _SUBJ_HINTS))
    lbl_fields = tuple(c for c in cand_cols if any(h in c.lower() for h in _LABEL_HINTS))

    if not sfreqs and "pre_extracted_features" not in rep_cands:
        uncertainties.append("Sampling frequency is unresolved (requires profile or config declaration)")
        decisions.append("Specify sampling.sfreq_hz")
    if len(sfreqs) > 1:
        warnings.append(f"Multiple sampling frequencies observed: {sorted(sfreqs)}")
    if not ch_names_sample and "pre_extracted_features" not in rep_cands:
        uncertainties.append("Channel labels are unresolved")
    if not lbl_fields and not rating_cols:
        uncertainties.append("No obvious label or rating columns detected")
        decisions.append("Confirm label source and mapping")
    if "ambiguous_2d_matrix" in rep_cands:
        uncertainties.append("2-D array detected; continuous_eeg vs pre_extracted_features requires confirmation")
        decisions.append("Confirm structure.representation and axes.order")

    if not supported_fmts:
        status = ReadinessStatus.UNSUPPORTED
        blockers.append("No supported readable files found")
    elif blockers:
        status = ReadinessStatus.PARTIALLY_INSPECTABLE
    elif decisions or uncertainties:
        status = ReadinessStatus.REQUIRES_CONFIGURATION
    else:
        status = ReadinessStatus.READY_FOR_PROFILE_REVIEW

    report = DatasetInspectionReport(
        dataset_summary={
            "dataset_root": disc.root_path,
            "file_count": disc.total_files,
            "supported_file_count": sum(supported_fmts.values()),
            "unsupported_file_count": len(unsupported_files),
            "directory_count": len(disc.directories),
            "observed_subject_folder_tokens": sorted(subj_patterns),
            "observed_session_folder_tokens": sorted(sess_patterns),
        },
        file_inventory=tuple(inv_records),
        file_role_classifications={k: tuple(v) for k, v in sorted(role_map.items())},
        supported_formats=supported_fmts,
        unsupported_formats=tuple(unsupported_files),
        signal_characteristics={"representation_candidates": sorted(rep_cands)},
        channel_info={"observed_counts": sorted(ch_counts), "observed_names": ch_names_sample},
        sampling_info={"observed_sfreqs_hz": sorted(sfreqs), "observed_units": sorted(units_set)},
        mat_hdf5_structures=tuple(mat_h5_structs),
        candidate_trial_organization={"variable_length_candidates": [v for s in mat_h5_structs for v in s.get("variable_length_candidates", [])]},
        label_and_rating_info={"candidate_label_fields": lbl_fields, "candidate_rating_fields": tuple(rating_cols)},
        identity_and_metadata_info={"candidate_subject_fields": subj_fields, "metadata_tables": meta_tables},
        preprocessing_indicators={"documented_notes": prep_notes, "status": "observed" if prep_notes else "unknown"},
        uncertainties=tuple(uncertainties),
        warnings=tuple(warnings),
        ingestion_blockers=tuple(blockers),
        required_user_decisions=tuple(decisions),
        readiness_status=status,
        limit_reached=disc.limit_reached,
    )
    if include_draft_profile:
        draft = generate_draft_profile(report).model_dump(mode="json")
        report = report.model_copy(update={"draft_profile": draft})
    return report
