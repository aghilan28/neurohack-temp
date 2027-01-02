"""Lightweight, memory-safe BIDS/EEG dataset inventory and validation report (Phase 2)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict

from .discovery import FileRole, discover_dataset
from .exceptions import IngestionValidationError
from .readers import ReaderRegistry, create_default_reader_registry


class RecordingInventoryItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    subject_id: str
    path: str
    events_path: Optional[str] = None
    sfreq_hz: Optional[float] = None
    n_channels: Optional[int] = None
    n_events_kept: int = 0
    unique_stimuli: int = 0
    valid: bool = True
    error: Optional[str] = None


class DatasetInventoryReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_path: str
    dataset_name: Optional[str] = None
    dataset_version: Optional[str] = None
    dataset_doi: Optional[str] = None
    expected_subjects: Optional[int] = None
    participants_tsv_count: Optional[int] = None
    discovered_subjects: tuple[str, ...]
    valid_subjects: tuple[str, ...]
    missing_subjects: tuple[str, ...]
    malformed_recordings: tuple[RecordingInventoryItem, ...]
    recordings: tuple[RecordingInventoryItem, ...]
    unique_stimuli: tuple[str, ...]
    sampling_frequencies_hz: tuple[float, ...]
    channel_counts: tuple[int, ...]
    valid: bool


def validate_bids_eeg_inventory(
    dataset_path: str | Path,
    *,
    expected_subjects: Optional[int] = None,
    target_field: Optional[str] = "binary_label",
    label_mapping: Optional[dict[str, int]] = None,
    readers: Optional[ReaderRegistry] = None,
    fail_on_incomplete: bool = False,
) -> DatasetInventoryReport:
    """Validate BIDS/EEG structure and metadata without loading raw EEG arrays into RAM."""
    root = Path(dataset_path)
    if not root.exists():
        raise IngestionValidationError(f"Dataset path does not exist: {root}")

    disc = discover_dataset(root)
    raw_cands = [
        f for f in disc.candidate_data_files
        if f.role in {FileRole.RAW_EEG, FileRole.PREPROCESSED_EEG}
    ]
    if not raw_cands:
        raise IngestionValidationError(f"No EEG recording files discovered under {root}")

    ds_name = None
    ds_ver = None
    ds_doi = None
    desc_p = root / "dataset_description.json"
    if desc_p.exists():
        try:
            desc = json.loads(desc_p.read_text(encoding="utf-8"))
            ds_name = desc.get("Name")
            ds_ver = desc.get("Version")
            ds_doi = desc.get("DatasetDOI")
        except Exception:
            pass

    part_ids: list[str] = []
    part_p = root / "participants.tsv"
    if part_p.exists():
        try:
            pdf = pd.read_csv(part_p, sep="\t")
            if "participant_id" in pdf.columns:
                part_ids = sorted(str(x).strip() for x in pdf["participant_id"].dropna().tolist())
        except Exception:
            pass

    reg = readers or create_default_reader_registry()
    norm_keys = {str(k).strip().lower() for k in label_mapping} if label_mapping else set()

    recordings: list[RecordingInventoryItem] = []
    malformed: list[RecordingInventoryItem] = []
    discovered_subjs: set[str] = set()
    valid_subjs: set[str] = set()
    all_stims: set[str] = set()
    sfreqs: set[float] = set()
    ch_counts: set[int] = set()

    for entry in raw_cands:
        fpath = Path(entry.path)
        m_sub = re.search(r"(sub-[A-Za-z0-9]+)", str(fpath))
        sid = m_sub.group(1) if m_sub else fpath.stem
        discovered_subjs.add(sid)

        ev_cand = Path(re.sub(r"_(?:eeg|ieeg|meg)\.[^.]+$", "_events.tsv", str(fpath)))
        if not ev_cand.exists():
            evs = sorted(fpath.parent.glob("*_events.tsv"))
            ev_cand = evs[0] if len(evs) == 1 else ev_cand

        try:
            rdr, _ = reg.select_for_file(fpath)
            pld = rdr.inspect(fpath)
            sf = float(pld.sampling_frequency.value) if pld.sampling_frequency.value is not None else None
            n_ch = len(pld.channel_labels.value or ())
            if sf is not None:
                sfreqs.add(sf)
            if n_ch > 0:
                ch_counts.add(n_ch)

            n_kept = 0
            rec_stims: set[str] = set()
            if ev_cand.exists():
                ev_df = pd.read_csv(ev_cand, sep="\t")
                col = target_field if (target_field and target_field in ev_df.columns) else (
                    "trial_type" if "trial_type" in ev_df.columns else None
                )
                if col and "onset" in ev_df.columns and "duration" in ev_df.columns:
                    for _, row in ev_df.iterrows():
                        dur = pd.to_numeric(row["duration"], errors="coerce")
                        if pd.isna(dur) or float(dur) <= 0.0:
                            continue
                        tok = str(row[col]).strip().lower() if not pd.isna(row[col]) else ""
                        if not tok or tok in {"n/a", "na", "nan", "none"}:
                            continue
                        if norm_keys and tok not in norm_keys:
                            continue
                        n_kept += 1
                        if "video_index" in ev_df.columns and not pd.isna(row["video_index"]):
                            st = str(row["video_index"]).strip()
                            rec_stims.add(st)
                            all_stims.add(st)

            item = RecordingInventoryItem(
                subject_id=sid,
                path=str(fpath),
                events_path=str(ev_cand) if ev_cand.exists() else None,
                sfreq_hz=sf,
                n_channels=n_ch,
                n_events_kept=n_kept,
                unique_stimuli=len(rec_stims),
                valid=(n_kept > 0 or not ev_cand.exists()),
                error=None if (n_kept > 0 or not ev_cand.exists()) else "Zero valid events after label filtering",
            )
            recordings.append(item)
            if item.valid:
                valid_subjs.add(sid)
            else:
                malformed.append(item)
        except Exception as exc:
            item = RecordingInventoryItem(
                subject_id=sid,
                path=str(fpath),
                events_path=str(ev_cand) if ev_cand.exists() else None,
                valid=False,
                error=str(exc),
            )
            recordings.append(item)
            malformed.append(item)

    missing_subjs = tuple(sorted(set(part_ids) - valid_subjs)) if part_ids else ()
    is_valid = (
        len(valid_subjs) > 0
        and len(malformed) == 0
        and (expected_subjects is None or len(valid_subjs) >= expected_subjects)
    )
    report = DatasetInventoryReport(
        dataset_path=str(root),
        dataset_name=ds_name,
        dataset_version=ds_ver,
        dataset_doi=ds_doi,
        expected_subjects=expected_subjects,
        participants_tsv_count=len(part_ids) if part_ids else None,
        discovered_subjects=tuple(sorted(discovered_subjs)),
        valid_subjects=tuple(sorted(valid_subjs)),
        missing_subjects=missing_subjs,
        malformed_recordings=tuple(malformed),
        recordings=tuple(recordings),
        unique_stimuli=tuple(sorted(all_stims)),
        sampling_frequencies_hz=tuple(sorted(sfreqs)),
        channel_counts=tuple(sorted(ch_counts)),
        valid=is_valid,
    )
    if fail_on_incomplete and not is_valid:
        raise IngestionValidationError(
            f"Dataset inventory validation failed: valid_subjects={len(valid_subjs)} "
            f"(expected={expected_subjects}), malformed={len(malformed)}, missing={list(missing_subjs)[:10]}"
        )
    return report
