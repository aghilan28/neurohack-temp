"""Minimum Phase 2 provenance and hashing interfaces.

Reuses ``foundation.provenance.provenance`` and explicitly distinguishes
full 64-char SHA-256 cryptographic digests from 16-char shortened display IDs.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any, Optional

import numpy as np

from foundation.provenance.provenance import (
    canonical_json,
    content_id,
    full_sha256,
    hash_array,
    hash_obj,
    sha256_of_file,
)

from emolab.config import EmolabConfig, serialize_config
from emolab.contracts import ProvenanceRecord


def full_sha256_bytes(data: bytes) -> str:
    """Return the full 64-char SHA-256 hex digest of raw bytes."""
    return full_sha256(data)


def full_sha256_file(path: str | Path) -> str:
    """Return the full 64-char SHA-256 hex digest of a file on disk."""
    return sha256_of_file(str(path))


def short_id(prefix: str, payload: Any) -> str:
    """Return a shortened 16-char content-derived display identifier (NOT full SHA-256)."""
    return content_id(prefix, payload)


def config_fingerprint(cfg: EmolabConfig) -> str:
    """Return a deterministic full 64-char SHA-256 fingerprint of an ``EmolabConfig``."""
    return full_sha256(canonical_json(serialize_config(cfg)).encode("utf-8"))


def dataset_fingerprint(payload: Any) -> str:
    """Return a deterministic full 64-char SHA-256 fingerprint of dataset identity metadata."""
    return full_sha256(canonical_json(payload).encode("utf-8"))


def _field_repr(field_obj: Any) -> list[Any]:
    val = field_obj.value
    if val is None:
        norm_val = None
    elif isinstance(val, (bool, int, str)):
        norm_val = val
    elif isinstance(val, float):
        norm_val = 0.0 if val == 0.0 else ("NaN" if np.isnan(val) else val)
    else:
        norm_val = str(val)
    return [field_obj.state.value, norm_val]


def _update_hash_array_chunked(hasher: "hashlib._Hash", arr: np.ndarray, *, tag: bytes, chunk_bytes: int = 4 * 1024 * 1024) -> None:
    """Stream array contents in bounded ~4 MB chunks without copying the full array."""
    hasher.update(tag)
    hasher.update(struct.pack("<I", arr.ndim))
    for dim in arr.shape:
        hasher.update(struct.pack("<Q", int(dim)))

    if arr.dtype.kind in {"U", "S", "O"}:
        hasher.update(b"OBJSTR")
        for elem in arr.flat:
            if elem is None:
                hasher.update(b"\x00")
            else:
                b = str(elem).encode("utf-8")
                hasher.update(b"\x01" + struct.pack("<I", len(b)) + b)
        return

    le_dtype = arr.dtype.newbyteorder("<")
    hasher.update(le_dtype.str.encode("utf-8"))
    if arr.size == 0:
        return

    n_rows = arr.shape[0]
    row_elems = max(1, arr.size // max(1, n_rows))
    row_bytes = max(1, row_elems * le_dtype.itemsize)
    chunk_rows = max(1, chunk_bytes // row_bytes)

    for start in range(0, n_rows, chunk_rows):
        chunk = np.ascontiguousarray(arr[start : start + chunk_rows], dtype=le_dtype)
        if np.issubdtype(le_dtype, np.floating):
            if np.any(chunk == 0.0):
                chunk = np.where(chunk == 0.0, 0.0, chunk)
            if np.isnan(chunk).any():
                chunk = np.where(np.isnan(chunk), np.nan, chunk)
        hasher.update(memoryview(chunk).tobytes())


def compute_dataset_fingerprint(dataset: Any) -> str:
    """Return a versioned (``dsfp_v1``) 64-char SHA-256 content fingerprint of ``EEGDataset``."""
    data = np.asarray(dataset.data)
    labels = None if dataset.labels is None else np.asarray(dataset.labels)

    lspec = None
    if dataset.label_spec is not None:
        ls = dataset.label_spec
        lspec = {
            "target_name": ls.target_name,
            "task_type": ls.task_type.value,
            "original_values": [str(v) for v in ls.original_values],
            "canonical_mapping": {str(k): int(v) for k, v in sorted(ls.canonical_mapping.items())},
            "class_names": list(ls.class_names),
            "class_ids": [int(c) for c in ls.class_ids],
            "label_source": ls.label_source,
            "granularity": ls.granularity,
            "missing_policy": ls.missing_policy.value,
            "transform_params": ls.transform_params,
        }

    channels_meta = [
        {
            "index": int(c.index),
            "original_label": c.original_label,
            "canonical_label": c.canonical_label,
            "channel_type": c.channel_type,
            "unit": _field_repr(c.unit),
        }
        for c in dataset.channels
    ]

    samples_meta = []
    for s in dataset.samples:
        row = [
            s.sample_id,
            _field_repr(s.subject_id),
            _field_repr(s.session_id),
            _field_repr(s.trial_id),
            _field_repr(s.stimulus_id),
            _field_repr(s.window_id),
        ]
        if hasattr(s, "group_id"):
            row.append(_field_repr(s.group_id))
        samples_meta.append(row)

    meta = {
        "schema_version": "dsfp_v1",
        "identity": {
            "dataset_id": dataset.identity.dataset_id,
            "dataset_version": dataset.identity.dataset_version,
            "logical_name": dataset.identity.logical_name,
        },
        "representation_type": dataset.representation_type.value,
        "axes": list(dataset.axes),
        "data_shape": [int(d) for d in data.shape],
        "data_dtype": data.dtype.newbyteorder("<").str,
        "sampling_frequency": _field_repr(dataset.sampling_frequency),
        "units": _field_repr(dataset.units),
        "channels": channels_meta,
        "feature_names": list(dataset.feature_names),
        "label_spec": lspec,
        "samples": samples_meta,
        "labels_present": labels is not None,
        "labels_shape": [int(d) for d in labels.shape] if labels is not None else None,
        "labels_dtype": (labels.dtype.newbyteorder("<").str if labels.dtype.kind not in {"U", "S", "O"} else str(labels.dtype)) if labels is not None else None,
    }

    hasher = hashlib.sha256()
    hasher.update(b"dsfp_v1\x00")
    hasher.update(canonical_json(meta).encode("utf-8"))
    _update_hash_array_chunked(hasher, data, tag=b"\x00DATA\x00")
    if labels is not None:
        _update_hash_array_chunked(hasher, labels, tag=b"\x00LABELS\x00")
    return hasher.hexdigest()


def artifact_ref(kind: str, payload: Any) -> str:
    """Return a deterministic shortened artifact reference ID."""
    return short_id(kind, payload)


def build_provenance_record(
    *,
    source_id: str,
    component: str,
    source_path: str = "",
    source_sha256: Optional[str] = None,
    dataset_id: str = "",
    transformation_history: tuple[str, ...] = (),
    parent_artifact_id: Optional[str] = None,
    config_fingerprint_hex: str = "",
    output_id: str = "",
) -> ProvenanceRecord:
    """Construct a validated ``ProvenanceRecord`` without volatile timestamps."""
    return ProvenanceRecord(
        source_id=source_id,
        source_path=source_path,
        source_sha256=source_sha256,
        dataset_id=dataset_id,
        transformation_history=transformation_history,
        parent_artifact_id=parent_artifact_id,
        component=component,
        config_fingerprint=config_fingerprint_hex,
        output_id=output_id,
    )


__all__ = [
    "artifact_ref",
    "build_provenance_record",
    "canonical_json",
    "compute_dataset_fingerprint",
    "config_fingerprint",
    "dataset_fingerprint",
    "full_sha256_bytes",
    "full_sha256_file",
    "hash_array",
    "hash_obj",
    "short_id",
]
