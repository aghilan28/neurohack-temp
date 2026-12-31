"""Minimum Phase 2 provenance and hashing interfaces.

Reuses ``foundation.provenance.provenance`` and explicitly distinguishes
full 64-char SHA-256 cryptographic digests from 16-char shortened display IDs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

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
    "config_fingerprint",
    "dataset_fingerprint",
    "full_sha256_bytes",
    "full_sha256_file",
    "hash_array",
    "hash_obj",
    "short_id",
]
