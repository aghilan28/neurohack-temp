"""Immutable SplitBoundary and serializable SplitManifest contracts."""

from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, ConfigDict, model_validator

from emolab.tracking import canonical_json, full_sha256_bytes

from .exceptions import SplitManifestError


class SplitBoundary(BaseModel):
    """Immutable boundary governing permitted train/val/test partitions for one fold."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    protocol_id: str
    fold_id: int
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...] = ()
    test_indices: tuple[int, ...]
    train_sample_ids: tuple[str, ...]
    val_sample_ids: tuple[str, ...] = ()
    test_sample_ids: tuple[str, ...]
    enforced_disjoint_keys: tuple[str, ...]
    parent_isolation_enforced: bool = True
    validated: bool = True

    @model_validator(mode="after")
    def _validate_disjointness(self) -> "SplitBoundary":
        tr, va, te = set(self.train_indices), set(self.val_indices), set(self.test_indices)
        if tr & te or tr & va or va & te:
            raise ValueError("SplitBoundary indices must be pairwise disjoint across train/val/test")
        if not tr or not te:
            raise ValueError("SplitBoundary train_indices and test_indices must be non-empty")
        return self


class SplitManifest(BaseModel):
    """Serializable, fingerprint-verified split manifest (never stores EEG signal data)."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    protocol_id: str
    seed: int
    dataset_id: str
    dataset_fingerprint: str
    config_fingerprint: str
    enforced_disjoint_keys: tuple[str, ...]
    folds: tuple[SplitBoundary, ...]
    skipped_cells: tuple[dict[str, str], ...] = ()
    manifest_sha256: str = ""

    def compute_digest(self) -> str:
        payload = self.model_dump(exclude={"manifest_sha256"})
        return full_sha256_bytes(canonical_json(payload).encode("utf-8"))

    def to_json(self) -> str:
        digest = self.compute_digest()
        stamped = self.model_copy(update={"manifest_sha256": digest})
        return canonical_json(stamped.model_dump())

    @classmethod
    def from_json(
        cls,
        raw_json: str,
        *,
        expected_dataset_fingerprint: Optional[str] = None,
        expected_config_fingerprint: Optional[str] = None,
    ) -> "SplitManifest":
        try:
            data = json.loads(raw_json)
            manifest = cls.model_validate(data)
        except Exception as exc:
            raise SplitManifestError(f"Invalid split manifest JSON: {exc}") from exc

        if manifest.manifest_sha256 and manifest.compute_digest() != manifest.manifest_sha256:
            raise SplitManifestError("Split manifest checksum mismatch (tampered or corrupted)")

        if expected_dataset_fingerprint is not None and manifest.dataset_fingerprint != expected_dataset_fingerprint:
            raise SplitManifestError(
                f"Manifest dataset_fingerprint mismatch: {manifest.dataset_fingerprint} != {expected_dataset_fingerprint}"
            )
        if expected_config_fingerprint is not None and manifest.config_fingerprint != expected_config_fingerprint:
            raise SplitManifestError(
                f"Manifest config_fingerprint mismatch: {manifest.config_fingerprint} != {expected_config_fingerprint}"
            )
        return manifest
