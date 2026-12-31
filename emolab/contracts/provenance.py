"""Minimum provenance record contract for Phase 2."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, model_validator

from .exceptions import ContractValidationError


class ProvenanceRecord(BaseModel):
    """Minimum content-addressed lineage record."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    source_path: str = ""
    source_sha256: Optional[str] = None  # Full 64-char SHA-256 when file-backed
    dataset_id: str = ""
    transformation_history: tuple[str, ...] = ()
    parent_artifact_id: Optional[str] = None
    timestamp_utc: Optional[str] = None
    component: str = ""
    config_fingerprint: str = ""
    output_id: str = ""

    @model_validator(mode="after")
    def _validate_sha256(self) -> "ProvenanceRecord":
        if not self.source_id.strip():
            raise ContractValidationError("source_id", "must be non-empty")
        if self.source_sha256 is not None:
            if len(self.source_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in self.source_sha256):
                raise ContractValidationError(
                    "source_sha256",
                    f"must be a full 64-char hex SHA-256 digest, got length {len(self.source_sha256)}",
                )
        return self
