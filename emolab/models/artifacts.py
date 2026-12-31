"""Model artifact persistence with preprocessing, feature names, and SHA-256 provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
from pydantic import BaseModel, ConfigDict

from emolab.tracking import full_sha256_file

from .exceptions import ArtifactSecurityError, ModelCompatibilityError

ARTIFACT_VERSION_V2 = "2.0.0"


class ModelArtifactMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    artifact_version: str = ARTIFACT_VERSION_V2
    model_id: str
    family: str
    representation: str
    eeg_representation: str = ""
    feature_names: tuple[str, ...] = ()
    channel_names: tuple[str, ...] = ()
    channel_types: tuple[str, ...] = ()
    sampling_frequency_hz: Optional[float] = None
    units: Optional[str] = None
    preprocessing_config: dict[str, Any] = {}
    feature_config: dict[str, Any] = {}
    label_spec: Optional[dict[str, Any]] = None
    class_names: tuple[str, ...] = ()
    class_ids: tuple[int, ...] = ()
    model_params: dict[str, Any] = {}
    serialization_format: str = "joblib_trusted_local"
    protocol_id: str = ""
    fold_id: int = 0
    dataset_fingerprint: str = ""
    config_fingerprint: str = ""


def save_model_artifact(
    path: str | Path,
    *,
    model: Any,
    metadata: ModelArtifactMetadata,
    imputer: Any = None,
    scaler: Any = None,
    overwrite: bool = False,
) -> str:
    """Persist fitted model, preprocessors, and v2 metadata via joblib; return 64-char SHA-256."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Model artifact already exists (refusing silent overwrite): {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "metadata": metadata.model_dump(),
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
    }
    joblib.dump(bundle, target)
    return full_sha256_file(target)


def load_model_artifact(
    path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    trusted_local: bool = True,
    allow_legacy_v1: bool = False,
) -> dict[str, Any]:
    """Load a persisted model artifact bundle with integrity and version checks.

    Joblib/pickle deserialization is trusted-local only: untrusted or externally
    supplied artifacts MUST supply an independently trusted ``expected_sha256``
    (or be rejected when ``trusted_local=False``).
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    if expected_sha256 is not None:
        actual = full_sha256_file(target)
        if actual != expected_sha256:
            raise ArtifactSecurityError(
                f"Model artifact SHA-256 mismatch: {actual} != {expected_sha256}",
                context={"path": str(target), "actual_sha256": actual, "expected_sha256": expected_sha256},
            )
    elif not trusted_local:
        raise ArtifactSecurityError(
            "Refusing to deserialize untrusted joblib/pickle artifact without an independently trusted "
            "expected_sha256 or explicit trusted_local=True",
            context={"path": str(target)},
        )

    bundle = joblib.load(target)
    if not isinstance(bundle, dict) or "metadata" not in bundle or "model" not in bundle:
        raise ArtifactSecurityError(f"Invalid model artifact structure in {target}")
    meta = bundle["metadata"]
    version = str(meta.get("artifact_version", "1.0.0"))
    if version != ARTIFACT_VERSION_V2 and not allow_legacy_v1:
        raise ModelCompatibilityError(
            f"Legacy artifact version {version!r} requires explicit allow_legacy_v1=True",
            context={"artifact_version": version, "path": str(target)},
        )
    return bundle
