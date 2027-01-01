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
    signal_config: dict[str, Any] = {}
    label_spec: Optional[dict[str, Any]] = None
    class_names: tuple[str, ...] = ()
    class_ids: tuple[int, ...] = ()
    model_params: dict[str, Any] = {}
    serialization_format: str = "joblib_trusted_local"
    artifact_policy: str = "last_outer_fold"
    protocol_id: str = ""
    fold_id: int = 0
    dataset_fingerprint: str = ""
    config_fingerprint: str = ""
    aggregation_mode: str = "none"
    aggregation_min_windows: int = 1
    aggregation_reducer: str = "mean_stats"
    subject_normalization_mode: str = "none"
    subject_normalization_causal_prefix: Optional[int] = None
    evaluation_config: dict[str, Any] = {}


def save_model_artifact(
    path: str | Path,
    *,
    model: Any,
    metadata: ModelArtifactMetadata,
    imputer: Any = None,
    scaler: Any = None,
    reducer: Any = None,
    overwrite: bool = False,
    write_sidecar: bool = True,
) -> str:
    """Persist fitted model, preprocessors, and v2 metadata via joblib; return 64-char SHA-256.

    When ``write_sidecar=True``, writes ``<path>.sha256`` as run-local integrity
    metadata (not an independent cryptographic trust anchor for untrusted files).
    """
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Model artifact already exists (refusing silent overwrite): {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "metadata": metadata.model_dump(),
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
        "reducer": reducer,
    }
    joblib.dump(bundle, target)
    sha = full_sha256_file(target)
    if write_sidecar:
        sidecar = Path(f"{target}.sha256")
        sidecar.write_text(f"{sha}  {target.name}\n", encoding="utf-8")
    return sha


def read_artifact_sidecar(path: str | Path) -> Optional[str]:
    """Read run-local ``<path>.sha256`` sidecar if present; validate 64-char hex format."""
    sidecar = Path(f"{path}.sha256")
    if not sidecar.exists():
        return None
    raw = sidecar.read_text(encoding="utf-8").strip().split()[0] if sidecar.read_text(encoding="utf-8").strip() else ""
    if len(raw) != 64 or not all(c in "0123456789abcdefABCDEF" for c in raw):
        raise ArtifactSecurityError(f"Malformed artifact sidecar digest in {sidecar}")
    return raw.lower()


def load_model_artifact(
    path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    trusted_local: bool = False,
    allow_legacy_v1: bool = False,
) -> dict[str, Any]:
    """Load a persisted model artifact bundle with integrity and version checks.

    Joblib/pickle deserialization is trusted-local only: untrusted or externally
    supplied artifacts MUST supply an independently trusted ``expected_sha256``
    (or be rejected when ``trusted_local=False``).
    """
    target = Path(path)
    norm_expected: Optional[str] = None
    if expected_sha256 is not None:
        norm_expected = str(expected_sha256).strip().lower()
        if len(norm_expected) != 64 or not all(c in "0123456789abcdef" for c in norm_expected):
            raise ArtifactSecurityError(
                "Malformed expected_sha256 digest: must be 64 lowercase/uppercase hex characters",
                context={"path": str(target), "expected_sha256": str(expected_sha256)},
            )
    if not target.exists():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    if norm_expected is not None:
        actual = full_sha256_file(target)
        if actual != norm_expected:
            raise ArtifactSecurityError(
                f"Model artifact SHA-256 mismatch: {actual} != {norm_expected}",
                context={"path": str(target), "actual_sha256": actual, "expected_sha256": norm_expected},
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
