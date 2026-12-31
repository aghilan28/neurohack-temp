"""Model artifact persistence with preprocessing, feature names, and SHA-256 provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
from pydantic import BaseModel, ConfigDict

from emolab.tracking import full_sha256_file


class ModelArtifactMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    family: str
    representation: str
    feature_names: tuple[str, ...] = ()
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
) -> str:
    """Persist fitted model, preprocessors, and metadata via joblib; return 64-char SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "metadata": metadata.model_dump(),
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
    }
    joblib.dump(bundle, target)
    return full_sha256_file(target)


def load_model_artifact(path: str | Path, *, expected_sha256: Optional[str] = None) -> dict[str, Any]:
    """Load a persisted model artifact bundle, verifying SHA-256 if provided."""
    target = Path(path)
    if expected_sha256 is not None:
        actual = full_sha256_file(target)
        if actual != expected_sha256:
            raise ValueError(f"Model artifact SHA-256 mismatch: {actual} != {expected_sha256}")
    return joblib.load(target)
