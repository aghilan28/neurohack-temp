"""Phase 7 unit tests for model artifact persistence and SHA-256 verification."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.models import (
    LogisticRegressionModel,
    ModelArtifactMetadata,
    load_model_artifact,
    save_model_artifact,
)


def test_model_artifact_save_load_and_checksum(tmp_path):
    X = np.random.default_rng(1).standard_normal((10, 3))
    y = np.array([0] * 5 + [1] * 5)
    m = LogisticRegressionModel().fit(X, y)
    meta = ModelArtifactMetadata(
        model_id="L1_LOGREG",
        family="classical",
        representation="tabular",
        feature_names=("f1", "f2", "f3"),
    )
    p = tmp_path / "model.joblib"
    sha = save_model_artifact(p, model=m, metadata=meta)
    assert len(sha) == 64

    loaded = load_model_artifact(p, expected_sha256=sha)
    assert loaded["metadata"]["model_id"] == "L1_LOGREG"
    assert np.array_equal(loaded["model"].predict(X), m.predict(X))

    with pytest.raises(ValueError):
        load_model_artifact(p, expected_sha256="0" * 64)
