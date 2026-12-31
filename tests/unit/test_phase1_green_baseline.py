"""Phase 1 Green Baseline & Safe Artifact Trust Tests (P1.1-P1.6)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import joblib
import numpy as np
import pytest

import emolab
from emolab import NeuroVisionPipeline
from emolab.cli import cmd_compare, cmd_run, cmd_validate
from emolab.config import load_config
from emolab.ingest import IngestionService, MappingValidationError, SemanticMapping
from emolab.models import (
    ArtifactSecurityError,
    LogisticRegressionModel,
    ModelArtifactMetadata,
    ModelError,
    load_model_artifact,
    read_artifact_sidecar,
    save_model_artifact,
)


def test_p1_1_artifact_security_error_mro():
    assert issubclass(ArtifactSecurityError, ModelError)
    assert issubclass(ArtifactSecurityError, ValueError)
    err = ArtifactSecurityError("bad artifact")
    with pytest.raises(ArtifactSecurityError):
        raise err
    with pytest.raises(ValueError):
        raise ArtifactSecurityError("bad artifact")


def test_p1_2_own_artifact_trust_and_tamper_rejection(tmp_path):
    csv_p = tmp_path / "data.csv"
    rows = ["subject,f1,f2,label"]
    for i in range(12):
        rows.append(f"S{i%3},{0.1 + i*0.05},{0.2 + (i//3)%2},{(i//3)%2}")
    csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    runs_dir = tmp_path / "runs"
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {csv_p.as_posix()}\n"
        "metadata:\n  subject_field: subject\n  feature_columns: [f1, f2]\n"
        "labels:\n  target_field: label\n"
        "model:\n  model_id: L1_LOGREG\n"
        "evaluation:\n  protocol_id: P01\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_p)
    res = NeuroVisionPipeline().run(cfg, mapping=SemanticMapping(subject_field="subject", label_field="label", feature_columns=("f1", "f2")), run_id="own_r", runs_dir=runs_dir)

    sidecar = Path(f"{res.model_artifact_path}.sha256")
    assert sidecar.exists()
    assert len(res.artifact_sha256) == 64
    assert read_artifact_sidecar(res.model_artifact_path) == res.artifact_sha256

    manifest = json.loads((res.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_artifact_sha256"] == res.artifact_sha256

    # Bare CLI predict without --trust-run-sidecar or --trusted-sha256 is rejected
    proc_bare = subprocess.run(
        [sys.executable, "-m", "emolab", "predict", str(res.model_artifact_path), str(csv_p), "--config", str(cfg_p)],
        capture_output=True, text=True,
    )
    assert proc_bare.returncode == 2
    assert "Refusing to deserialize untrusted" in proc_bare.stdout

    # Own-artifact CLI predict succeeds with --trust-run-sidecar (anchored to manifest.json)
    proc_ok = subprocess.run(
        [sys.executable, "-m", "emolab", "predict", str(res.model_artifact_path), str(csv_p), "--config", str(cfg_p), "--trust-run-sidecar"],
        capture_output=True, text=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr

    # Tampering artifact causes exit code 2 before deserialization
    res.model_artifact_path.write_bytes(b"tampered-bytes")
    proc_bad = subprocess.run(
        [sys.executable, "-m", "emolab", "predict", str(res.model_artifact_path), str(csv_p), "--config", str(cfg_p), "--trust-run-sidecar"],
        capture_output=True, text=True,
    )
    assert proc_bad.returncode == 2
    assert "SHA-256 mismatch" in proc_bad.stdout or "ArtifactSecurityError" in proc_bad.stdout


class _EvilPayload:
    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (Path(self.marker_path).write_text, ("EXECUTED",))


def test_p1_3_malicious_pickle_blocked_by_default(tmp_path):
    marker = tmp_path / "pwned.txt"
    evil_p = tmp_path / "evil.joblib"
    joblib.dump({"metadata": {"artifact_version": "2.0.0"}, "model": _EvilPayload(str(marker))}, evil_p)

    # Default library call must reject untrusted pickle and NOT execute marker
    with pytest.raises(ArtifactSecurityError):
        load_model_artifact(evil_p)
    assert not marker.exists()

    # Valid expected_sha256 permits loading a legitimate model
    X = np.random.default_rng(0).normal(size=(10, 2))
    y = np.array([0, 1] * 5)
    m = LogisticRegressionModel().fit(X, y)
    legit_p = tmp_path / "legit.joblib"
    sha = save_model_artifact(
        legit_p,
        model=m,
        metadata=ModelArtifactMetadata(model_id="L1_LOGREG", family="classical", representation="tabular"),
        write_sidecar=False,
    )
    assert load_model_artifact(legit_p, expected_sha256=sha)["model"].spec.model_id == "L1_LOGREG"


def test_p1_4_csv_mapping_priority(tmp_path):
    csv_p = tmp_path / "feats.csv"
    csv_p.write_text("subject,f1,f2,target\nS1,0.1,0.2,0\nS2,0.3,0.4,1\n", encoding="utf-8")
    svc = IngestionService()

    # Case 1: Explicit feature_columns (target excluded)
    ds1 = svc.ingest(csv_p, mapping=SemanticMapping(subject_field="subject", label_field="target", feature_columns=("f1",))).dataset
    assert ds1.feature_names == ("f1",)

    # Case 3: Label-less pre_extracted_features allowed when declared
    csv_unlbl = tmp_path / "unlbl.csv"
    csv_unlbl.write_text("f1,f2\n0.1,0.2\n0.3,0.4\n", encoding="utf-8")
    cfg_pre = load_config(overrides={"dataset": {"representation": "pre_extracted_features"}})
    ds3 = svc.ingest(csv_unlbl, config=cfg_pre).dataset
    assert ds3.labels is None
    assert ds3.feature_names == ("f1", "f2")

    # Case 4: Ambiguous without representation or label_field/feature_columns rejected
    with pytest.raises(MappingValidationError):
        svc.ingest(csv_unlbl)


def test_p1_5_cli_compare_arity_and_repeated_split_headline(tmp_path):
    # Compare with 3 dirs fails with ValueError and CLI exit 2
    with pytest.raises(ValueError, match="exactly 2"):
        cmd_compare([tmp_path / "a", tmp_path / "b", tmp_path / "c"])
    proc_cmp = subprocess.run(
        [sys.executable, "-m", "emolab", "compare", "a", "b", "c"],
        capture_output=True, text=True,
    )
    assert proc_cmp.returncode == 2

    # P05 repeated-split uses mean_fold_balanced_accuracy as headline and pooled_is_oof=False
    csv_p = tmp_path / "p05.csv"
    rows = ["subject,f1,f2,label"]
    for i in range(24):
        rows.append(f"S{i%4},{0.1 + i*0.02},{0.5 + (i//4)%2},{(i//4)%2}")
    csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    cfg_p = tmp_path / "p05.yaml"
    runs_dir = tmp_path / "runs"
    cfg_p.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {csv_p.as_posix()}\n"
        "metadata:\n  subject_field: subject\n  feature_columns: [f1, f2]\n"
        "labels:\n  target_field: label\n"
        "model:\n  model_id: L1_LOGREG\n"
        "evaluation:\n  protocol_id: P05\n  n_splits: 4\n  seed: 42\n",
        encoding="utf-8",
    )
    out = cmd_run(cfg_p, run_id="r_p05")
    assert out["pooled_is_oof"] is False
    assert out["headline_metric_source"] == "mean_fold"
    assert out["balanced_accuracy"] == out["mean_fold_balanced_accuracy"]
    assert out["pooled_oof_balanced_accuracy"] is None


def test_p1_6_version_sync_no_tracked_pyc_and_readme_example(tmp_path):
    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert m is not None
    assert emolab.__version__ == m.group(1)

    # Zero tracked .pyc files
    proc_pyc = subprocess.run(["git", "ls-files", "*.pyc"], capture_output=True, text=True, check=True)
    assert proc_pyc.stdout.strip() == ""

    # README relative link and executable minimal_csv.yaml
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "(KNOWN_LIMITATIONS.md)" in readme
    val = cmd_validate("examples/minimal_csv.yaml")
    assert val["config_valid"] is True
    cfg = load_config("examples/minimal_csv.yaml")
    res = NeuroVisionPipeline().run(
        cfg,
        mapping=SemanticMapping(subject_field="subject", label_field="label", feature_columns=("f1", "f2", "f3")),
        run_id="ex_run",
        runs_dir=tmp_path,
    )
    assert res.run_dir.exists()
