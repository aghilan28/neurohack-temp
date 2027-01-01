"""Integration matrix covering all 8 CLI commands and Round 4 end-to-end invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.io import savemat

from emolab.cli import commands as cli_cmds
from emolab.cli.commands import (
    cmd_compare,
    cmd_evaluate,
    cmd_export_predictions,
    cmd_inspect,
    cmd_predict,
    cmd_report,
    cmd_run,
    cmd_validate,
    main,
)
from emolab.ingest import (
    DatasetProfileConfig,
    FileRole,
    MetadataJoinError,
    PROFILE_SCHEMA_VERSION,
    discover_dataset,
    save_dataset_profile,
)
from emolab.ingest.adaptability_pipeline import AdaptabilityPipeline, DatasetValidationLevel
from emolab.ingest.signal_interpreter import UniversalDatasetInterpreter
from emolab.models import (
    ArtifactSecurityError,
    FoldTrainingConfig,
    FoldTrainingPipeline,
    TrainingBudgetExceeded,
    load_model_artifact,
)
from emolab.splits import FitLedger, FoldContext, SplitBoundary


def _write_tabular_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(42)
    csv_p = tmp_path / "features.csv"
    lines = ["subject_id,f1,f2,f3,label"]
    for i in range(18):
        subj = f"S{i % 6}"
        y = (i // 6) % 2
        f1 = rng.normal(loc=2.0 if y == 1 else -2.0, scale=0.5)
        f2 = rng.normal(loc=1.0 if y == 1 else -1.0, scale=0.5)
        f3 = rng.normal(loc=0.0, scale=1.0)
        lines.append(f"{subj},{f1:.4f},{f2:.4f},{f3:.4f},{y}")
    csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "cli_matrix_ds", "version": "1.0.0"},
        "structure": {"representation": "pre_extracted_features"},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
    })
    prof_p = tmp_path / "profile.yaml"
    save_dataset_profile(prof, prof_p)

    cfg = {
        "project": {"runs_dir": str(tmp_path / "runs")},
        "dataset": {"path": str(csv_p), "representation": "pre_extracted_features"},
        "metadata": {"subject_field": "subject_id", "feature_columns": ["f1", "f2", "f3"]},
        "labels": {"target_field": "label"},
        "evaluation": {"protocol_id": "P01", "n_splits": 3, "seed": 42},
        "model": {"model_id": "L1_LOGREG"},
    }
    cfg_p = tmp_path / "config.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return csv_p, prof_p, cfg_p


def test_cli_all_8_commands_and_error_paths(tmp_path: Path):
    csv_p, prof_p, cfg_p = _write_tabular_fixture(tmp_path)

    # 1. inspect (basic, full, draft-profile)
    out_insp = cmd_inspect(csv_p)
    assert out_insp["file_count"] == 1
    draft_p = tmp_path / "draft.yaml"
    out_full = cmd_inspect(csv_p, full=True, draft_profile=draft_p)
    assert draft_p.exists() and out_full["draft_profile"]["draft"] is True

    # 2. validate (without and with profile)
    assert cmd_validate(cfg_p)["config_valid"] is True
    val_prof = cmd_validate(cfg_p, profile_path=prof_p)
    assert val_prof["profile_confirmed"] is True
    assert val_prof["validation_evidence"]["level_achieved"] == "L3"

    # 3. run (with profile) -> advances validation evidence to L6
    r1 = cmd_run(cfg_p, run_id="run_a", profile_path=prof_p)
    run_a = Path(r1["run_dir"])
    assert (run_a / "validation_evidence.json").exists()
    ev_a = json.loads((run_a / "validation_evidence.json").read_text(encoding="utf-8"))
    assert ev_a["level_achieved"] == "L6"

    # Run a second model for compare
    cfg2 = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    cfg2["model"]["model_id"] = "L2_LDA"
    cfg2_p = tmp_path / "config2.yaml"
    cfg2_p.write_text(yaml.safe_dump(cfg2, sort_keys=False), encoding="utf-8")
    r2 = cmd_run(cfg2_p, run_id="run_b", profile_path=prof_p)
    run_b = Path(r2["run_dir"])

    # 4. predict (trust-run-sidecar, allow-untrusted-artifact, missing sidecar error)
    model_p = run_a / "models" / "L1_LOGREG.joblib"
    pred_out = cmd_predict(model_p, csv_p, config_path=cfg_p, profile_path=prof_p, trust_run_sidecar=True)
    assert pred_out["n_samples"] == 18
    pred_untrusted = cmd_predict(model_p, csv_p, config_path=cfg_p, allow_untrusted_artifact=True)
    assert pred_untrusted["n_samples"] == 18
    with pytest.raises(ArtifactSecurityError):
        cmd_predict(model_p, csv_p, config_path=cfg_p, trust_run_sidecar=False, allow_untrusted_artifact=False)

    # Corrupt manifest rejects --trust-run-sidecar
    bad_model = tmp_path / "orphan" / "models" / "m.joblib"
    bad_model.parent.mkdir(parents=True)
    bad_model.write_bytes(model_p.read_bytes())
    with pytest.raises(ArtifactSecurityError, match="sidecar"):
        cmd_predict(bad_model, csv_p, config_path=cfg_p, trust_run_sidecar=True)

    # 5. evaluate
    ev_out = cmd_evaluate(run_a, n_boot=50)
    assert "pooled_metrics" in ev_out

    # 6. compare (happy + wrong arity error)
    cmp_out = cmd_compare([run_a, run_b])
    assert "mean_a" in cmp_out and "mean_b" in cmp_out
    with pytest.raises(ValueError, match="exactly 2"):
        cmd_compare([run_a])

    # 7. report
    rep_out = cmd_report(run_a, overwrite=True)
    assert any(f.endswith(".md") for f in rep_out["files"])

    # 8. export-predictions (csv + json)
    out_csv = tmp_path / "preds.csv"
    out_json = tmp_path / "preds.json"
    assert cmd_export_predictions(run_a, out_csv, fmt="csv").exists()
    assert cmd_export_predictions(run_a, out_json, fmt="json").exists()

    # main() smoke tests & error exit code
    assert main(["validate", str(cfg_p)]) == 0
    assert main(["compare", str(run_a)]) == 2
    assert main(["report", str(run_a), "--overwrite"]) == 0
    assert main(["evaluate", str(run_a), "--n-boot", "20"]) == 0
    assert main(["export-predictions", str(run_a), "--out", str(tmp_path / "m.csv")]) == 0


def test_predict_loads_artifact_once(tmp_path: Path, monkeypatch):
    csv_p, prof_p, cfg_p = _write_tabular_fixture(tmp_path)
    r1 = cmd_run(cfg_p, run_id="single_load", profile_path=prof_p)
    model_p = Path(r1["run_dir"]) / "models" / "L1_LOGREG.joblib"

    calls = 0
    orig_load = load_model_artifact

    def counting_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(cli_cmds, "load_model_artifact", counting_load)
    out = cmd_predict(model_p, csv_p, config_path=cfg_p, profile_path=prof_p, trust_run_sidecar=True)
    assert out["n_samples"] == 18
    assert calls == 1


def test_cli_nested_selection(tmp_path: Path):
    csv_p, prof_p, cfg_p = _write_tabular_fixture(tmp_path)
    rc = main(["run", str(cfg_p), "--run-id", "nested_run", "--profile", str(prof_p), "--selection", "nested"])
    assert rc == 0
    manifest = json.loads((tmp_path / "runs" / "nested_run" / "manifest.json").read_text(encoding="utf-8"))
    assert "nested_selection" in manifest
    assert len(manifest["nested_selection"]["folds"]) == 6


def test_max_train_seconds_enforced_for_logreg():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((12, 4))
    y = np.array([0, 1] * 6)
    b = SplitBoundary(
        experiment_id="e",
        protocol_id="P01",
        fold_id=0,
        train_indices=tuple(range(8)),
        test_indices=tuple(range(8, 12)),
        train_sample_ids=tuple(f"s{i}" for i in range(8)),
        test_sample_ids=tuple(f"s{i}" for i in range(8, 12)),
        enforced_disjoint_keys=("subject_id",),
    )
    ctx = FoldContext(b, ledger=FitLedger())
    with pytest.raises(TrainingBudgetExceeded):
        FoldTrainingPipeline().fit_predict(
            X=X,
            y=y,
            fold_ctx=ctx,
            cfg=FoldTrainingConfig(model_id="L1_LOGREG", max_train_seconds=1e-9),
            representation="tabular",
        )


def test_metadata_join_executes_in_pipeline(tmp_path: Path):
    root = tmp_path / "ds_join"
    root.mkdir()
    csv_p = root / "features.csv"
    csv_p.write_text("subject_id,f1,f2,label\nS1,1.0,2.0,0\nS2,3.0,4.0,1\n", encoding="utf-8")
    meta_p = root / "participants.tsv"
    meta_p.write_text("subject_id\tage\nS1\t22\nS2\t25\n", encoding="utf-8")

    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "join_ds"},
        "structure": {"representation": "pre_extracted_features"},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
        "metadata": {"metadata_files": ("participants.tsv",), "join_keys": ("subject_id",)},
    })
    res = AdaptabilityPipeline().ingest(root, profile=prof)
    assert "metadata_joins" in res.normalization.dataset.metadata
    assert res.normalization.dataset.metadata["metadata_joins"][0]["matched_count"] == 2

    prof_missing = DatasetProfileConfig.model_validate({
        **prof.model_dump(),
        "metadata": {"metadata_files": ("missing.tsv",), "join_keys": ("subject_id",)},
    })
    with pytest.raises(MetadataJoinError, match="not found"):
        AdaptabilityPipeline().ingest(root, profile=prof_missing)


def test_adapter_selected_by_role(tmp_path: Path):
    root = tmp_path / "ds_role"
    root.mkdir()
    (root / "participants.csv").write_text("subject_id,age\nS1,22\n", encoding="utf-8")
    (root / "emotion_labels.csv").write_text("subject_id,label\nS1,0\n", encoding="utf-8")
    sig_p = root / "sub-01_features.csv"
    sig_p.write_text("subject_id,f1,f2,label\nS1,1.0,2.0,0\n", encoding="utf-8")

    disc = discover_dataset(root)
    by_name = {f.relative_path: f for f in disc.files}
    assert by_name["participants.csv"].role == FileRole.METADATA_TABLE
    assert by_name["emotion_labels.csv"].role == FileRole.LABELS_OR_RATINGS
    interp = UniversalDatasetInterpreter().interpret(disc)
    assert len(interp.payloads) == 1
    assert Path(interp.payloads[0].source_path).name == "sub-01_features.csv"


def test_matlab_events_extracted(tmp_path: Path):
    mat_p = tmp_path / "trials_ev.mat"
    savemat(
        mat_p,
        {
            "eeg": {
                "trial1": np.ones((2, 16)),
                "trial2": np.ones((2, 20)),
                "markers": np.array([1, 2]),
            }
        },
    )
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "signals": {"nested_field_path": "eeg"},
        "axes": {"order": ("channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
    })
    disc = discover_dataset(mat_p)
    interp = UniversalDatasetInterpreter().interpret(disc, profile=prof)
    tc = interp.metadata["trial_collections"][disc.files[0].relative_path]
    assert tc.trials[0].event_info.get("markers") == [1, 2]
    assert interp.payloads[0].raw_metadata.get("event_info", {}).get("markers") == [1, 2]


def test_run_reaches_L6_on_clean_dataset(tmp_path: Path):
    _, prof_p, cfg_p = _write_tabular_fixture(tmp_path)
    r = cmd_run(cfg_p, run_id="l6_check", profile_path=prof_p)
    ev = json.loads((Path(r["run_dir"]) / "validation_evidence.json").read_text(encoding="utf-8"))
    assert ev["level_achieved"] == DatasetValidationLevel.L6_SCIENTIFIC_EVALUATION.value
    assert set(ev["passed_levels"]) == {"L1", "L2", "L3", "L4", "L5", "L6"}
