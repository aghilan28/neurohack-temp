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
            cfg=FoldTrainingConfig(model_id="L1_LOGREG", max_train_seconds=1e-9, strict_budget=True),
            representation="tabular",
        )


def test_time_budget_exceeded_flag_is_reachable():
    rng = np.random.default_rng(2)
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
    res = FoldTrainingPipeline().fit_predict(
        X=X,
        y=y,
        fold_ctx=ctx,
        cfg=FoldTrainingConfig(model_id="L1_LOGREG", max_train_seconds=1e-9, strict_budget=False),
        representation="tabular",
    )
    assert res.time_budget_exceeded is True


def test_budget_exceeded_records_fold_and_run_survives(tmp_path: Path):
    _, prof_p, cfg_p = _write_tabular_fixture(tmp_path)
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    cfg["model"]["max_train_seconds"] = 1e-6
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    rc = main(["run", str(cfg_p), "--run-id", "budget_survive", "--profile", str(prof_p)])
    assert rc == 0
    manifest = json.loads((tmp_path / "runs" / "budget_survive" / "manifest.json").read_text(encoding="utf-8"))
    assert "budget_failures" in manifest
    assert len(manifest["budget_failures"]) >= 1
    assert manifest["budget_failures"][0]["aborted"] is False


def test_strict_budget_flag_aborts(tmp_path: Path):
    _, prof_p, cfg_p = _write_tabular_fixture(tmp_path)
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    cfg["model"]["max_train_seconds"] = 1e-6
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    rc = main(["run", str(cfg_p), "--run-id", "budget_abort", "--profile", str(prof_p), "--strict-budget"])
    assert rc == 2
    assert not (tmp_path / "runs" / "budget_abort" / "manifest.json").exists()


def test_metadata_join_values_reach_samples(tmp_path: Path):
    root = tmp_path / "ds_join_vals"
    root.mkdir()
    (root / "features.csv").write_text("subject_id,f1,f2,label\nS1,1,2,0\nS2,3,4,1\n", encoding="utf-8")
    (root / "meta.csv").write_text("subject_id,age,sex\nS1,22,M\nS2,31,F\n", encoding="utf-8")
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "join_vals_ds"},
        "structure": {"representation": "pre_extracted_features"},
        "files": {"signal_patterns": ("features.csv",)},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
        "metadata": {"metadata_files": ("meta.csv",), "join_keys": ("subject_id",)},
    })
    res = AdaptabilityPipeline().ingest(root, profile=prof)
    sm = res.normalization.dataset.metadata["sample_metadata"]
    assert sm and all("age" in v and "sex" in v for v in sm.values())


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


def test_all_profile_fields_have_effect():
    """BLK-05: no profile field may be declarable-but-inert."""
    import inspect
    import re
    from emolab.ingest import profile as prof

    allow = {
        "schema_version", "dataset_id", "name", "version", "description",
        "draft", "confirmed_by_user", "evidence", "notes", "source",
    }
    declared = set()
    for _, obj in vars(prof).items():
        if (
            inspect.isclass(obj)
            and issubclass(obj, prof._StrictProfileModel)
            and obj is not prof._StrictProfileModel
        ):
            declared |= set(getattr(obj, "model_fields", {}))
    hay = "".join(
        p.read_text(encoding="utf-8")
        for p in Path("emolab").rglob("*.py")
        if p.name != "profile.py"
    )
    inert = [f for f in sorted(declared - allow) if not re.search(rf"\.{re.escape(f)}\b", hay)]
    assert not inert, f"Profile fields declared but never consumed: {inert}"


def test_adapter_selected_by_role_not_extension(tmp_path: Path):
    """BLK-07: AdapterRegistry.select honors explicit FileRole when multiple adapters match."""
    from emolab.ingest.adapters.base import AdapterRegistry, BaseDatasetAdapter
    from emolab.ingest.payload import RawPayload

    class _FakeTabAdapter(BaseDatasetAdapter):
        adapter_id = "fake_tabular"
        def can_adapt(self, payload): return True
        def inspect_mapping(self, payload): raise NotImplementedError
        def adapt(self, payload, mapping, *, config=None): raise NotImplementedError

    class _FakeEegAdapter(BaseDatasetAdapter):
        adapter_id = "fake_eeg"
        def can_adapt(self, payload): return True
        def inspect_mapping(self, payload): raise NotImplementedError
        def adapt(self, payload, mapping, *, config=None): raise NotImplementedError

    reg = AdapterRegistry()
    reg.register(_FakeTabAdapter())
    reg.register(_FakeEegAdapter())
    pld = RawPayload(source_path=str(tmp_path / "x.dat"), physical_format="DAT", reader_id="r")
    assert reg.select(pld, role=FileRole.PRE_EXTRACTED_FEATURES).adapter_id == "fake_tabular"
    assert reg.select(pld, role=FileRole.RAW_EEG).adapter_id == "fake_eeg"


def test_sidecar_labels_used_when_present(tmp_path: Path):
    """BLK-07: declared sidecar/label files are parsed and attached to dataset metadata."""
    root = tmp_path / "ds_sc"
    root.mkdir()
    (root / "features.csv").write_text("subject_id,f1,f2,label\nS1,1,2,0\nS2,3,4,1\n", encoding="utf-8")
    (root / "labels_sidecar.json").write_text(json.dumps({"S1": "calm", "S2": "excited"}), encoding="utf-8")
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "sc_ds"},
        "structure": {"representation": "pre_extracted_features"},
        "files": {"signal_patterns": ("features.csv",), "sidecar_patterns": ("labels_sidecar.json",)},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
    })
    res = AdaptabilityPipeline().ingest(root, profile=prof)
    sc = res.normalization.dataset.metadata["sidecar_labels"]
    assert sc["labels_sidecar.json"] == {"S1": "calm", "S2": "excited"}


def test_declared_sidecar_unparseable_raises(tmp_path: Path):
    """BLK-07: unparseable declared sidecar must fail closed."""
    from emolab.ingest.exceptions import MappingValidationError

    root = tmp_path / "ds_sc_bad"
    root.mkdir()
    (root / "features.csv").write_text("subject_id,f1,f2,label\nS1,1,2,0\nS2,3,4,1\n", encoding="utf-8")
    (root / "labels_sidecar.json").write_text("{corrupt json", encoding="utf-8")
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "sc_bad_ds"},
        "structure": {"representation": "pre_extracted_features"},
        "files": {"signal_patterns": ("features.csv",), "sidecar_patterns": ("labels_sidecar.json",)},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
    })
    with pytest.raises(MappingValidationError, match="could not be parsed"):
        AdaptabilityPipeline().ingest(root, profile=prof)


def test_known_limitations_documents_budget():
    """BLK-19: KNOWN_LIMITATIONS.md documents max_train_seconds behavior for blocking fit()."""
    txt = Path("KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "max_train_seconds" in txt
    assert "fit()" in txt


def test_ratings_read_from_file_not_injected(tmp_path: Path):
    """BLK-10: continuous ratings are read from a real NPZ on disk with zero raw_metadata injection."""
    from emolab.ingest import IngestionService, SemanticMapping, TargetTransformSpec

    rng = np.random.default_rng(9)
    p = tmp_path / "sub-01_ratings.npz"
    expected_val = np.array([2.5, 4.0, 6.5, 8.0])
    np.savez(p, X=rng.normal(size=(4, 2, 32)), valence=expected_val)
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "ratings_file_ds", "version": "1.0"},
        "structure": {"representation": "epoched_eeg"},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
        "channels": {"names": ("C3", "C4")},
        "identities": {"filename_regex": r"(sub-\d+)"},
        "labels": {"label_type": "continuous_rating", "rating_dimensions": ("valence",)},
    })
    res = IngestionService().ingest_with_profile(
        p,
        profile=prof,
        mapping=SemanticMapping(array_key="X", require_labels=True),
        target_transform=TargetTransformSpec(source_dimension="valence", threshold=5.0),
    )
    ds = res.normalization.dataset
    assert np.array_equal(ds.metadata["continuous_ratings"]["valence"], expected_val)
    assert ds.labels.tolist() == [0, 0, 1, 1]


def test_event_extraction_failure_is_recorded_not_swallowed(tmp_path: Path, monkeypatch):
    """BLK-18: event extraction errors are recorded in metadata rather than silently swallowed."""
    mat_p = tmp_path / "ev_err.mat"
    savemat(mat_p, {"eeg": {"trial1": np.ones((2, 16)), "markers": np.array([1, 2])}})
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "signals": {"nested_field_path": "eeg"},
        "axes": {"order": ("channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
    })
    disc = discover_dataset(mat_p)
    interp_eng = UniversalDatasetInterpreter()
    orig_resolve = interp_eng.mat_interpreter.resolve_path

    def bad_event_resolve(*args, **kwargs):
        d = orig_resolve(*args, **kwargs)
        d["markers"] = np.array([1, 2])
        class _BadArr(np.ndarray):
            def reshape(self, *a, **kw):
                raise ValueError("corrupt marker array")
        d["markers"] = d["markers"].view(_BadArr)
        return d

    monkeypatch.setattr(interp_eng.mat_interpreter, "resolve_path", bad_event_resolve)
    res = interp_eng.interpret(disc, profile=prof)
    errs = res.payloads[0].raw_metadata.get("event_extraction_errors")
    assert errs and any("corrupt marker array" in e for e in errs)


def test_mat_parsed_once(tmp_path: Path, monkeypatch):
    """BLK-18: MAT file is parsed only once when extracting trials and events."""
    import emolab.ingest.mat_interpreter as mat_mod

    mat_p = tmp_path / "once.mat"
    savemat(mat_p, {"eeg": {"trial1": np.ones((2, 16)), "markers": np.array([1, 2])}})
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "signals": {"nested_field_path": "eeg"},
        "axes": {"order": ("channels", "time")},
        "sampling": {"sfreq_hz": 128.0, "units": "uV"},
    })
    calls = 0
    orig_loadmat = mat_mod.loadmat

    def counting_loadmat(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_loadmat(*args, **kwargs)

    monkeypatch.setattr(mat_mod, "loadmat", counting_loadmat)
    disc = discover_dataset(mat_p)
    interp = UniversalDatasetInterpreter().interpret(disc, profile=prof)
    assert calls == 1
    assert interp.payloads[0].raw_metadata.get("events", {}).get("markers") == [1, 2]


def test_blk34_labels_missing_policy_enforced(tmp_path: Path):
    """BLK-34: labels.missing_policy enforces 'error', 'drop', and rejects unknown policies."""
    from emolab.ingest.exceptions import MappingValidationError

    csv_p = tmp_path / "miss_lbl.csv"
    csv_p.write_text("subject_id,f1,f2,label\nS1,1.0,2.0,0\nS2,3.0,4.0,\nS3,5.0,6.0,1\n", encoding="utf-8")

    prof_err = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "structure": {"representation": "pre_extracted_features"},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label", "missing_policy": "error"},
    })
    with pytest.raises(MappingValidationError, match="missing_policy='error'"):
        AdaptabilityPipeline().ingest(csv_p, profile=prof_err)

    prof_drop = DatasetProfileConfig.model_validate({
        **prof_err.model_dump(),
        "labels": {"field_or_column": "label", "missing_policy": "drop"},
    })
    res = AdaptabilityPipeline().ingest(csv_p, profile=prof_drop)
    assert res.normalization.dataset.data.shape == (2, 2)
    assert res.normalization.dataset.labels.tolist() == [0, 1]
    assert [s.subject_id.value for s in res.normalization.dataset.samples] == ["S1", "S3"]

    prof_bad = DatasetProfileConfig.model_validate({
        **prof_err.model_dump(),
        "labels": {"field_or_column": "label", "missing_policy": "bogus"},
    })
    with pytest.raises(MappingValidationError, match="Unsupported labels.missing_policy"):
        AdaptabilityPipeline().ingest(csv_p, profile=prof_bad)


def test_blk35_profile_adapter_id_applied(tmp_path: Path):
    """BLK-35: profile signals.adapter_id is actually checked against payload compatibility."""
    from emolab.ingest.exceptions import CompatibilityValidationError

    csv_p = tmp_path / "tab.csv"
    csv_p.write_text("subject_id,f1,f2,label\nS1,1.0,2.0,0\nS2,3.0,4.0,1\n", encoding="utf-8")

    prof_ok = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "structure": {"representation": "pre_extracted_features"},
        "signals": {"adapter_id": "tabular_features"},
        "identities": {"subject_source": "subject_id"},
        "labels": {"field_or_column": "label"},
    })
    res = AdaptabilityPipeline().ingest(csv_p, profile=prof_ok)
    assert res.normalization.dataset.data.shape == (2, 2)

    prof_mismatch = DatasetProfileConfig.model_validate({
        **prof_ok.model_dump(),
        "signals": {"adapter_id": "container_eeg"},
    })
    with pytest.raises(CompatibilityValidationError, match="cannot adapt"):
        AdaptabilityPipeline().ingest(csv_p, profile=prof_mismatch)


def test_blk36_sidecar_labels_become_actual_dataset_labels(tmp_path: Path):
    """BLK-36: sidecar labels populate ds.labels and ds.label_spec when CSV has no labels."""
    root = tmp_path / "ds_sc_lbls"
    root.mkdir()
    (root / "features.csv").write_text("subject_id,f1,f2\nS1,1.0,2.0\nS2,3.0,4.0\n", encoding="utf-8")
    (root / "labels_sidecar.json").write_text(json.dumps({"S1": "calm", "S2": "excited"}), encoding="utf-8")
    prof = DatasetProfileConfig.model_validate({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "draft": False,
        "confirmed_by_user": True,
        "dataset": {"dataset_id": "sc_lbl_ds"},
        "structure": {"representation": "pre_extracted_features"},
        "files": {"signal_patterns": ("features.csv",), "sidecar_patterns": ("labels_sidecar.json",)},
        "identities": {"subject_source": "subject_id"},
        "labels": {"source": "labels_sidecar.json", "class_mapping": {"calm": 0, "excited": 1}},
    })
    res = AdaptabilityPipeline().ingest(root, profile=prof)
    ds = res.normalization.dataset
    assert ds.labels is not None
    assert ds.labels.tolist() == [0, 1]
    assert ds.label_spec is not None
    assert ds.label_spec.label_source == "sidecar:labels_sidecar.json"


def test_nv02_container_preloaded_data_reports_si_volts(tmp_path: Path):
    """NV-02: FoundationContainerReader.read() reports SI Volts ('V') matching MNE get_data()."""
    import mne
    from emolab.ingest.readers.foundation_reader import FoundationContainerReader

    raw = mne.io.RawArray(np.ones((2, 256)) * 1e-5, mne.create_info(["C3", "C4"], 128.0, "eeg"))
    fif_p = tmp_path / "sub-000_task-test_eeg.fif"
    raw.save(fif_p, overwrite=True, verbose=False)
    pld = FoundationContainerReader().read(fif_p)
    assert pld.channel_units.value == ("V", "V")
    assert "header_channel_units" in pld.raw_metadata


def test_nv01_recording_boundaries_preserve_subject_ids_on_windowing():
    """NV-01: WindowingEngine.segment respects recording_boundaries across concatenated recordings."""
    from emolab.contracts import ChannelMeta, DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
    from emolab.prep import WindowingConfig, WindowingEngine

    chs = (ChannelMeta(index=0, original_label="C3"), ChannelMeta(index=1, original_label="C4"))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="multi_cont", dataset_version="1.0"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.ones((2, 200), dtype=np.float64),
        axes=("channels", "time"),
        sampling_frequency=Field.known(50.0),
        units=Field.known("V"),
        channels=chs,
        samples=(
            SampleRef(sample_id="s0", subject_id=Field.known("sub-000"), session_id=Field.missing("x"), trial_id=Field.missing("x")),
            SampleRef(sample_id="s1", subject_id=Field.known("sub-001"), session_id=Field.missing("x"), trial_id=Field.missing("x")),
        ),
        metadata={"recording_boundaries": (("sub-000", 0, 100), ("sub-001", 100, 200))},
    )
    w_res = WindowingEngine().segment(ds, WindowingConfig(window_sec=1.0))
    subjs = [s.subject_id.value for s in w_res.dataset.samples]
    assert subjs == ["sub-000", "sub-000", "sub-001", "sub-001"]


def test_bids_events_tsv_and_heterogeneous_sfreq_dir_run(tmp_path: Path):
    """BIDS *_events.tsv + heterogeneous sfreq directory runs end-to-end through emolab run."""
    import mne

    bids_root = tmp_path / "bids_faced"
    bids_root.mkdir()
    (bids_root / "participants.tsv").write_text("participant_id\tage\tsex\nsub-000\t21\tF\n", encoding="utf-8")
    rng = np.random.default_rng(123)
    for idx, sf in enumerate((128.0, 128.0, 256.0)):
        subj = f"sub-{idx:03d}"
        eeg_dir = bids_root / subj / "eeg"
        eeg_dir.mkdir(parents=True)
        (bids_root / subj / f"{subj}_scans.tsv").write_text("filename\tacq_time\n", encoding="utf-8")
        n_samp = int(12.0 * sf)
        raw = mne.io.RawArray(rng.normal(scale=1e-5, size=(3, n_samp)), mne.create_info(["F3", "C3", "Cz"], sf, "eeg"))
        raw.save(eeg_dir / f"{subj}_task-emo_eeg.fif", overwrite=True, verbose=False)
        (eeg_dir / f"{subj}_task-emo_events.tsv").write_text(
            "onset\tduration\ttrial_type\tbinary_label\tvideo_index\n"
            "0.5\t0.0\tExperiment start\tn/a\tn/a\n"
            "1.0\t4.5\tClipA\tnegative\t1\n"
            "6.5\t4.5\tClipB\tpositive\t2\n",
            encoding="utf-8",
        )

    cfg = {
        "project": {"runs_dir": str(tmp_path / "runs")},
        "dataset": {"path": str(bids_root), "dataset_id": "bids_faced_mini", "representation": "continuous_eeg"},
        "signal": {"powerline_hz": 50.0},
        "preprocessing": {"resample_hz": 128.0, "band_hz": [1.0, 40.0], "reference": "average"},
        "features": {"window_sec": 2.0, "overlap": 0.5},
        "labels": {
            "target_field": "binary_label",
            "task_type": "binary_classification",
            "class_names": ["negative", "positive"],
        },
        "evaluation": {"protocol_id": "P01", "n_splits": 3, "seed": 42},
        "model": {"model_id": "L1_LOGREG"},
    }
    cfg_p = tmp_path / "bids_cfg.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    out = cmd_run(cfg_p, run_id="bids_smoke")
    assert out["claim_level"] == "subject_generalization"
    assert Path(out["run_dir"], "evaluation_report.json").exists()
    assert Path(out["run_dir"], "manifest.json").exists()



