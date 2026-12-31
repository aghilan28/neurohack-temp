"""Phase 10 full-system integration tests across all 3 representations and CLI (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab import NeuroVisionPipeline
from emolab.cli import cmd_inspect, cmd_predict, cmd_report, cmd_run, cmd_validate
from emolab.config import load_config
from emolab.contracts import DatasetIdentity, EEGDataset, Field, LabelSpec, RepresentationType, TaskType
from emolab.models import ModelCompatibilityError


def test_phase10_continuous_epoched_and_features_workflows(tmp_path):
    rng = np.random.default_rng(101)
    pipe = NeuroVisionPipeline()

    # Workflow A: Continuous EEG (3 subjects, 1 recording each -> windowed -> tabular -> L1_LOGREG)
    # Build 1 combined epoched dataset from continuous recordings via WindowingEngine
    from emolab.prep import WindowingConfig, WindowingEngine
    we = WindowingEngine()
    win_arrays, win_samples, win_labels = [], [], []
    for s in range(3):
        cont = EEGDataset(
            identity=DatasetIdentity(dataset_id=f"c_{s}", dataset_version="v1"),
            representation_type=RepresentationType.CONTINUOUS_EEG,
            data=rng.standard_normal((2, 256)),
            axes=("channels", "time"),
            sampling_frequency=Field.known(128.0),
        )
        w = we.segment(
            cont,
            WindowingConfig(window_sec=1.0, overlap=0.0),
            parent_subject_id=Field.known(f"S{s}"),
            parent_session_id=Field.known("ses1"),
            parent_trial_id=Field.known(f"t{s}"),
        )
        win_arrays.append(w.dataset.data)
        win_samples.extend(w.dataset.samples)
        win_labels.extend([i % 2 for i in range(w.n_windows)])

    # Workflow B: Epoched EEG -> Riemannian L6_TS
    ep_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p10_ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=np.concatenate(win_arrays, axis=0),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        samples=tuple(win_samples),
        labels=np.array(win_labels, dtype=int),
        label_spec=LabelSpec(target_name="emo", task_type=TaskType.BINARY_CLASSIFICATION, class_names=("neg", "pos"), class_ids=(0, 1)),
    )
    cfg_riem = load_config(overrides={"model": {"model_id": "L6_TS"}, "evaluation": {"protocol_id": "P01"}})
    res_b = pipe.run(cfg_riem, dataset=ep_ds, run_id="run_b", runs_dir=tmp_path)
    assert res_b.representation_used == "covariance"
    assert res_b.predictions_path.exists()
    assert (res_b.run_dir / "evaluation_report.md").exists()

    # Refuses silent overwrite of existing run_id
    with pytest.raises(FileExistsError):
        pipe.run(cfg_riem, dataset=ep_ds, run_id="run_b", runs_dir=tmp_path)

    # Incompatible model rejected (L7_EEGNET unavailable without torch)
    cfg_dl = load_config(overrides={"model": {"model_id": "L7_EEGNET"}, "evaluation": {"protocol_id": "P01"}})
    with pytest.raises(ModelCompatibilityError):
        pipe.run(cfg_dl, dataset=ep_ds, run_id="run_dl", runs_dir=tmp_path)


def test_phase10_cli_end_to_end_csv_workflow(tmp_path):
    csv_p = tmp_path / "dataset.csv"
    rows = ["subject_id,f1,f2,emotion"]
    rng = np.random.default_rng(7)
    for i in range(12):
        rows.append(f"S{i // 4},{rng.normal():.4f},{rng.normal():.4f},{'pos' if i % 2 else 'neg'}")
    csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    cfg_p = tmp_path / "config.yaml"
    cfg_p.write_text(
        f"dataset:\n  path: '{csv_p.as_posix()}'\n  representation: pre_extracted_features\n"
        f"metadata:\n  subject_field: subject_id\n"
        f"labels:\n  target_field: emotion\n  class_names: [neg, pos]\n  mapping: {{neg: 0, pos: 1}}\n"
        f"evaluation:\n  protocol_id: P01\n  seed: 42\n"
        f"model:\n  model_id: L1_LOGREG\n"
        f"project:\n  runs_dir: '{(tmp_path / 'runs').as_posix()}'\n",
        encoding="utf-8",
    )

    prof = cmd_inspect(csv_p)
    assert prof["file_count"] == 1
    val = cmd_validate(cfg_p)
    assert val["config_valid"] is True

    run_out = cmd_run(cfg_p, run_id="cli_run_1")
    assert run_out["model_id"] == "L1_LOGREG"
    rep_out = cmd_report(run_out["run_dir"], overwrite=True)
    assert "manifest.json" in rep_out["files"]

    model_p = tmp_path / "runs" / "cli_run_1" / "models" / "L1_LOGREG.joblib"
    pred_out = cmd_predict(model_p, csv_p, config_path=cfg_p, out_csv=tmp_path / "inf.csv", trust_run_sidecar=True)
    assert pred_out["n_samples"] == 12
    assert (tmp_path / "inf.csv").exists()
