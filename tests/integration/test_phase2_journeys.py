"""Phase 2 End-to-End Journeys, Artifact v2, Security, and Config Tests."""

from __future__ import annotations

import json
import numpy as np
import pytest

from emolab import NeuroVisionPipeline
from emolab.cli import cmd_predict
from emolab.config import ConfigError, load_config
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    LabelSpec,
    RepresentationType,
    SampleRef,
    TaskType,
)
from emolab.ingest import (
    IngestionService,
    IngestionValidationError,
    MappingValidationError,
    SemanticMapping,
)
from emolab.models import (
    ARTIFACT_VERSION_V2,
    TORCH_AVAILABLE,
    ArtifactSecurityError,
    ModelArtifactMetadata,
    ModelCompatibilityError,
    ModelValidationError,
    RiemannianMDMModel,
    load_model_artifact,
    save_model_artifact,
)
from emolab.prep import WindowingConfig, WindowingEngine
from emolab.report import PredictionExporter


def test_journey_a_csv_and_config_fields(tmp_path):
    csv_p = tmp_path / "train.csv"
    rows = ["subject,f1,f2,f3,label"]
    for i in range(18):
        s = f"S{i % 3}"
        y = (i // 3) % 2
        rows.append(f"{s},{0.1 + i*0.01},{0.2 + y},{0.3 - y},{y}")
    csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Invalid config fields rejected
    with pytest.raises(ConfigError):
        load_config(overrides={"features": {"families": ["nonexistent_family"]}})
    with pytest.raises(ConfigError):
        load_config(overrides={"model": {"device": "tpu"}})

    # save_predictions=False skips writing oof_predictions.csv
    cfg = load_config(overrides={
        "dataset": {"path": str(csv_p)},
        "metadata": {"subject_field": "subject"},
        "labels": {"target_field": "label"},
        "model": {"model_id": "L1_LOGREG"},
        "output": {"save_predictions": False},
        "evaluation": {"protocol_id": "P01"},
    })
    mapping = SemanticMapping(subject_field="subject", label_field="label")
    res = NeuroVisionPipeline().run(cfg, source=csv_p, mapping=mapping, run_id="j_a", runs_dir=tmp_path / "runs")
    assert res.predictions_path is None
    assert not (res.run_dir / "predictions" / "oof_predictions.csv").exists()


def test_journey_b_c_epoched_npz_supervised_and_riemannian(tmp_path):
    rng = np.random.default_rng(12)
    n_ep, n_ch, n_t = 18, 3, 128
    X = rng.normal(size=(n_ep, n_ch, n_t))
    y = np.array([(i // 3) % 2 for i in range(n_ep)], dtype=np.int64)
    subj = np.array([f"S{i % 3}" for i in range(n_ep)])
    npz_p = tmp_path / "epoched.npz"
    np.savez(npz_p, eeg=X, y=y, subj=subj)

    cfg_l1 = load_config(overrides={
        "dataset": {"representation": "epoched_eeg"},
        "features": {"families": ["rbp"]},
        "model": {"model_id": "L1_LOGREG"},
        "evaluation": {"protocol_id": "P01"},
    })
    mapping = SemanticMapping(
        array_key="eeg",
        label_key="y",
        subject_key="subj",
        sampling_frequency_hz=128.0,
        units="uV",
        channel_labels=("C3", "C4", "Cz"),
        class_names=("low", "high"),
        require_labels=True,
    )
    pipe = NeuroVisionPipeline()
    res_b = pipe.run(cfg_l1, source=npz_p, mapping=mapping, run_id="j_b", runs_dir=tmp_path / "runs")
    assert res_b.evaluation_summary.pooled_metrics.balanced_accuracy >= 0.0

    # Journey C: L6_MDM Riemannian
    cfg_mdm = load_config(overrides={
        "dataset": {"representation": "epoched_eeg"},
        "model": {"model_id": "L6_MDM"},
        "evaluation": {"protocol_id": "P01"},
    })
    res_c = pipe.run(cfg_mdm, source=npz_p, mapping=mapping, run_id="j_c", runs_dir=tmp_path / "runs")
    assert res_c.representation_used == "covariance"

    # Explicit incompatible features.representation rejected
    cfg_bad_rep = load_config(overrides={
        "dataset": {"representation": "epoched_eeg"},
        "features": {"representation": "tabular"},
        "model": {"model_id": "L6_MDM"},
    })
    with pytest.raises(ModelCompatibilityError):
        pipe.run(cfg_bad_rep, source=npz_p, mapping=mapping, run_id="j_c_bad", runs_dir=tmp_path / "runs")

    # Riemannian channel-dimension mismatch raises typed ModelValidationError
    mdm = RiemannianMDMModel().fit(np.broadcast_to(np.eye(3), (6, 3, 3)).copy(), np.array([0, 1] * 3))
    with pytest.raises(ModelValidationError, match="channel dimension mismatch"):
        mdm.predict(np.broadcast_to(np.eye(4), (2, 4, 4)).copy())

    # Mismatched NPZ label length rejected
    bad_npz = tmp_path / "bad_len.npz"
    np.savez(bad_npz, eeg=X, y=y[:5])
    with pytest.raises(MappingValidationError, match="does not match observation count"):
        IngestionService().ingest(bad_npz, config=cfg_l1, mapping=mapping)


def test_journey_e_edf_sidecar_and_window_identity_preservation(eeg_fixture_paths, tmp_path):
    # Unlabeled EDF with require_labels=True must fail cleanly
    with pytest.raises(MappingValidationError, match="requires usable labels"):
        IngestionService().ingest(eeg_fixture_paths["valid.edf"], mapping=SemanticMapping(require_labels=True))

    # EDF + sidecar JSON -> continuous -> windowed (preserving label, subject, stimulus, group)
    edf_copy = tmp_path / "subj0.edf"
    edf_copy.write_bytes(eeg_fixture_paths["valid.edf"].read_bytes())
    sidecar = tmp_path / "subj0.json"
    sidecar.write_text(json.dumps({"label": "happy", "subject_id": "S0", "session_id": "ses1", "trial_id": "t0"}), encoding="utf-8")

    ing = IngestionService().ingest(
        edf_copy,
        mapping=SemanticMapping(label_mapping={"sad": 0, "happy": 1}, class_names=("sad", "happy"), require_labels=True),
    )
    assert ing.dataset.labels is not None and ing.dataset.labels.tolist() == [1]

    w_res = WindowingEngine().segment(
        ing.dataset,
        WindowingConfig(window_sec=0.5, overlap=0.0),
        parent_stimulus_id=Field.known("stimA"),
        parent_group_id=Field.known("grp1"),
    )
    assert w_res.n_windows == 4
    assert w_res.dataset.labels is not None and w_res.dataset.labels.tolist() == [1, 1, 1, 1]
    assert all(s.stimulus_id.value == "stimA" for s in w_res.dataset.samples)
    assert all(s.group_id.value == "grp1" for s in w_res.dataset.samples)


def test_directory_ingestion_multi_file_and_mixed_schema_rejection(tmp_path):
    d = tmp_path / "dir_csv"
    d.mkdir()
    (d / "a.csv").write_text("subj,f1,f2,y\nS1,0.1,0.2,0\nS1,0.2,0.3,1\n", encoding="utf-8")
    (d / "b.csv").write_text("subj,f1,f2,y\nS2,1.1,1.2,0\nS2,1.2,1.3,1\n", encoding="utf-8")

    res = IngestionService().ingest(d, mapping=SemanticMapping(subject_field="subj", label_field="y"))
    assert res.dataset.data.shape == (4, 2)
    assert len({s.sample_id for s in res.dataset.samples}) == 4  # collision-safe prefixes

    # Mixed schema directory rejected
    (d / "c.csv").write_text("subj,f1,f99,y\nS3,2.1,2.2,0\n", encoding="utf-8")
    with pytest.raises(IngestionValidationError, match="Mismatched feature_names"):
        IngestionService().ingest(d, mapping=SemanticMapping(subject_field="subj", label_field="y"))


def test_journey_f_g_artifact_v2_predict_replay_and_security(tmp_path):
    rng = np.random.default_rng(77)
    chs = tuple(ChannelMeta(index=i, original_label=c) for i, c in enumerate(("C3", "C4", "Cz")))
    samples = tuple(
        SampleRef(sample_id=f"e_{i}", subject_id=Field.known(f"S{i%3}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t_{i}"))
        for i in range(18)
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="v2_ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.normal(size=(18, 3, 128)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        units=Field.known("uV"),
        channels=chs,
        samples=samples,
        labels=np.array([(i // 3) % 2 for i in range(18)]),
        label_spec=LabelSpec(target_name="emo", task_type=TaskType.BINARY_CLASSIFICATION, class_names=("neg", "pos"), class_ids=(0, 1)),
    )
    cfg = load_config(overrides={"model": {"model_id": "L1_LOGREG"}, "evaluation": {"protocol_id": "P01"}})
    pipe = NeuroVisionPipeline()
    res = pipe.run(cfg, dataset=ds, run_id="r_v2", runs_dir=tmp_path / "runs")

    # v2 metadata + prediction parity + decoded labels (using trusted digest returned by run())
    bundle = load_model_artifact(res.model_artifact_path, expected_sha256=res.artifact_sha256)
    assert bundle["metadata"]["artifact_version"] == ARTIFACT_VERSION_V2
    assert bundle["metadata"]["channel_names"] == ("C3", "C4", "Cz")
    assert bundle["metadata"]["class_names"] == ("neg", "pos")
    pred = pipe.predict(res.model_artifact_path, ds, expected_sha256=res.artifact_sha256)
    assert set(pred["decoded_labels"]).issubset({"neg", "pos"})

    # Channel order mismatch rejected
    ds_reordered = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type, data=ds.data, axes=ds.axes,
        sampling_frequency=ds.sampling_frequency, units=ds.units,
        channels=(chs[1], chs[0], chs[2]), samples=ds.samples,
    )
    with pytest.raises(ModelCompatibilityError, match="Channel names/order mismatch"):
        pipe.predict(res.model_artifact_path, ds_reordered, expected_sha256=res.artifact_sha256)

    # Sampling frequency mismatch rejected
    ds_bad_sf = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type, data=ds.data, axes=ds.axes,
        sampling_frequency=Field.known(256.0), units=ds.units, channels=chs, samples=ds.samples,
    )
    with pytest.raises(ModelCompatibilityError, match="Sampling frequency mismatch"):
        pipe.predict(res.model_artifact_path, ds_bad_sf, expected_sha256=res.artifact_sha256)

    # Security: default library call (trusted_local=False) without expected_sha256 rejected
    with pytest.raises(ArtifactSecurityError):
        load_model_artifact(res.model_artifact_path)

    # Security: tampered sha256 rejected
    with pytest.raises(ArtifactSecurityError, match="SHA-256 mismatch"):
        load_model_artifact(res.model_artifact_path, expected_sha256="0" * 64)

    # Security: CLI cmd_predict refuses untrusted checksumless artifact by default
    ext_model = tmp_path / "external_no_sidecar.joblib"
    ext_model.write_bytes(res.model_artifact_path.read_bytes())
    csv_dummy = tmp_path / "dummy.csv"
    csv_dummy.write_text("f1\n1.0\n", encoding="utf-8")
    with pytest.raises(ArtifactSecurityError):
        cmd_predict(ext_model, csv_dummy)

    # Overwrite protection on save_model_artifact & PredictionExporter
    with pytest.raises(FileExistsError):
        save_model_artifact(
            res.model_artifact_path,
            model=bundle["model"],
            metadata=ModelArtifactMetadata(**bundle["metadata"]),
        )
    exp_p = tmp_path / "preds.csv"
    PredictionExporter().export_csv(exp_p, sample_ids=("a",), y_pred=np.array([0]), class_names=("neg", "pos"))
    with pytest.raises(FileExistsError):
        PredictionExporter().export_csv(exp_p, sample_ids=("a",), y_pred=np.array([0]), class_names=("neg", "pos"))

    # Legacy v1 gate (explicitly trusted in test to verify v1 version gate)
    v1_path = tmp_path / "v1.joblib"
    v1_sha = save_model_artifact(
        v1_path,
        model=bundle["model"],
        metadata=ModelArtifactMetadata(artifact_version="1.0.0", model_id="L1_LOGREG", family="classical", representation="tabular"),
    )
    with pytest.raises(ModelCompatibilityError, match="Legacy artifact version"):
        load_model_artifact(v1_path, expected_sha256=v1_sha)
    assert load_model_artifact(v1_path, expected_sha256=v1_sha, allow_legacy_v1=True)["metadata"]["artifact_version"] == "1.0.0"


def test_journey_d_h_eegnet_pipeline(tmp_path):
    rng = np.random.default_rng(88)
    samples = tuple(
        SampleRef(sample_id=f"e_{i}", subject_id=Field.known(f"S{i%3}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t_{i}"))
        for i in range(18)
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="dl_ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.normal(size=(18, 3, 128)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=tuple(ChannelMeta(index=i, original_label=c) for i, c in enumerate(("C3", "C4", "Cz"))),
        samples=samples,
        labels=np.array([(i // 3) % 2 for i in range(18)]),
        label_spec=LabelSpec(target_name="emo", task_type=TaskType.BINARY_CLASSIFICATION, class_names=("neg", "pos"), class_ids=(0, 1)),
    )
    cfg = load_config(overrides={"model": {"model_id": "L7_EEGNET", "params": {"epochs": 2}}, "evaluation": {"protocol_id": "P01"}})
    if not TORCH_AVAILABLE:
        with pytest.raises(ModelCompatibilityError, match="torch"):
            NeuroVisionPipeline().run(cfg, dataset=ds, run_id="r_dl", runs_dir=tmp_path / "runs")
    else:
        res = NeuroVisionPipeline().run(cfg, dataset=ds, run_id="r_dl", runs_dir=tmp_path / "runs")
        pred = NeuroVisionPipeline().predict(res.model_artifact_path, ds, expected_sha256=res.artifact_sha256)
        assert pred["n_samples"] == 18
