"""Regression tests covering Arena fix-instruction items across Groups A-F."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from emolab.cli.commands import cmd_predict
from emolab.config import load_config
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    RepresentationType,
    SampleRef,
)
from emolab.eval import (
    FoldEvaluationRecord,
    ModelEvaluationBundle,
    compare_models,
    compute_classification_metrics,
    group_bootstrap_ci,
    grouped_permutation_test,
)
from emolab.eval.exceptions import IncompatibleComparisonError
from emolab.features import FrequencyDomainExtractor, TimeDomainExtractor
from emolab.ingest import IngestionService, SemanticMapping
from emolab.ingest.adapters.base import normalize_label_token, resolve_labels
from emolab.ingest.exceptions import ReaderExecutionError
from emolab.models import (
    XGBOOST_AVAILABLE,
    ArtifactSecurityError,
    FoldPredictionResult,
    ModelUnavailableError,
    ModelValidationError,
    create_default_model_registry,
    load_model_artifact,
)
from emolab.pipeline import NeuroVisionPipeline
from emolab.prep import PreprocessingEngine, PreprocessingProfile, WindowingConfig, WindowingEngine, apply_reference
from emolab.prep.exceptions import PolicyError
from emolab.report import PredictionExporter, ReportGenerator
from emolab.splits import AdaptiveSplitSelector, PermittedClaim, ProtocolID
from emolab.splits.exceptions import SplitEligibilityError


def test_group_a_security_traversal_manifest_and_exporter(tmp_path: Path):
    # 1. Malformed expected_sha256 rejected before reading file
    missing_file = tmp_path / "does_not_exist.joblib"
    with pytest.raises(ArtifactSecurityError, match="Malformed expected_sha256"):
        load_model_artifact(missing_file, expected_sha256="not-a-hex-digest")

    # 2. Run_id path traversal rejected
    cfg = load_config(overrides={"project": {"runs_dir": str(tmp_path / "runs")}, "model": {"model_id": "L1_LOGREG"}})
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="ds1", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.array([[1.0, 2.0], [1.2, 2.1], [5.0, 6.0], [5.2, 6.1], [1.1, 2.2], [5.1, 6.2]]),
        axes=("samples", "features"),
        feature_names=("f1", "f2"),
        samples=tuple(
            SampleRef(
                sample_id=f"s{i}",
                subject_id=Field.known(f"sub{i % 3}"),
                session_id=Field.missing("none"),
                trial_id=Field.missing("none"),
            )
            for i in range(6)
        ),
        labels=np.array([0, 0, 1, 1, 0, 1]),
    )
    with pytest.raises(ValueError, match="Invalid run_id"):
        NeuroVisionPipeline().run(cfg, dataset=ds, run_id="../escape")

    # 3. Valid run + manifest preservation on overwrite=True
    res = NeuroVisionPipeline().run(cfg, dataset=ds, run_id="safe_run")
    eval_summary = res.evaluation_summary
    rep2 = ReportGenerator().write_run_reports(res.run_dir, eval_summary, overwrite=True)
    m2 = json.loads((res.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m2["model_artifact_sha256"] == res.artifact_sha256
    assert "evaluation_bundle.json" in rep2.files
    assert "config/resolved_config.json" in rep2.files

    # 4. cmd_predict requires --trust-run-sidecar when no trusted_sha256 is given
    csv_p = tmp_path / "pred.csv"
    csv_p.write_text("f1,f2\n1.0,2.0\n5.0,6.0\n", encoding="utf-8")
    with pytest.raises(ArtifactSecurityError):
        cmd_predict(res.model_artifact_path, csv_p)
    out = cmd_predict(res.model_artifact_path, csv_p, trust_run_sidecar=True)
    assert out["n_samples"] == 2

    # 5. Exporter rejects out-of-range y_pred / duplicate sample_ids / bad proba before touching disk
    exp = PredictionExporter()
    bad_out = tmp_path / "never_created" / "preds.csv"
    with pytest.raises(ValueError, match="out of valid class index range"):
        exp.export_csv(bad_out, sample_ids=("a", "b"), y_pred=np.array([0, 5]), class_names=("c0", "c1"))
    assert not bad_out.parent.exists()
    with pytest.raises(ValueError, match="sample_ids must be unique"):
        exp.export_csv(bad_out, sample_ids=("a", "a"), y_pred=np.array([0, 1]), class_names=("c0", "c1"))
    with pytest.raises(ValueError, match="summing to 1.0"):
        exp.export_csv(
            bad_out,
            sample_ids=("a", "b"),
            y_pred=np.array([0, 1]),
            class_names=("c0", "c1"),
            y_proba=np.array([[0.5, 0.1], [0.2, 0.8]]),
        )


def test_group_b_readers_and_adapters(tmp_path: Path):
    # 1. HDF5 vlen UTF-8 string labels
    h5_p = tmp_path / "str_labels.h5"
    with h5py.File(h5_p, "w") as hf:
        hf.create_dataset("eeg", data=np.random.default_rng(0).normal(size=(4, 2, 64)))
        dt = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("lbl", data=np.array(["sad", "happy", "sad", "happy"], dtype=object), dtype=dt)
        hf.attrs["note"] = b"utf8_attr"
    ing = IngestionService().ingest(
        h5_p,
        config=load_config(overrides={"dataset": {"representation": "epoched_eeg"}}),
        mapping=SemanticMapping(
            array_key="eeg",
            label_key="lbl",
            label_mapping={"sad": 0, "happy": 1},
            sampling_frequency_hz=128.0,
            channel_labels=("C3", "C4"),
        ),
    )
    assert ing.dataset.labels.tolist() == [0, 1, 0, 1]

    # 2. MAT v5 char matrix
    mat_p = tmp_path / "char_labels.mat"
    savemat(mat_p, {"eeg": np.ones((2, 2, 32)), "lbl": np.array(["sad  ", "happy"])})
    ing_m = IngestionService().ingest(
        mat_p,
        config=load_config(overrides={"dataset": {"representation": "epoched_eeg"}}),
        mapping=SemanticMapping(
            array_key="eeg",
            label_key="lbl",
            label_mapping={"sad": 0, "happy": 1},
            sampling_frequency_hz=128.0,
            channel_labels=("C3", "C4"),
        ),
    )
    assert ing_m.dataset.labels.tolist() == [0, 1]

    # 3. CSV stripped duplicate headers rejected; NaN features allowed (allow_nonfinite=True)
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("f1, f1\n1.0, 2.0\n", encoding="utf-8")
    with pytest.raises(ReaderExecutionError, match="Duplicate CSV column headers"):
        IngestionService().ingest(dup_csv)

    nan_csv = tmp_path / "nan.csv"
    nan_csv.write_text("f1,f2,label\n1.0,,0\n2.0,3.0,1\n", encoding="utf-8")
    ing_nan = IngestionService().ingest(
        nan_csv,
        mapping=SemanticMapping(feature_columns=("f1", "f2"), label_field="label"),
    )
    assert ing_nan.dataset.allow_nonfinite is True

    # 4. Token normalization (bytes, float .0)
    assert normalize_label_token(b" sad ") == "sad"
    assert normalize_label_token(1.0) == "1"
    arr_l, _ = resolve_labels([b"sad", 1.0], SemanticMapping(label_mapping={"sad": 0, "1": 1}), label_source="t", target_name="y")
    assert arr_l.tolist() == [0, 1]


def test_group_c_volt_scale_features_car_and_units():
    # 1. Volt-scale EEG (1e-5 V) produces finite frequency & time features
    rng = np.random.default_rng(7)
    volt_sig = rng.normal(scale=1e-5, size=(2, 2, 256))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="v_ds", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=volt_sig,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        units=Field.known("V"),
        channels=(ChannelMeta(index=0, original_label="C3"), ChannelMeta(index=1, original_label="C4")),
    )
    f_res = FrequencyDomainExtractor().extract(ds)
    t_res = TimeDomainExtractor().extract(ds)
    assert np.isfinite(f_res.matrix).all()
    assert np.isfinite(t_res.matrix).all()

    # 2. CAR excludes non-EEG channels
    car_data = np.array([[10.0, 20.0], [30.0, 40.0], [999.0, 999.0]])
    car_chs = (
        ChannelMeta(index=0, original_label="C3", channel_type="eeg"),
        ChannelMeta(index=1, original_label="C4", channel_type="eeg"),
        ChannelMeta(index=2, original_label="EOG", channel_type="eog"),
    )
    ref_res = apply_reference(car_data, RepresentationType.CONTINUOUS_EEG, car_chs, scheme="average")
    assert np.allclose(ref_res.data[2], [999.0, 999.0])
    assert np.allclose(ref_res.data[:2].mean(axis=0), [0.0, 0.0])

    # 3. Unknown units blocked when target_unit is set
    ds_unk = EEGDataset(
        identity=DatasetIdentity(dataset_id="unk", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=volt_sig,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        units=Field.unknown("missing"),
    )
    with pytest.raises(PolicyError, match="Cannot convert units|dataset units are unknown"):
        PreprocessingEngine().run(ds_unk, load_config(), profile=PreprocessingProfile.P1_STANDARD_CONFIGURED, target_unit="uV")

    # 4. Event-anchored windowing generates per-event trial_id
    cont = EEGDataset(
        identity=DatasetIdentity(dataset_id="c1", dataset_version="v1"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=rng.normal(size=(2, 512)),
        axes=("channels", "time"),
        sampling_frequency=Field.known(128.0),
    )
    w_res = WindowingEngine().segment_by_annotations(
        cont,
        WindowingConfig(window_sec=1.0, overlap=0.0),
        [{"onset_sec": 0.0, "duration_sec": 1.5, "description": "sad"}, {"onset_sec": 2.0, "duration_sec": 1.5, "description": "happy"}],
        {"sad": 0, "happy": 1},
    )
    assert w_res.dataset.samples[0].trial_id.value != w_res.dataset.samples[1].trial_id.value


def test_group_d_splits_metrics_and_statistics():
    # 1. Single-class y_true returns cohen_kappa=None, mcc=None
    m = compute_classification_metrics(np.array([0, 0, 0]), np.array([0, 0, 1]), class_names=("c0", "c1"))
    assert m.cohen_kappa is None
    assert m.mcc is None

    # 2. Permutations < 1 or unequal groups -> supported=False
    p0 = grouped_permutation_test(np.array([0, 1, 0, 1, 0, 1]), np.array([0, 1, 0, 1, 0, 1]), ("g1", "g1", "g2", "g2", "g3", "g3"), lambda a, b: 1.0, n_permutations=0)
    assert p0.supported is False
    p_un = grouped_permutation_test(np.array([0, 1, 0, 1, 0]), np.array([0, 1, 0, 1, 0]), ("g1", "g1", "g2", "g2", "g3"), lambda a, b: 1.0, n_permutations=5)
    assert p_un.supported is False

    with pytest.raises(ValueError, match="confidence"):
        group_bootstrap_ci(np.array([0, 1]), np.array([0, 1]), ("g1", "g2"), lambda a, b: 1.0, confidence=1.5)

    # 3. compare_models rejects unknown metric_name or None metric
    claim = PermittedClaim(
        requested_protocol="P10",
        executed_protocol="P10",
        claim_level="exploratory_only",
        allowed_axes=(),
        prohibited_claims=(),
        exploratory_only=True,
    )
    fold = FoldEvaluationRecord(fold_id=0, sample_ids=("a", "b"), y_true=np.array([0, 0]), y_pred=np.array([0, 0]))
    b1 = ModelEvaluationBundle(run_id="r1", model_id="m1", model_family="classical", representation="tabular", dataset_id="d", dataset_fingerprint="f", protocol_id="P10", class_names=("c0", "c1"), permitted_claim=claim, folds=(fold,))
    b2 = ModelEvaluationBundle(run_id="r2", model_id="m2", model_family="classical", representation="tabular", dataset_id="d", dataset_fingerprint="f", protocol_id="P10", class_names=("c0", "c1"), permitted_claim=claim, folds=(fold,))
    with pytest.raises(IncompatibleComparisonError):
        compare_models(b1, b2, metric_name="not_a_metric")
    with pytest.raises(IncompatibleComparisonError, match="undefined"):
        compare_models(b1, b2, metric_name="mcc")

    # 4. Preflight single-class training fold rejected (3 subjects, only sub2 has class 1)
    ds_bad = EEGDataset(
        identity=DatasetIdentity(dataset_id="bad_loso", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((6, 2)),
        axes=("samples", "features"),
        samples=(
            SampleRef(sample_id="s0", subject_id=Field.known("sub0"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
            SampleRef(sample_id="s1", subject_id=Field.known("sub0"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
            SampleRef(sample_id="s2", subject_id=Field.known("sub1"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
            SampleRef(sample_id="s3", subject_id=Field.known("sub1"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
            SampleRef(sample_id="s4", subject_id=Field.known("sub2"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
            SampleRef(sample_id="s5", subject_id=Field.known("sub2"), session_id=Field.missing("none"), trial_id=Field.missing("none")),
        ),
        labels=np.array([0, 0, 0, 0, 1, 1]),
    )
    with pytest.raises(SplitEligibilityError, match="training split has < 2 classes"):
        AdaptiveSplitSelector().generate_splits(ds_bad, protocol_id=ProtocolID.P01_LOSO)


def test_group_e_and_f_registry_xgboost_and_hygiene():
    reg = create_default_model_registry()
    with pytest.raises(ModelValidationError, match="Invalid parameters"):
        reg.create("L1_LOGREG", unknown_bogus_kwarg=123)

    if not XGBOOST_AVAILABLE:
        with pytest.raises(ModelUnavailableError):
            reg.create("L5_XGB")
    assert "checkpoint_path" in FoldPredictionResult.__dataclass_fields__
    assert not Path("foundation/signal_processing/artifacts/detection.py").exists()
    assert not Path("configuration").exists()


def test_r01_r02_int_labels_and_bytes_identities(tmp_path: Path):
    # R-01: integer-coded labels [0, 1] under named mapping {"sad": 0, "happy": 1}
    arr_l, spec = resolve_labels(
        [0, 1, 0, 1],
        SemanticMapping(label_mapping={"sad": 0, "happy": 1}, class_names=("sad", "happy")),
        label_source="test",
        target_name="emotion",
    )
    assert arr_l.tolist() == [0, 1, 0, 1]
    assert spec is not None and spec.class_names == ("sad", "happy")

    # R-02: NPZ bytes identities decoded cleanly (no "b'NS0'")
    npz_p = tmp_path / "bytes_ids.npz"
    np.savez(
        npz_p,
        eeg=np.random.default_rng(1).normal(size=(4, 2, 32)),
        y=np.array([0, 1, 0, 1]),
        subj=np.array([b"NS0", b"NS0", b"NS1", b"NS1"]),
        sess=np.array([b"sesA", b"sesA", b"sesB", b"sesB"]),
    )
    ing = IngestionService().ingest(
        npz_p,
        config=load_config(overrides={"dataset": {"representation": "epoched_eeg"}}),
        mapping=SemanticMapping(
            array_key="eeg",
            label_key="y",
            subject_key="subj",
            session_key="sess",
            label_mapping={"sad": 0, "happy": 1},
            class_names=("sad", "happy"),
            sampling_frequency_hz=128.0,
            channel_labels=("C3", "C4"),
        ),
    )
    assert [s.subject_id.value for s in ing.dataset.samples] == ["NS0", "NS0", "NS1", "NS1"]
    assert [s.session_id.value for s in ing.dataset.samples] == ["sesA", "sesA", "sesB", "sesB"]
    assert ing.dataset.labels.tolist() == [0, 1, 0, 1]
