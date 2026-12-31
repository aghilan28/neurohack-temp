"""Phase 1 Remediation Unit & Integration Regression Tests (P1-A01..P1-A20)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from emolab import NeuroVisionPipeline
from emolab.cli import cmd_predict, cmd_run
from emolab.config import SignalConfig, load_config
from emolab.contracts import (
    ChannelMeta,
    DatasetIdentity,
    EEGDataset,
    Field,
    FieldState,
    LabelSpec,
    RepresentationType,
    SampleRef,
    TaskType,
)
from emolab.eval import EvaluationEngine, FoldEvaluationRecord, MetricValidationError, ModelEvaluationBundle
from emolab.ingest import IngestionService, MappingValidationError, SemanticMapping
from emolab.models import ModelCompatibilityError, create_default_model_registry, select_best_model_nested
from emolab.prep import FilteringValidationError, QCStatus, QualityControlEngine, apply_filter
from emolab.splits import (
    AdaptiveSplitSelector,
    ClaimLevel,
    FitLedger,
    FoldContext,
    ProtocolID,
    SplitEligibilityError,
    derive_permitted_claim,
)
from emolab.tracking import compute_dataset_fingerprint


def _lspec() -> LabelSpec:
    return LabelSpec(
        target_name="emotion",
        task_type=TaskType.BINARY_CLASSIFICATION,
        class_names=("neg", "pos"),
        class_ids=(0, 1),
    )


def _sample(i: int, *, subj: str = "S0", stim: str | None = None, grp: str | None = None) -> SampleRef:
    return SampleRef(
        sample_id=f"s_{i}",
        subject_id=Field.known(subj),
        session_id=Field.known("ses1"),
        trial_id=Field.known(f"t_{i}"),
        stimulus_id=Field.known(stim) if stim is not None else Field.not_applicable("no stim"),
        group_id=Field.known(grp) if grp is not None else Field.not_applicable("no grp"),
    )


def test_p1_a01_content_derived_fingerprint():
    rng = np.random.default_rng(1)
    X1 = rng.normal(size=(12, 4))
    X2 = X1.copy()
    X2[0, 0] += 1e-3
    y1 = np.array([0, 1] * 6)
    y2 = np.array([1, 0] * 6)
    samples1 = tuple(_sample(i, subj=f"S{i%3}") for i in range(12))
    samples2 = tuple(_sample(i, subj=f"S{(i+1)%3}") for i in range(12))

    ds_base = EEGDataset(
        identity=DatasetIdentity(dataset_id="d1", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=X1,
        axes=("samples", "features"),
        feature_names=("f0", "f1", "f2", "f3"),
        samples=samples1,
        labels=y1,
        label_spec=_lspec(),
    )
    ds_same_f_order = EEGDataset(
        identity=DatasetIdentity(dataset_id="d1", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.asfortranarray(X1.astype(">f8")),
        axes=("samples", "features"),
        feature_names=("f0", "f1", "f2", "f3"),
        samples=samples1,
        labels=y1,
        label_spec=_lspec(),
    )
    fp_base = compute_dataset_fingerprint(ds_base)
    assert len(fp_base) == 64
    assert fp_base == compute_dataset_fingerprint(ds_same_f_order)

    # Different numerical data -> different fingerprint
    ds_diff_x = EEGDataset(
        identity=ds_base.identity, representation_type=ds_base.representation_type,
        data=X2, axes=ds_base.axes, feature_names=ds_base.feature_names,
        samples=samples1, labels=y1, label_spec=ds_base.label_spec,
    )
    assert compute_dataset_fingerprint(ds_diff_x) != fp_base

    # Different labels -> different fingerprint
    ds_diff_y = EEGDataset(
        identity=ds_base.identity, representation_type=ds_base.representation_type,
        data=X1, axes=ds_base.axes, feature_names=ds_base.feature_names,
        samples=samples1, labels=y2, label_spec=ds_base.label_spec,
    )
    assert compute_dataset_fingerprint(ds_diff_y) != fp_base

    # Different sample/subject identities -> different fingerprint
    ds_diff_s = EEGDataset(
        identity=ds_base.identity, representation_type=ds_base.representation_type,
        data=X1, axes=ds_base.axes, feature_names=ds_base.feature_names,
        samples=samples2, labels=y1, label_spec=ds_base.label_spec,
    )
    assert compute_dataset_fingerprint(ds_diff_s) != fp_base

    # Different feature names -> different fingerprint
    ds_diff_fn = EEGDataset(
        identity=ds_base.identity, representation_type=ds_base.representation_type,
        data=X1, axes=ds_base.axes, feature_names=("f1", "f0", "f2", "f3"),
        samples=samples1, labels=y1, label_spec=ds_base.label_spec,
    )
    assert compute_dataset_fingerprint(ds_diff_fn) != fp_base

    # Channel reordering changes fingerprint
    chs_a = (ChannelMeta(index=0, original_label="C3"), ChannelMeta(index=1, original_label="C4"))
    chs_b = (ChannelMeta(index=0, original_label="C4"), ChannelMeta(index=1, original_label="C3"))
    ep_a = EEGDataset(
        identity=DatasetIdentity(dataset_id="ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.normal(size=(4, 2, 32)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=chs_a,
    )
    ep_b = EEGDataset(
        identity=ep_a.identity, representation_type=ep_a.representation_type,
        data=ep_a.data, axes=ep_a.axes, sampling_frequency=ep_a.sampling_frequency, channels=chs_b,
    )
    assert compute_dataset_fingerprint(ep_a) != compute_dataset_fingerprint(ep_b)

    # Signed-zero & NaN normalization
    arr_neg0 = np.array([[-0.0, np.nan], [1.0, 2.0]], dtype=np.float64)
    arr_pos0 = np.array([[0.0, np.nan], [1.0, 2.0]], dtype=np.float64)
    ds_n0 = EEGDataset(
        identity=DatasetIdentity(dataset_id="nan", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=arr_neg0, axes=("samples", "features"), allow_nonfinite=True,
    )
    ds_p0 = EEGDataset(
        identity=ds_n0.identity, representation_type=ds_n0.representation_type,
        data=arr_pos0, axes=ds_n0.axes, allow_nonfinite=True,
    )
    assert compute_dataset_fingerprint(ds_n0) == compute_dataset_fingerprint(ds_p0)

    # Large array (> 4 MB) chunked hashing succeeds
    big = np.zeros((1024, 1024), dtype=np.float64)  # 8 MB
    ds_big = EEGDataset(
        identity=DatasetIdentity(dataset_id="big", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=big, axes=("samples", "features"),
    )
    assert len(compute_dataset_fingerprint(ds_big)) == 64


def test_p1_a02_p1_a03_p09_rectangle_and_auto_exclusion():
    rng = np.random.default_rng(7)
    samples, ys = [], []
    idx = 0
    for s_i in range(4):
        for t_i in range(3):
            for rep in range(2):
                samples.append(_sample(idx, subj=f"S{s_i}", stim=f"T{t_i}"))
                ys.append(rep % 2)
                idx += 1

    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p09_grid", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.normal(size=(len(samples), 6)),
        axes=("samples", "features"),
        feature_names=tuple(f"f{j}" for j in range(6)),
        samples=tuple(samples),
        labels=np.array(ys, dtype=int),
        label_spec=_lspec(),
    )

    sel = AdaptiveSplitSelector()
    # P09 must NOT be auto-selected
    assert sel.select_protocol(ds) != ProtocolID.P09_DOUBLE_DISJOINT

    # Explicit P09 produces true rectangular double-disjoint folds
    plan = sel.generate_splits(ds, protocol_id="P09")
    assert plan.permitted_claim.claim_level == ClaimLevel.DOUBLE_DISJOINT
    assert plan.n_folds == 12
    for b in plan.manifest.folds:
        tr_subj = {ds.samples[i].subject_id.value for i in b.train_indices}
        te_subj = {ds.samples[i].subject_id.value for i in b.test_indices}
        tr_stim = {ds.samples[i].stimulus_id.value for i in b.train_indices}
        te_stim = {ds.samples[i].stimulus_id.value for i in b.test_indices}
        assert tr_subj.isdisjoint(te_subj)
        assert tr_stim.isdisjoint(te_stim)
        assert len(b.train_indices) + len(b.test_indices) < len(samples)  # cross-strips excluded

    # Single-class test fold is permitted when TRAIN has >= 2 classes
    y_single_test = np.array([0 if ds.samples[i].subject_id.value == "S0" and ds.samples[i].stimulus_id.value == "T0" else i % 2 for i in range(len(samples))])
    ds_sc = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type,
        data=ds.data, axes=ds.axes, feature_names=ds.feature_names,
        samples=ds.samples, labels=y_single_test, label_spec=ds.label_spec,
    )
    plan_sc = sel.generate_splits(ds_sc, protocol_id="P09")
    assert plan_sc.n_folds >= 2

    # Insufficient stimuli (< 3) raises SplitEligibilityError
    ds_2stim = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type,
        data=ds.data[:16], axes=ds.axes, feature_names=ds.feature_names,
        samples=tuple(_sample(i, subj=f"S{i%4}", stim=f"T{i%2}") for i in range(16)),
        labels=np.array([i % 2 for i in range(16)]), label_spec=ds.label_spec,
    )
    with pytest.raises(SplitEligibilityError):
        sel.generate_splits(ds_2stim, protocol_id="P09")


def test_p1_a04_p02_group_id_and_group_key():
    rng = np.random.default_rng(11)
    samples = tuple(_sample(i, subj=f"S{i%4}", grp=f"G{i%3}") for i in range(18))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p02_ds", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.normal(size=(18, 4)),
        axes=("samples", "features"),
        samples=samples,
        labels=np.array([i % 2 for i in range(18)]),
        label_spec=_lspec(),
    )
    sel = AdaptiveSplitSelector()
    plan_grp = sel.generate_splits(ds, protocol_id="P02")
    assert plan_grp.n_folds == 3

    cfg_sub = load_config(overrides={"evaluation": {"protocol_id": "P02", "group_key": "subject_id"}})
    assert sel.select_protocol(ds, cfg_sub) == ProtocolID.P02_LEAVE_ONE_GROUP_OUT
    plan_sub = sel.generate_splits(ds, cfg_sub)
    assert plan_sub.n_folds == 4

    # Missing group_id raises SplitEligibilityError
    ds_nogrp = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type,
        data=ds.data, axes=ds.axes,
        samples=tuple(_sample(i, subj=f"S{i%4}", grp=None) for i in range(18)),
        labels=ds.labels, label_spec=ds.label_spec,
    )
    with pytest.raises(SplitEligibilityError):
        sel.generate_splits(ds_nogrp, protocol_id="P02")


def test_p1_a07_p1_a08_p05_repeated_split_and_group_requirement():
    rng = np.random.default_rng(21)
    samples = tuple(_sample(i, subj=f"S{i%4}") for i in range(24))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p05_ds", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.normal(size=(24, 5)),
        axes=("samples", "features"),
        feature_names=tuple(f"f{j}" for j in range(5)),
        samples=samples,
        labels=np.array([i % 2 for i in range(24)]),
        label_spec=_lspec(),
    )
    sel = AdaptiveSplitSelector()
    plan = sel.generate_splits(ds, load_config(overrides={"evaluation": {"protocol_id": "P05", "n_splits": 4, "seed": 42}}))
    folds = []
    for b in plan.manifest.folds:
        folds.append(FoldEvaluationRecord(
            fold_id=b.fold_id,
            sample_ids=b.test_sample_ids,
            group_ids=tuple(ds.samples[i].subject_id.value for i in b.test_indices),
            y_true=ds.labels[list(b.test_indices)],
            y_pred=ds.labels[list(b.test_indices)],
        ))
    bundle = ModelEvaluationBundle(
        run_id="r_p05", dataset_id="p05_ds", dataset_fingerprint=plan.manifest.dataset_fingerprint,
        model_id="L1_LOGREG", model_family="classical", representation="tabular",
        protocol_id="P05", class_names=("neg", "pos"), permitted_claim=plan.permitted_claim,
        folds=tuple(folds), is_repeated_split=True,
    )
    summary = EvaluationEngine().evaluate_bundle(bundle, n_boot=50, seed=42)
    assert summary.is_repeated_split is True
    assert summary.pooled_is_oof is False
    assert any("Repeated-split" in w for w in summary.evaluation_warnings)

    # Non-exploratory bundle without group_ids must raise MetricValidationError
    bad_bundle = ModelEvaluationBundle(
        run_id="r_bad", dataset_id="p05_ds", dataset_fingerprint=plan.manifest.dataset_fingerprint,
        model_id="L1_LOGREG", model_family="classical", representation="tabular",
        protocol_id="P01", class_names=("neg", "pos"),
        permitted_claim=derive_permitted_claim(
            requested_protocol="P01", executed_protocol=ProtocolID.P01_LOSO,
            enforced_keys=("subject_id",), n_groups=4,
        ),
        folds=(FoldEvaluationRecord(fold_id=0, sample_ids=("a", "b"), y_true=np.array([0, 1]), y_pred=np.array([0, 1])),),
    )
    with pytest.raises(MetricValidationError):
        bad_bundle.pooled_arrays()


def test_p1_a10_p1_a11_per_epoch_qc_and_filter_padding():
    rng = np.random.default_rng(31)
    arr = rng.normal(size=(3, 2, 64))
    arr[1, 1, :] = 5.0  # Flat only in epoch 1, channel 1
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="qc_ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=arr, axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=(ChannelMeta(index=0, original_label="C3"), ChannelMeta(index=1, original_label="C4")),
    )
    rep = QualityControlEngine().evaluate(ds)
    ep_ch = next(c for c in rep.checks if c.check_id == "QC_FLAT_EPOCH_CHANNELS")
    assert ep_ch.status == QCStatus.WARNING
    assert "epoch_1:C4" in ep_ch.affected_identities

    # Filter padding checks: bandpass order=4 requires >= 25; notch requires >= 10
    with pytest.raises(FilteringValidationError, match="min_required_samples=25"):
        apply_filter(np.ones((2, 24)), RepresentationType.CONTINUOUS_EEG, Field.known(128.0), operation="bandpass", low_hz=1.0, high_hz=40.0, order=4)
    res_bp = apply_filter(np.ones((2, 25)), RepresentationType.CONTINUOUS_EEG, Field.known(128.0), operation="bandpass", low_hz=1.0, high_hz=40.0, order=4)
    assert res_bp.data.shape == (2, 25)

    with pytest.raises(FilteringValidationError, match="min_required_samples=10"):
        apply_filter(np.ones((2, 9)), RepresentationType.CONTINUOUS_EEG, Field.known(128.0), operation="notch", freq_hz=50.0)
    res_n = apply_filter(np.ones((2, 10)), RepresentationType.CONTINUOUS_EEG, Field.known(128.0), operation="notch", freq_hz=50.0)
    assert res_n.data.shape == (2, 10)


def test_p1_a12_p1_a13_csv_identity_and_predict_consistency(tmp_path):
    csv_p = tmp_path / "data.csv"
    csv_p.write_text(
        "subject,f1,f2,f3,label\n"
        "S1,1.0,2.0,3.0,0\n"
        ",1.1,2.1,3.1,1\n"
        "nan,1.2,2.2,3.2,0\n"
        "  ,1.3,2.3,3.3,1\n"
        "S2,1.4,2.4,3.4,0\n"
        "S2,1.5,2.5,3.5,1\n"
        "S3,1.6,2.6,3.6,0\n"
        "S3,1.7,2.7,3.7,1\n",
        encoding="utf-8",
    )
    ing_svc = IngestionService()
    ds = ing_svc.ingest(csv_p, mapping=SemanticMapping(subject_field="subject", label_field="label")).dataset
    assert ds.samples[0].subject_id.state == FieldState.KNOWN
    assert ds.samples[1].subject_id.state == FieldState.MISSING
    assert ds.samples[2].subject_id.state == FieldState.MISSING
    assert ds.samples[3].subject_id.state == FieldState.MISSING
    assert ds.feature_names == ("f1", "f2", "f3")

    # Label in feature_columns rejected
    with pytest.raises(MappingValidationError):
        ing_svc.ingest(csv_p, mapping=SemanticMapping(subject_field="subject", label_field="label", feature_columns=("f1", "label")))

    # Ambiguous unlabeled CSV rejected
    with pytest.raises(MappingValidationError):
        ing_svc.ingest(csv_p, mapping=SemanticMapping(subject_field="subject"))

    # cmd_run + cmd_predict on clean labeled CSV
    clean_csv = tmp_path / "clean.csv"
    clean_csv.write_text(
        "subject,f1,f2,f3,label\n"
        "S1,0.1,0.2,0.3,0\nS1,0.2,0.3,0.4,1\n"
        "S2,1.1,1.2,1.3,0\nS2,1.2,1.3,1.4,1\n"
        "S3,2.1,2.2,2.3,0\nS3,2.2,2.3,2.4,1\n",
        encoding="utf-8",
    )
    cfg_p = tmp_path / "cfg.yaml"
    runs_dir = tmp_path / "runs"
    cfg_p.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {clean_csv.as_posix()}\n"
        "metadata:\n  subject_field: subject\n"
        "labels:\n  target_field: label\n"
        "model:\n  model_id: L1_LOGREG\n"
        "evaluation:\n  seed: 42\n  n_splits: 2\n",
        encoding="utf-8",
    )
    run_out = cmd_run(cfg_p, run_id="r_csv")
    assert run_out["run_id"] == "r_csv"
    pred_out = cmd_predict(
        runs_dir / "r_csv" / "models" / "L1_LOGREG.joblib",
        clean_csv,
        config_path=cfg_p,
        allow_untrusted_artifact=True,
    )
    assert pred_out["n_samples"] == 6

    # Feature schema mismatch rejected in predict()
    bad_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="bad", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=np.ones((2, 2)), axes=("samples", "features"), feature_names=("f1", "f2"),
    )
    with pytest.raises(ModelCompatibilityError):
        # Explicitly trust the run-local artifact created in this test to verify schema mismatch check
        NeuroVisionPipeline().predict(runs_dir / "r_csv" / "models" / "L1_LOGREG.joblib", bad_ds, trusted_local=True)


def test_p1_a17_p1_a18_p1_a19_p1_a20_lazy_mne_template_powerline_and_qc_persist(eeg_fixture_paths, tmp_path):
    # P1-A17: Subprocess blocking mne allows emolab + CSV, blocks EDF cleanly
    code = (
        "import sys; sys.modules['mne'] = None; "
        "import emolab; from emolab.ingest import IngestionService, SemanticMapping; "
        "import tempfile, pathlib; p = pathlib.Path(tempfile.mkdtemp()) / 'a.csv'; "
        "p.write_text('s,f1,y\\nS1,1.0,0\\nS2,2.0,1\\n'); "
        "ds = IngestionService().ingest(p, mapping=SemanticMapping(subject_field='s', label_field='y')).dataset; "
        "assert ds.data.shape == (2, 1); print('LAZY_MNE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "LAZY_MNE_OK" in proc.stdout

    # P1-A18 & P1-A19: Template YAML loads and powerline default is 50.0 Hz
    tpl_cfg = load_config("docs/templates/run_config.template.yaml")
    assert tpl_cfg.signal.powerline_hz == 50.0
    assert SignalConfig().powerline_hz == 50.0
    assert SignalConfig(powerline_hz=60.0).powerline_hz == 60.0

    # P1-A20: Persisted QC report in runs/<run_id>/preprocessing/qc_report.json
    rng = np.random.default_rng(99)
    ep_data = rng.normal(size=(12, 3, 256))
    ep_data[0, 1, :] = 0.0  # Flat channel in epoch 0
    samples = tuple(_sample(i, subj=f"S{i%3}") for i in range(12))
    ds_ep = EEGDataset(
        identity=DatasetIdentity(dataset_id="qc_persist", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=ep_data, axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        channels=tuple(ChannelMeta(index=i, original_label=f"C{i}") for i in range(3)),
        samples=samples, labels=np.array([i % 2 for i in range(12)]), label_spec=_lspec(),
    )
    cfg = load_config(overrides={"model": {"model_id": "L1_LOGREG"}, "evaluation": {"protocol_id": "P01"}})
    res = NeuroVisionPipeline().run(cfg, dataset=ds_ep, run_id="r_qc", runs_dir=tmp_path)
    qc_file = res.run_dir / "preprocessing" / "qc_report.json"
    assert qc_file.exists()
    qc_json = json.loads(qc_file.read_text(encoding="utf-8"))
    assert qc_json["powerline_hz"] == 50.0
    assert qc_json["qc_report"] is not None
    ep_ch = next(c for c in qc_json["qc_report"]["checks"] if c["check_id"] == "QC_FLAT_EPOCH_CHANNELS")
    assert "epoch_0:C1" in ep_ch["affected_identities"]


def test_p1_a06_nested_selection_ledger():
    rng = np.random.default_rng(55)
    samples = tuple(_sample(i, subj=f"S{i%4}") for i in range(24))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="nested_ds", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.normal(size=(24, 6)), axes=("samples", "features"),
        samples=samples, labels=np.array([(i // 4) % 2 for i in range(24)]), label_spec=_lspec(),
    )
    plan = AdaptiveSplitSelector().generate_splits(ds, protocol_id="P01")
    ctx = FoldContext(plan.manifest.folds[0], ledger=FitLedger())
    sel_res = select_best_model_nested(
        candidate_ids=("L0_MAJORITY", "L1_LOGREG"),
        dataset=ds,
        outer_ctx=ctx,
        score_fn=lambda yt, yp: float(np.mean(yt == yp)),
        n_inner_splits=2,
    )
    assert sel_res.inner_fit_ledger_entries > 0
    assert create_default_model_registry() is not None
