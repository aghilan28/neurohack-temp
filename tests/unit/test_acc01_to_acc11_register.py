"""Regression tests covering all 11 items (ACC-01..ACC-11) of the Accuracy Audit Register."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from emolab.config import load_config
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
from emolab.eval import EvaluationEngine, FoldEvaluationRecord, ModelEvaluationBundle, aggregate_oof
from emolab.features import FeatureEngine
from emolab.features.exceptions import FeatureExtractionError
from emolab.features.frequency_domain import FrequencyDomainExtractor
from emolab.features.subject_normalization import SubjectNormalizer
from emolab.features.time_domain import TimeDomainExtractor
from emolab.models import FoldTrainingConfig, FoldTrainingPipeline, TangentSpaceFusionModel
from emolab.prep import PreprocessingEngine, WindowingConfig, WindowingEngine
from emolab.prep.filtering import FilteringValidationError, apply_filter
from emolab.prep.qc import QualityControlEngine
from emolab.splits import AdaptiveSplitSelector, FitLedger, FoldContext, LeakageError, SplitBoundary
from emolab.splits.grouping import resolve_axis_values


def _make_epoched_ds(n_ep: int = 12, n_ch: int = 4, n_samp: int = 256, sfreq: float = 128.0) -> EEGDataset:
    rng = np.random.default_rng(11)
    ch_names = ("Fp1", "Fp2", "C3", "C4")[:n_ch]
    chs = tuple(ChannelMeta(index=i, original_label=c, canonical_label=c, channel_type="eeg") for i, c in enumerate(ch_names))
    samples = tuple(
        SampleRef(
            sample_id=f"w{i}",
            subject_id=Field.known(f"sub-{i // 4:03d}"),
            session_id=Field.known("ses1"),
            trial_id=Field.known(f"t{i // 2}"),
            stimulus_id=Field.known(f"stim_{(i // 2) % 2}"),
        )
        for i in range(n_ep)
    )
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="acc_ds", dataset_version="1.0"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.normal(scale=1e-5, size=(n_ep, n_ch, n_samp)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(sfreq),
        units=Field.known("V"),
        channels=chs,
        samples=samples,
        labels=np.array([i % 2 for i in range(n_ep)], dtype=np.int64),
        label_spec=LabelSpec(target_name="emotion", task_type=TaskType.BINARY_CLASSIFICATION, class_names=("neg", "pos"), class_ids=(0, 1)),
    )


def test_acc01_trial_aggregation_and_fold_integrity():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([[0.8, 0.2], [0.7, 0.3], [0.3, 0.7], [0.2, 0.8]])
    trial_keys = ("t0", "t0", "t1", "t1")

    with pytest.raises(LeakageError, match="spans folds"):
        aggregate_oof(y_true, y_pred, y_proba, trial_keys, np.array([0, 1, 1, 1]), (0, 1))

    res = aggregate_oof(y_true, y_pred, y_proba, trial_keys, np.array([0, 0, 1, 1]), (0, 1), mode="mean_proba")
    assert res.y_true.tolist() == [0, 1]
    assert res.y_pred.tolist() == [0, 1]

    # Aggregation never reads y_true to compute y_pred / y_proba
    res_perm = aggregate_oof(np.array([1, 1, 0, 0]), y_pred, y_proba, trial_keys, np.array([0, 0, 1, 1]), (0, 1), mode="mean_proba")
    assert np.array_equal(res.y_pred, res_perm.y_pred)


def test_acc02_subject_normalization_and_ledger():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(12, 6))
    subjects = tuple(f"sub-{i // 4:03d}" for i in range(12))
    Xa, _ = SubjectNormalizer(mode="robust").transform(X, subjects)
    Xp = X.copy()
    mask = np.array(subjects) != "sub-001"
    Xp[mask] = rng.permutation(Xp[mask])
    Xb, _ = SubjectNormalizer(mode="robust").transform(Xp, subjects)
    own = np.array(subjects) == "sub-001"
    assert np.array_equal(Xa[own], Xb[own])

    with pytest.warns(UserWarning, match="no baseline intervals"):
        SubjectNormalizer(mode="baseline_logratio").transform(X, subjects, baseline_mask=None)


def test_acc03_stimulus_confound_and_p09():
    ds = _make_epoched_ds(n_ep=18)
    # 3 subjects x 3 stimuli x 2 windows = 18 samples
    samples = tuple(
        SampleRef(
            sample_id=f"w{i}",
            subject_id=Field.known(f"sub-{i // 6:03d}"),
            session_id=Field.known("ses1"),
            trial_id=Field.known(f"t{i}"),
            stimulus_id=Field.known(f"stim_{(i // 2) % 3}"),
        )
        for i in range(18)
    )
    ds = EEGDataset(
        identity=ds.identity,
        representation_type=ds.representation_type,
        data=ds.data,
        axes=ds.axes,
        sampling_frequency=ds.sampling_frequency,
        units=ds.units,
        channels=ds.channels,
        samples=samples,
        labels=np.array([(i // 2) % 2 for i in range(18)], dtype=np.int64),
        label_spec=ds.label_spec,
    )
    cfg = load_config("examples/minimal_csv.yaml")
    plan_p01 = AdaptiveSplitSelector().generate_splits(ds, cfg, protocol_id="P01")
    assert plan_p01.permitted_claim.stimulus_confounded is True
    assert "stimulus_generalization" in plan_p01.permitted_claim.prohibited_claims
    assert any("Shared stimuli" in w for w in plan_p01.permitted_claim.warnings)

    plan_p09 = AdaptiveSplitSelector().generate_splits(ds, cfg, protocol_id="P09")
    subj, stim = resolve_axis_values(ds, "subject_id"), resolve_axis_values(ds, "stimulus_id")
    for b in plan_p09.manifest.folds:
        assert not ({subj[i] for i in b.train_indices} & {subj[i] for i in b.test_indices})
        assert not ({stim[i] for i in b.train_indices} & {stim[i] for i in b.test_indices})


def test_acc04_log_power_and_per_band_de():
    ds = _make_epoched_ds(n_ep=6, n_ch=2, n_samp=256, sfreq=128.0)
    # Inject pure 10 Hz sine on ch0 so alpha DE >> gamma DE
    t = np.arange(256) / 128.0
    arr = ds.data.copy()
    arr[:, 0, :] = 1e-4 * np.sin(2.0 * np.pi * 10.0 * t)
    ds_alpha = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type, data=arr, axes=ds.axes,
        sampling_frequency=ds.sampling_frequency, units=ds.units, channels=ds.channels, samples=ds.samples, labels=ds.labels,
    )
    ef_raw = FrequencyDomainExtractor().extract(ds_alpha, {"log_transform": False})
    ef_log = FrequencyDomainExtractor().extract(ds_alpha, {"log_transform": True})
    names = list(ef_log.feature_names)
    assert len([n for n in names if "__freq__de__" in n]) == 2 * 5
    assert ef_log.matrix[:, names.index("Fp1__freq__de__alpha")].mean() > ef_log.matrix[:, names.index("Fp1__freq__de__gamma")].mean() + 3.0
    idx_a = list(ef_raw.feature_names).index("Fp2__freq__abs_power__alpha")
    assert ef_log.params["log_transform"] is True
    assert np.allclose(ef_log.matrix[:, idx_a], np.log10(np.maximum(ef_raw.matrix[:, idx_a], 1e-12)))


def test_acc05_no_analytic_duplicate_columns():
    ds = _make_epoched_ds(n_ep=4, n_ch=2, n_samp=128)
    ef = TimeDomainExtractor().extract(ds)
    assert "rms" in ef.params["dropped_columns"]
    assert "hjorth_activity" in ef.params["dropped_columns"]
    assert "mean" in ef.params["dropped_columns"]
    assert not any(n.endswith("__rms") or n.endswith("__hjorth_activity") or n.endswith("__mean") for n in ef.feature_names)


def test_acc06_filter_epoch_order_and_short_epoch_guard():
    with pytest.raises(FilteringValidationError, match="too short to estimate"):
        apply_filter(np.zeros((1, 4, 64)), RepresentationType.EPOCHED_EEG, Field.known(128.0), operation="bandpass", low_hz=0.5, high_hz=40.0)

    cont = EEGDataset(
        identity=DatasetIdentity(dataset_id="c", dataset_version="1.0"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.random.default_rng(1).normal(size=(2, 128 * 10)),
        axes=("channels", "time"),
        sampling_frequency=Field.known(128.0),
        units=Field.known("V"),
        channels=(ChannelMeta(index=0, original_label="C3"), ChannelMeta(index=1, original_label="C4")),
        samples=(SampleRef(sample_id="s0", subject_id=Field.known("sub-000"), session_id=Field.missing("x"), trial_id=Field.missing("x")),),
    )
    filt = PreprocessingEngine().run_continuous(cont).dataset
    ep = WindowingEngine().segment(filt, WindowingConfig(window_sec=4.0, overlap=0.5)).dataset
    assert ep.representation_type == RepresentationType.EPOCHED_EEG
    assert ep.data.shape[1:] == (2, 512)


def test_acc07_family_selection_dasm_rasm_and_ratios():
    ds = _make_epoched_ds(n_ep=4, n_ch=4, n_samp=256)
    fe = FeatureEngine()
    for fam in ("rbp", "de", "spec_ent", "ratios", "dasm", "rasm", "hjorth", "moments"):
        cfg = load_config("examples/minimal_csv.yaml", overrides={"features": {"families": [fam]}})
        fds, _ = fe.extract_tabular(ds, config=cfg)
        assert fds.data.shape[1] > 0

    with pytest.raises(FeatureExtractionError, match="No columns"):
        from emolab.features.engine import _filter_extracted_by_families
        ef = FrequencyDomainExtractor().extract(ds)
        _filter_extracted_by_families(ef, ("nonexistent",))


def test_acc08_pca_fusion_and_nested_selection():
    ds = _make_epoched_ds(n_ep=16, n_ch=4, n_samp=256)
    fe = FeatureEngine()
    cov_res = fe.extract_covariance(ds)
    tab_ds, _ = fe.extract_tabular(ds)
    m = TangentSpaceFusionModel(C=0.1).fit({"cov": cov_res.matrices[:12], "tab": tab_ds.data[:12]}, ds.labels[:12])
    preds = m.predict({"cov": cov_res.matrices[12:], "tab": tab_ds.data[12:]})
    assert preds.shape == (4,)

    b = SplitBoundary(
        experiment_id="e", protocol_id="P01", fold_id=0,
        train_indices=tuple(range(12)), test_indices=tuple(range(12, 16)),
        train_sample_ids=tuple(f"w{i}" for i in range(12)),
        test_sample_ids=tuple(f"w{i}" for i in range(12, 16)),
        enforced_disjoint_keys=("subject_id",),
    )
    ledger = FitLedger()
    ctx = FoldContext(b, ledger=ledger)
    FoldTrainingPipeline().fit_predict(
        X=tab_ds.data, y=ds.labels, fold_ctx=ctx,
        cfg=FoldTrainingConfig(model_id="L1_LOGREG", reduce_dim=4, whiten=True),
        representation="tabular",
    )
    assert "PCA" in [e.component_name for e in ledger.entries_for_fold(0)]


def test_acc09_qc_populates_exclusions_for_bursts():
    ds = _make_epoched_ds(n_ep=6, n_ch=2, n_samp=256)
    arr = ds.data.copy()
    arr[2, 0, 10] = 500e-6  # 500 uV spike in V
    ds_burst = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type, data=arr, axes=ds.axes,
        sampling_frequency=ds.sampling_frequency, units=ds.units, channels=ds.channels, samples=ds.samples, labels=ds.labels,
    )
    rep = QualityControlEngine(p2p_uv=150.0, exclusion_policy="flag").evaluate(ds_burst)
    flagged = {i for e in rep.exclusions for i in e.excluded_identities}
    assert "2" in flagged


def test_acc10_three_estimands_reported(tmp_path: Path):
    from emolab.report import ReportGenerator
    from emolab.splits.claims import ClaimLevel, PermittedClaim

    bundle = ModelEvaluationBundle(
        run_id="est_test", dataset_id="d", dataset_fingerprint="f" * 64, config_fingerprint="c" * 64,
        model_id="L1_LOGREG", model_family="linear", representation="tabular", protocol_id="P01",
        class_names=("neg", "pos"), seed=42,
        permitted_claim=PermittedClaim(
            requested_protocol="P01", executed_protocol="P01",
            claim_level=ClaimLevel.SUBJECT_GENERALIZATION, allowed_axes=("subject_id",), prohibited_claims=(),
        ),
        folds=(
            FoldEvaluationRecord(fold_id=0, sample_ids=("w0", "w1"), group_ids=("S0", "S0"), y_true=np.array([0, 0]), y_pred=np.array([0, 0]), y_proba=np.array([[0.9, 0.1], [0.8, 0.2]])),
            FoldEvaluationRecord(fold_id=1, sample_ids=("w2", "w3"), group_ids=("S1", "S1"), y_true=np.array([1, 1]), y_pred=np.array([1, 1]), y_proba=np.array([[0.2, 0.8], [0.1, 0.9]])),
        ),
    )
    agg = aggregate_oof(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]), ("t0", "t0", "t1", "t1"), np.array([0, 0, 1, 1]), (0, 1), group_ids=("S0", "S0", "S1", "S1"))
    summary = EvaluationEngine().evaluate_bundle(bundle, n_boot=20, trial_result=agg, headline_unit="trial")
    assert summary.headline_unit == "trial"
    assert summary.trial_balanced_accuracy == pytest.approx(1.0)
    md = ReportGenerator().generate_markdown(summary)
    for lbl in ("Window-level", "Trial-level", "Subject-macro"):
        assert lbl in md


def test_acc11_fit_predict_slices_train_matrix_once():
    ds = _make_epoched_ds(n_ep=12, n_ch=2, n_samp=128)
    tab_ds, _ = FeatureEngine().extract_tabular(ds)
    b = SplitBoundary(
        experiment_id="e", protocol_id="P01", fold_id=0,
        train_indices=tuple(range(8)), test_indices=tuple(range(8, 12)),
        train_sample_ids=tuple(f"w{i}" for i in range(8)), test_sample_ids=tuple(f"w{i}" for i in range(8, 12)),
        enforced_disjoint_keys=("subject_id",),
    )
    ctx = FoldContext(b, ledger=FitLedger())
    with mock.patch.object(ctx, "guard_fit", wraps=ctx.guard_fit) as spy:
        FoldTrainingPipeline().fit_predict(X=tab_ds.data, y=ds.labels, fold_ctx=ctx, cfg=FoldTrainingConfig(model_id="L1_LOGREG"), representation="tabular")
    assert len(spy.call_args_list) == 1
