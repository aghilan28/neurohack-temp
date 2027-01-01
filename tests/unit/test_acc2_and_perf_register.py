"""Regression and verification tests for ACC2-01..08 and PERF-01..08."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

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
from emolab.eval import aggregate_features
from emolab.features import FeatureEngine, FeatureExtractionError
from emolab.features.covariance import CovarianceConfig, CovarianceExtractor
from emolab.features.time_domain import TimeDomainExtractor
from emolab.models import FoldTrainingConfig, FoldTrainingPipeline
from emolab.models.riemannian import (
    TangentSpaceCache,
    TangentSpaceFusionModel,
    _log_euclidean_mean,
    _tangent_map,
    per_subject_recenter,
    validate_spd_batch,
)
from emolab.pipeline import NeuroVisionPipeline
from emolab.prep import PreprocessingEngine
from emolab.splits import FitLedger, FoldContext, SplitBoundary
from emolab.splits.exceptions import ClaimGovernanceError


def _make_multi_subject_epoched(n_subj: int = 4, trials_per_subj: int = 4, wins_per_trial: int = 3, n_ch: int = 4, n_samp: int = 256) -> EEGDataset:
    rng = np.random.default_rng(7)
    n_ep = n_subj * trials_per_subj * wins_per_trial
    data = rng.normal(scale=1e-5, size=(n_ep, n_ch, n_samp))
    t = np.arange(n_samp) / 128.0
    ch_names = ("Fp1", "Fp2", "C3", "C4")[:n_ch]
    chs = tuple(ChannelMeta(index=i, original_label=c, channel_type="eeg") for i, c in enumerate(ch_names))
    samples = []
    labels = []
    idx = 0
    for s in range(n_subj):
        for tr in range(trials_per_subj):
            lbl = tr % 2
            stim = f"clip_{tr}"
            for w in range(wins_per_trial):
                if lbl == 1:
                    data[idx, :, :] += 2e-5 * np.sin(2.0 * np.pi * 10.0 * t)
                samples.append(
                    SampleRef(
                        sample_id=f"s{s}_t{tr}_w{w}",
                        subject_id=Field.known(f"sub-{s:03d}"),
                        session_id=Field.known("ses-1"),
                        trial_id=Field.known(f"sub-{s:03d}_t{tr}"),
                        stimulus_id=Field.known(stim),
                        window_id=Field.known(f"w_{idx}"),
                    )
                )
                labels.append(lbl)
                idx += 1
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="acc2_test", dataset_version="1.0"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=data,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        units=Field.known("V"),
        channels=chs,
        samples=tuple(samples),
        labels=np.asarray(labels, dtype=np.int64),
        label_spec=LabelSpec(
            target_name="emotion",
            task_type=TaskType.BINARY_CLASSIFICATION,
            class_ids=(0, 1),
            class_names=("negative", "positive"),
        ),
    )


def test_acc2_01_per_subject_recenter_and_late_fusion():
    ds = _make_multi_subject_epoched()
    cov = CovarianceExtractor().extract(ds).matrices
    subj = np.array([s.subject_id.value for s in ds.samples])
    cov_a = per_subject_recenter(cov, subj)
    perm_subj = subj.copy()
    mask_other = subj != "sub-001"
    perm_subj[mask_other] = np.random.default_rng(1).permutation(perm_subj[mask_other])
    cov_b = per_subject_recenter(cov, perm_subj)
    assert np.allclose(cov_a[subj == "sub-001"], cov_b[subj == "sub-001"], atol=1e-12)

    tab, _ = FeatureEngine().extract_tabular(ds, config=load_config("examples/minimal_csv.yaml"))
    m = TangentSpaceFusionModel(fusion_mode="late", C=0.1).fit({"cov": cov_a[:36], "tab": tab.data[:36]}, ds.labels[:36])
    preds = m.predict({"cov": cov_a[36:], "tab": tab.data[36:]})
    assert preds.shape == (12,)


def test_acc2_02_no_analytic_duplicate_families_and_full_rank():
    ds = _make_multi_subject_epoched(n_subj=6, trials_per_subj=6, wins_per_trial=4)
    fe = FeatureEngine()
    with pytest.raises(FeatureExtractionError, match="Redundant feature families"):
        fe.extract_tabular(ds, config=load_config("examples/minimal_csv.yaml", overrides={"features": {"families": ["rbp", "de"]}}))

    cfg = load_config("examples/minimal_csv.yaml", overrides={"features": {"families": ["rbp", "spec_ent", "hjorth", "moments"]}})
    fds, _ = fe.extract_tabular(ds, config=cfg)
    Xs = StandardScaler().fit_transform(np.nan_to_num(fds.data))
    sv = np.linalg.svd(Xs, compute_uv=False)
    assert (sv > sv[0] * 1e-9).sum() == Xs.shape[1]


def test_acc2_03_aggregate_features_collapses_to_trials():
    ds = _make_multi_subject_epoched(n_subj=3, trials_per_subj=4, wins_per_trial=3)
    fds, _ = FeatureEngine().extract_tabular(ds, config=load_config("examples/minimal_csv.yaml"))
    t_keys = tuple(s.trial_id.value for s in fds.samples)
    agg = aggregate_features(fds.data, t_keys, reducer="mean_stats")
    assert agg.X.shape == (12, 2 * fds.data.shape[1])
    assert len(agg.trial_keys) == 12


def test_acc2_05_baseline_logratio_fails_loudly_without_intervals(tmp_path: Path):
    ds = _make_multi_subject_epoched(n_subj=3, trials_per_subj=4, wins_per_trial=2)
    cfg = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "features": {"subject_normalization": {"mode": "baseline_logratio"}},
            "evaluation": {"protocol_id": "P01", "n_splits": 3},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    with pytest.raises(ConfigError, match="requires baseline intervals"):
        NeuroVisionPipeline().run(cfg, dataset=ds)


def test_acc2_06_fusion_honours_reduce_dim_and_ledger():
    ds = _make_multi_subject_epoched(n_subj=3, trials_per_subj=4, wins_per_trial=2)
    cov = CovarianceExtractor().extract(ds).matrices
    fds, _ = FeatureEngine().extract_tabular(ds, config=load_config("examples/minimal_csv.yaml"))
    b = SplitBoundary(
        experiment_id="e", protocol_id="P01", fold_id=0,
        train_indices=tuple(range(16)), test_indices=tuple(range(16, 24)),
        train_sample_ids=tuple(s.sample_id for s in ds.samples[:16]),
        test_sample_ids=tuple(s.sample_id for s in ds.samples[16:]),
        enforced_disjoint_keys=("subject_id",),
    )
    ledger = FitLedger()
    ctx = FoldContext(b, ledger=ledger)
    res = FoldTrainingPipeline().fit_predict(
        X={"cov": cov, "tab": fds.data},
        y=ds.labels,
        fold_ctx=ctx,
        cfg=FoldTrainingConfig(model_id="L8_TS_FUSION", reduce_dim=8),
        representation="fusion",
    )
    comps = [e.component_name for e in ledger.entries_for_fold(0)]
    assert "PCA" in comps
    assert res.fitted_reducer is not None


def test_acc2_07_and_08_protocol_gate_and_qc_exclusions(tmp_path: Path):
    ds = _make_multi_subject_epoched(n_subj=4, trials_per_subj=4, wins_per_trial=2)
    # Inject extreme EMG/artifact burst into first window
    bad_data = ds.data.copy()
    bad_data[0, 0, :10] = 5.0  # 5 V = 5e6 uV
    ds_bad = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type, data=bad_data, axes=ds.axes,
        sampling_frequency=ds.sampling_frequency, units=ds.units, channels=ds.channels,
        samples=ds.samples, labels=ds.labels, label_spec=ds.label_spec,
    )
    cfg = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "preprocessing": {"qc": {"exclusion_policy": "exclude", "p2p_uv": 500.0}},
            "features": {"subject_normalization": {"mode": "robust"}},
            "evaluation": {"protocol_id": "P01", "n_splits": 2, "required_protocols": ["P01"], "claim_gate": "strict"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    out = NeuroVisionPipeline().run(
        cfg.model_copy(update={"evaluation": cfg.evaluation.model_copy(update={"required_protocols": (), "claim_gate": "standard"})}),
        dataset=ds_bad,
        run_id="test_acc2_08_qc",
    )
    assert out.evaluation_summary.n_windows_excluded >= 1
    manifest = json.loads((out.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["subject_normalization"]["transductive"] is True

    with pytest.raises(ClaimGovernanceError, match="stimulus_confounded"):
        NeuroVisionPipeline().run_protocol_matrix(cfg, dataset=ds, protocols=("P01",))


def test_perf02_03_chunking_shared_psd_and_vectorized_moments(monkeypatch):
    ds = _make_multi_subject_epoched(n_subj=4, trials_per_subj=4, wins_per_trial=4)
    # Verify vectorized skew/kurtosis matches scipy
    ef_td = TimeDomainExtractor().extract(ds)
    sk_idx = list(ef_td.feature_names).index("Fp1__time__skew")
    ku_idx = list(ef_td.feature_names).index("Fp1__time__kurtosis")
    assert np.allclose(ef_td.matrix[:, sk_idx], scipy_skew(ds.data[:, 0, :], axis=-1, bias=False))
    assert np.allclose(ef_td.matrix[:, ku_idx], scipy_kurtosis(ds.data[:, 0, :], axis=-1, bias=False))

    # Verify chunking equivalence + single welch call per chunk
    fe = FeatureEngine()
    cfg = load_config("examples/minimal_csv.yaml", overrides={"features": {"families": ["rbp", "spec_ent", "rasm", "hjorth", "moments"]}})
    a, _ = fe.extract_tabular(ds, config=cfg, chunk_windows=16)

    import emolab.features.psd_cache as pc_mod
    calls = []
    real_welch = pc_mod.welch
    monkeypatch.setattr(pc_mod, "welch", lambda *args, **kwargs: (calls.append(1), real_welch(*args, **kwargs))[1])
    b, _ = fe.extract_tabular(ds, config=cfg, chunk_windows=1000)
    assert len(calls) == 1
    assert np.allclose(a.data, b.data, equal_nan=True, atol=1e-12)


def test_perf04_05_06_07_parallel_folds_cached_eigh_batched_cov_and_resample_order(tmp_path: Path):
    ds = _make_multi_subject_epoched(n_subj=4, trials_per_subj=4, wins_per_trial=2)
    # PERF-06: batched LedoitWolf matches sklearn
    cov_res = CovarianceExtractor().extract(ds, config=CovarianceConfig(estimator="ledoit_wolf"))
    lw = LedoitWolf(assume_centered=False).fit(ds.data[0].T).covariance_
    assert np.allclose(cov_res.matrices[0], lw, atol=1e-12)
    validate_spd_batch(cov_res.matrices)

    # PERF-05: TangentSpaceCache matches _log_euclidean_mean
    cache = TangentSpaceCache(cov_res.matrices)
    idx = np.arange(0, 16)
    assert np.allclose(cache.log_euclidean_mean(idx), _log_euclidean_mean(cov_res.matrices[idx]), atol=1e-12)
    assert _tangent_map(cov_res.matrices[:4], cache.log_euclidean_mean(idx)).shape[0] == 4

    # PERF-04: serial vs parallel folds identical
    cfg1 = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "r1")},
            "evaluation": {"protocol_id": "P01", "n_splits": 4, "workers": 1},
            "model": {"model_id": "L1_LOGREG", "params": {"tol": 1e-3}},
        },
    )
    cfg2 = cfg1.model_copy(
        update={
            "project": cfg1.project.model_copy(update={"runs_dir": tmp_path / "r2"}),
            "evaluation": cfg1.evaluation.model_copy(update={"workers": 2}),
        }
    )
    r1 = NeuroVisionPipeline().run(cfg1, dataset=ds, run_id="test_perf04_r1")
    r2 = NeuroVisionPipeline().run(cfg2, dataset=ds, run_id="test_perf04_r2")
    assert r1.evaluation_summary.trial_balanced_accuracy == pytest.approx(r2.evaluation_summary.trial_balanced_accuracy)

    # PERF-07: filter_after_resample runs cleanly
    cont = EEGDataset(
        identity=DatasetIdentity(dataset_id="c", dataset_version="1.0"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.random.default_rng(3).normal(size=(2, 250 * 8)),
        axes=("channels", "time"),
        sampling_frequency=Field.known(250.0),
        units=Field.known("V"),
        channels=ds.channels[:2],
        samples=(SampleRef(sample_id="s0", subject_id=Field.known("sub-000"), session_id=Field.missing("x"), trial_id=Field.missing("x")),),
    )
    p_cfg = load_config("examples/minimal_csv.yaml", overrides={"preprocessing": {"band_hz": [1.0, 40.0], "resample_hz": 128.0, "filter_after_resample": True}})
    out_cont = PreprocessingEngine().run_continuous(cont, p_cfg).dataset
    assert float(out_cont.sampling_frequency.value) == 128.0
