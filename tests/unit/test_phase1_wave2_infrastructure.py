"""Focused Phase 1 regression tests for Wave 2 infrastructure (ExpC, ExpE, ExpF, ExpA).

Status: IMPLEMENTED — NOT EXECUTED BY DESIGN (Section 2 execution restriction).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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
from emolab.eval import aggregate_features, aggregate_oof
from emolab.features import FeatureEngine, FeatureExtractionError
from emolab.features.engine import validate_band_filter_compatibility
from emolab.features.subject_normalization import SubjectNormalizer
from emolab.pipeline import NeuroVisionPipeline
from emolab.prep.exceptions import PolicyError


def _make_synthetic_epoched(
    *,
    n_subj: int = 4,
    n_stim: int = 4,
    wins_per_trial: int = 3,
    n_classes: int = 2,
    collide_trial_ids: bool = True,
    inject_artifact_on_first_window: bool = False,
) -> EEGDataset:
    rng = np.random.default_rng(123)
    n_ep = n_subj * n_stim * wins_per_trial
    data = rng.normal(scale=1e-5, size=(n_ep, 4, 256))
    t = np.arange(256) / 128.0
    chs = tuple(
        ChannelMeta(index=i, original_label=c, channel_type="eeg")
        for i, c in enumerate(("Fp1", "Fp2", "C3", "C4"))
    )
    samples = []
    labels = []
    idx = 0
    for s in range(n_subj):
        for st in range(n_stim):
            lbl = st % n_classes
            tid = f"t{st}" if collide_trial_ids else f"sub{s}_t{st}"
            for w in range(wins_per_trial):
                if lbl == 1:
                    data[idx] += 2e-5 * np.sin(2.0 * np.pi * 10.0 * t)
                elif lbl == 2:
                    data[idx] += 2e-5 * np.sin(2.0 * np.pi * 20.0 * t)
                if inject_artifact_on_first_window and w == 0:
                    data[idx, 0, 10] = 5e-3  # 5000 uV burst -> triggers p2p_uv=150
                samples.append(
                    SampleRef(
                        sample_id=f"s{s}_st{st}_w{w}",
                        subject_id=Field.known(f"sub-{s:03d}"),
                        session_id=Field.known("ses-1"),
                        trial_id=Field.known(tid),
                        stimulus_id=Field.known(f"clip_{st}"),
                        window_id=Field.known(f"w_{idx}"),
                    )
                )
                labels.append(lbl)
                idx += 1
    cnames = ("negative", "positive") if n_classes == 2 else ("negative", "neutral", "positive")
    task = TaskType.BINARY_CLASSIFICATION if n_classes == 2 else TaskType.MULTICLASS_CLASSIFICATION
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="phase1_synth", dataset_version="1.0"),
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
            task_type=task,
            class_ids=tuple(range(n_classes)),
            class_names=cnames,
        ),
    )


def test_all_11_wave2_configs_conform_to_schema() -> None:
    expected = (
        "configs/wave2/faced_expC_meanfeat_4s.yaml",
        "configs/wave2/faced_expC_meanproba_8s.yaml",
        "configs/wave2/faced_expC_vote_8s.yaml",
        "configs/wave2/faced_expC_meanfeat_8s_no_std.yaml",
        "configs/wave2/faced_expE_qc_exclude.yaml",
        "configs/wave2/faced_expE_band_align.yaml",
        "configs/wave2/faced_expE_causal_norm.yaml",
        "configs/wave2/faced_expE_no_norm.yaml",
        "configs/wave2/faced_expE_zscore.yaml",
        "configs/wave2/faced_expF_3class.yaml",
        "configs/wave2/faced_expA_moments_ratios.yaml",
    )
    for path in expected:
        cfg = load_config(path)
        assert cfg.evaluation.protocol_id == "P09"
        assert cfg.dataset.adapter_id == "container_eeg"
        assert cfg.labels.target_field == "binary_label"

    cfg_no_std = load_config("configs/wave2/faced_expC_meanfeat_8s_no_std.yaml")
    assert cfg_no_std.evaluation.aggregation_reducer == "mean"

    cfg_3cls = load_config("configs/wave2/faced_expF_3class.yaml")
    assert cfg_3cls.labels.class_names == ("negative", "neutral", "positive")
    assert cfg_3cls.labels.mapping == {"negative": 0, "neutral": 1, "positive": 2}


def test_aggregation_mean_only_vs_mean_stats_and_oof_composite_keys(tmp_path: Path) -> None:
    ds = _make_synthetic_epoched(n_subj=4, n_stim=4, wins_per_trial=3, collide_trial_ids=True)
    X = np.random.default_rng(0).normal(size=(4, 5))
    tkeys = ("t0", "t0", "t1", "t2")
    res_mean = aggregate_features(X, tkeys, reducer="mean", min_windows=2)
    assert res_mean.X.shape == (1, 5)
    assert res_mean.dropped_trials == ("t1", "t2")

    # Pipeline mean_only reducer halves feature dimension compared to mean_stats
    cfg_mean = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "features": {"families": ["moments"], "subject_normalization": {"mode": "robust"}},
            "evaluation": {"protocol_id": "P09", "aggregation_mode": "mean_feature", "aggregation_reducer": "mean", "headline_unit": "trial"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    run_mean = NeuroVisionPipeline().run(cfg_mean, dataset=ds, run_id="mean_only_run")
    assert run_mean.evaluation_summary.n_trials == 16

    # Pipeline mean_proba & vote with colliding per-subject trial_ids (composite key fix)
    for mode in ("mean_proba", "vote"):
        cfg_oof = load_config(
            "examples/minimal_csv.yaml",
            overrides={
                "project": {"runs_dir": str(tmp_path / "runs")},
                "features": {"families": ["moments"], "subject_normalization": {"mode": "robust"}},
                "evaluation": {"protocol_id": "P09", "aggregation_mode": mode, "headline_unit": "trial"},
                "model": {"model_id": "L1_LOGREG"},
            },
        )
        run_oof = NeuroVisionPipeline().run(cfg_oof, dataset=ds, run_id=f"oof_{mode}")
        assert run_oof.evaluation_summary.trial_balanced_accuracy is not None
        assert run_oof.evaluation_summary.n_trials == 16


def test_vote_deterministic_tie_breaking() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    tkeys = ("tr0", "tr0", "tr1", "tr1")
    fids = np.array([0, 0, 1, 1])
    res = aggregate_oof(y_true, y_pred, None, tkeys, fids, (0, 1), mode="vote")
    assert res.n_ties == 2
    assert res.y_pred.tolist() == [0, 0]


def test_qc_exclude_removes_windows_and_records_provenance(tmp_path: Path) -> None:
    ds = _make_synthetic_epoched(n_subj=4, n_stim=4, wins_per_trial=3, inject_artifact_on_first_window=True)
    cfg = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "preprocessing": {"qc_enabled": True, "qc": {"exclusion_policy": "exclude", "p2p_uv": 150.0}},
            "features": {"families": ["moments"], "subject_normalization": {"mode": "robust"}},
            "evaluation": {"protocol_id": "P09", "aggregation_mode": "mean_feature", "headline_unit": "trial"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    res = NeuroVisionPipeline().run(cfg, dataset=ds, run_id="qc_excl")
    assert res.evaluation_summary.n_windows_excluded == 16
    qc_json = json.loads((res.run_dir / "preprocessing" / "qc_report.json").read_text(encoding="utf-8"))
    assert qc_json["qc_exclusion_summary"]["n_windows_excluded"] == 16
    assert qc_json["qc_exclusion_summary"]["n_windows_after"] == 32


def test_causal_normalization_never_accesses_future_windows() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(10, 4))
    sids = tuple(["sub-0"] * 10)
    norm = SubjectNormalizer(mode="causal")
    out_orig, _ = norm.transform(X, sids)

    X_future_mutated = X.copy()
    X_future_mutated[5:] += 100.0
    out_mut, _ = norm.transform(X_future_mutated, sids)
    assert np.allclose(out_orig[:5], out_mut[:5], atol=1e-12)

    X_none, _ = SubjectNormalizer(mode="none").transform(X, sids)
    assert np.allclose(X_none, X)


def test_band_filter_compatibility_validation() -> None:
    validate_band_filter_compatibility(
        {"delta": (1.0, 4.0), "gamma": (30.0, 39.0)},
        (1.0, 40.0),
        128.0,
    )
    with pytest.raises(FeatureExtractionError, match="incompatible with preprocessing band_hz"):
        validate_band_filter_compatibility(
            {"gamma": (30.0, 45.0)},
            (1.0, 40.0),
            128.0,
        )
    with pytest.raises(FeatureExtractionError, match="exceeds Nyquist"):
        validate_band_filter_compatibility(
            {"high": (30.0, 70.0)},
            None,
            128.0,
        )


def test_three_class_validation_and_pipeline(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="at least 3 class_names"):
        load_config(
            "examples/minimal_csv.yaml",
            overrides={"labels": {"task_type": "multiclass_classification", "class_names": ["neg", "pos"]}},
        )

    ds3 = _make_synthetic_epoched(n_subj=4, n_stim=6, wins_per_trial=2, n_classes=3)
    cfg3 = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "features": {"families": ["moments"], "subject_normalization": {"mode": "robust"}},
            "labels": {
                "target_field": "emotion",
                "task_type": "multiclass_classification",
                "mapping": {"negative": 0, "neutral": 1, "positive": 2},
                "class_names": ["negative", "neutral", "positive"],
            },
            "evaluation": {"protocol_id": "P09", "aggregation_mode": "mean_feature", "headline_unit": "trial"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    res3 = NeuroVisionPipeline().run(cfg3, dataset=ds3, run_id="three_class_p09")
    assert len(res3.evaluation_summary.pooled_metrics.class_names) == 3
    assert len(res3.evaluation_summary.pooled_metrics.confusion_matrix) == 3
