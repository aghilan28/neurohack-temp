"""Wave 1 verification tests covering W1-01 through W1-09."""

from __future__ import annotations

import json
from pathlib import Path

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
from emolab.eval import aggregate_features
from emolab.pipeline import NeuroVisionPipeline
from emolab.prep import WindowingConfig, WindowingEngine
from emolab.splits.exceptions import SplitEligibilityError


def _make_wave1_ds(
    *,
    n_subj: int = 4,
    n_stim: int = 4,
    wins_per_trial: int = 2,
    collide_trial_ids: bool = False,
    fallback_flag: bool = False,
) -> EEGDataset:
    rng = np.random.default_rng(17)
    n_ep = n_subj * n_stim * wins_per_trial
    data = rng.normal(scale=1e-5, size=(n_ep, 4, 256))
    t = np.arange(256) / 128.0
    chs = tuple(ChannelMeta(index=i, original_label=c, channel_type="eeg") for i, c in enumerate(("Fp1", "Fp2", "C3", "C4")))
    samples = []
    labels = []
    idx = 0
    for s in range(n_subj):
        for st in range(n_stim):
            lbl = st % 2
            tid = f"t{st}" if collide_trial_ids else f"sub{s}_t{st}"
            for w in range(wins_per_trial):
                if lbl == 1:
                    data[idx] += 2e-5 * np.sin(2.0 * np.pi * 10.0 * t)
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
    return EEGDataset(
        identity=DatasetIdentity(dataset_id="w1_test", dataset_version="1.0"),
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
        metadata={"stimulus_id_fallback_used": True} if fallback_flag else {},
    )


def test_w1_01_and_09_mean_feature_metrics_and_p09_macros(tmp_path: Path):
    ds = _make_wave1_ds(n_subj=4, n_stim=4, wins_per_trial=2)
    cfg = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "features": {"subject_normalization": {"mode": "robust"}},
            "evaluation": {"protocol_id": "P09", "aggregation_mode": "mean_feature", "headline_unit": "trial"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    res = NeuroVisionPipeline().run(cfg, dataset=ds, run_id="w1_p09")
    ev = res.evaluation_summary
    assert ev.headline_unit == "trial"
    assert ev.trial_balanced_accuracy == pytest.approx(ev.pooled_metrics.balanced_accuracy)
    assert ev.headline_balanced_accuracy == pytest.approx(ev.trial_balanced_accuracy)
    assert ev.window_balanced_accuracy is None
    assert ev.n_trials == 16
    assert ev.stimulus_macro_balanced_accuracy is not None
    assert ev.std_fold_balanced_accuracy == 0.0
    assert any("Fold SD suppressed" in w for w in ev.evaluation_warnings)

    md = (res.run_dir / "evaluation_report.md").read_text(encoding="utf-8")
    assert "N/A — input collapsed to trials" in md
    manifest = json.loads((res.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["fold_accounting"]["executed_folds"] == 16
    assert manifest["fold_accounting"]["unique_sample_ids"] == 16


def test_w1_02_predict_roundtrip_replays_norm_and_mean_feature(tmp_path: Path):
    ds = _make_wave1_ds(n_subj=4, n_stim=4, wins_per_trial=2)
    cfg = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "features": {"subject_normalization": {"mode": "robust"}},
            "evaluation": {"protocol_id": "P01", "aggregation_mode": "mean_feature", "headline_unit": "trial"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    pipe = NeuroVisionPipeline()
    res = pipe.run(cfg, dataset=ds, run_id="w1_rt")
    # Held-out subject sub-003 (last fold in sorted P01 LOSO)
    sub3_idx = [i for i, s in enumerate(ds.samples) if s.subject_id.value == "sub-003"]
    ds_sub3 = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type,
        data=ds.data[sub3_idx], axes=ds.axes, sampling_frequency=ds.sampling_frequency,
        units=ds.units, channels=ds.channels,
        samples=tuple(ds.samples[i] for i in sub3_idx),
    )
    pred = pipe.predict(res.model_artifact_path, ds_sub3, trusted_local=True)
    assert pred["n_samples"] == 4
    assert len(pred["y_pred"]) == 4


def test_w1_03_composite_trial_keys_and_label_consistency():
    ds = _make_wave1_ds(n_subj=2, n_stim=2, wins_per_trial=2, collide_trial_ids=True)
    keys = tuple(f"{s.subject_id.value}::{s.session_id.value}::{s.trial_id.value}" for s in ds.samples)
    agg = aggregate_features(np.ones((len(ds.samples), 3)), keys, y=ds.labels)
    assert agg.X.shape == (4, 6)

    bad_y = ds.labels.copy()
    bad_y[1] = 1 - bad_y[0]
    with pytest.raises(ValueError, match="inconsistent window labels"):
        aggregate_features(np.ones((len(ds.samples), 3)), keys, y=bad_y)


def test_w1_04_and_05_fallback_stimulus_blocks_p09(tmp_path: Path):
    ds_fb = _make_wave1_ds(n_subj=4, n_stim=4, wins_per_trial=2, fallback_flag=True)
    cfg = load_config(
        "examples/minimal_csv.yaml",
        overrides={
            "project": {"runs_dir": str(tmp_path / "runs")},
            "evaluation": {"protocol_id": "P09"},
            "model": {"model_id": "L1_LOGREG"},
        },
    )
    with pytest.raises(SplitEligibilityError, match="genuine shared stimulus_id"):
        NeuroVisionPipeline().run(cfg, dataset=ds_fb, run_id="w1_fb")

    cont = EEGDataset(
        identity=DatasetIdentity(dataset_id="c", dataset_version="1.0"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.random.default_rng(1).normal(size=(2, 128 * 6)),
        axes=("channels", "time"),
        sampling_frequency=Field.known(128.0),
        units=Field.known("V"),
        channels=ds_fb.channels[:2],
        samples=(SampleRef(sample_id="s0", subject_id=Field.known("sub-000"), session_id=Field.known("ses1"), trial_id=Field.missing("x")),),
    )
    with pytest.warns(UserWarning, match="lack stimulus_id"):
        w_res = WindowingEngine().segment_by_annotations(
            cont,
            WindowingConfig(window_sec=2.0, overlap=0.0),
            [{"onset_sec": 0.0, "duration_sec": 4.0, "description": "happy"}],
            {"happy": 1},
        )
    assert w_res.dataset.metadata["stimulus_id_fallback_used"] is True


def test_w1_07_deprecated_p09_stimulus_folds():
    with pytest.warns(DeprecationWarning, match="p09_stimulus_folds is deprecated"):
        load_config("examples/minimal_csv.yaml", overrides={"evaluation": {"p09_stimulus_folds": 10}})
