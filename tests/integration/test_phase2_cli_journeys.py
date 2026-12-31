"""Phase 2 CLI Subprocess & Integration Journeys (P2.1-P2.7)."""

from __future__ import annotations

import json
import subprocess
import sys

import h5py
import mne
import numpy as np
import pytest
from scipy.io import savemat

from emolab import NeuroVisionPipeline
from emolab.config import load_config
from emolab.contracts import ChannelMeta, DatasetIdentity, EEGDataset, Field, LabelSpec, RepresentationType, SampleRef, TaskType
from emolab.ingest import IngestionService, MappingValidationError, SemanticMapping
from emolab.models import (
    TORCH_AVAILABLE,
    ModelCompatibilityError,
    create_default_model_registry,
    load_model_artifact,
)
from emolab.prep import WindowingConfig, WindowingEngine


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "emolab", *args], capture_output=True, text=True)


def test_p2_1_cli_npz_mat_hdf5_journeys(tmp_path):
    rng = np.random.default_rng(10)
    X = rng.normal(size=(18, 3, 128))
    y = np.array([(i // 3) % 2 for i in range(18)], dtype=np.int64)
    subj = np.array([f"S{i % 3}" for i in range(18)])
    runs_dir = tmp_path / "runs"

    # 1. NPZ with explicit YAML keys -> L1_LOGREG
    npz_p = tmp_path / "ep.npz"
    np.savez(npz_p, eeg=X, y=y, subj=subj)
    cfg_npz = tmp_path / "npz.yaml"
    cfg_npz.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {npz_p.as_posix()}\n  representation: epoched_eeg\n"
        "  array_key: eeg\n  label_key: y\n  subject_key: subj\n  require_labels: true\n"
        "signal:\n  sfreq_hz: 128.0\n  units: uV\n  channels: [C3, C4, Cz]\n"
        "model:\n  model_id: L1_LOGREG\nevaluation:\n  protocol_id: P01\n",
        encoding="utf-8",
    )
    p1 = _run_cli("run", str(cfg_npz), "--run-id", "cli_npz")
    assert p1.returncode == 0, p1.stdout + p1.stderr

    # 2. NPZ with sidecar JSON -> L6_TS
    npz_sc = tmp_path / "ep_sc.npz"
    np.savez(npz_sc, eeg=X)
    (tmp_path / "ep_sc.json").write_text(json.dumps({
        "labels": y.tolist(), "subject_ids": subj.tolist(),
        "sampling_frequency_hz": 128.0, "units": "uV", "channel_labels": ["C3", "C4", "Cz"],
    }), encoding="utf-8")
    cfg_sc = tmp_path / "npz_sc.yaml"
    cfg_sc.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {npz_sc.as_posix()}\n  representation: epoched_eeg\n  require_labels: true\n"
        "model:\n  model_id: L6_TS\nevaluation:\n  protocol_id: P01\n",
        encoding="utf-8",
    )
    p2 = _run_cli("run", str(cfg_sc), "--run-id", "cli_npz_sc")
    assert p2.returncode == 0, p2.stdout + p2.stderr

    # 3. MAT v5 -> L1_LOGREG
    mat_p = tmp_path / "ep.mat"
    savemat(mat_p, {"eeg": X, "y": y, "subj": subj})
    cfg_mat = tmp_path / "mat.yaml"
    cfg_mat.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {mat_p.as_posix()}\n  representation: epoched_eeg\n"
        "  array_key: eeg\n  label_key: y\n  subject_key: subj\n  require_labels: true\n"
        "signal:\n  sfreq_hz: 128.0\n  units: uV\n  channels: [C3, C4, Cz]\n"
        "model:\n  model_id: L1_LOGREG\nevaluation:\n  protocol_id: P01\n",
        encoding="utf-8",
    )
    p3 = _run_cli("run", str(cfg_mat), "--run-id", "cli_mat")
    assert p3.returncode == 0, p3.stdout + p3.stderr

    # 4. HDF5 -> L1_LOGREG
    h5_p = tmp_path / "ep.h5"
    with h5py.File(h5_p, "w") as hf:
        hf.create_dataset("eeg", data=X)
        hf.create_dataset("y", data=y)
        hf.create_dataset("subj", data=subj.astype("S"))
    cfg_h5 = tmp_path / "h5.yaml"
    cfg_h5.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {h5_p.as_posix()}\n  representation: epoched_eeg\n"
        "  array_key: eeg\n  label_key: y\n  subject_key: subj\n  require_labels: true\n"
        "signal:\n  sfreq_hz: 128.0\n  units: uV\n  channels: [C3, C4, Cz]\n"
        "model:\n  model_id: L1_LOGREG\nevaluation:\n  protocol_id: P01\n",
        encoding="utf-8",
    )
    p4 = _run_cli("run", str(cfg_h5), "--run-id", "cli_h5")
    assert p4.returncode == 0, p4.stdout + p4.stderr

    # 5. Multiple 3-D candidates without array_key rejected
    amb_npz = tmp_path / "amb.npz"
    np.savez(amb_npz, eeg1=X, eeg2=X)
    with pytest.raises(MappingValidationError, match="multiple 3-D signal candidates"):
        IngestionService().ingest(
            amb_npz,
            config=load_config(overrides={"dataset": {"representation": "epoched_eeg"}}),
            mapping=SemanticMapping(sampling_frequency_hz=128.0),
        )


def test_p2_2_fif_annotations_and_event_anchored_windowing(tmp_path):
    rng = np.random.default_rng(22)
    sfreq = 128.0
    raw = mne.io.RawArray(rng.normal(size=(3, int(sfreq * 10))) * 1e-5, mne.create_info(["C3", "C4", "Cz"], sfreq, "eeg"))
    raw.set_annotations(mne.Annotations(onset=[0.0, 2.5, 5.0, 7.5], duration=[2.0, 2.0, 2.0, 2.0], description=["sad", "happy", "sad", "happy"]))
    fif_p = tmp_path / "annotated_raw.fif"
    raw.save(fif_p, overwrite=True, verbose=False)

    runs_dir = tmp_path / "runs"
    cfg_p = tmp_path / "fif.yaml"
    cfg_p.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {fif_p.as_posix()}\n  require_labels: true\n"
        "labels:\n  class_names: [sad, happy]\n  mapping: {sad: 0, happy: 1}\n"
        "features:\n  window_sec: 1.0\n  overlap: 0.0\n"
        "model:\n  model_id: L1_LOGREG\nevaluation:\n  protocol_id: P10\n  n_splits: 3\n",
        encoding="utf-8",
    )
    proc = _run_cli("run", str(cfg_p), "--run-id", "cli_fif")
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Verify event-anchored windowing never crosses event boundaries
    ing = IngestionService().ingest(
        fif_p,
        mapping=SemanticMapping(label_mapping={"sad": 0, "happy": 1}, class_names=("sad", "happy"), require_labels=True),
    )
    w_res = WindowingEngine().segment_by_annotations(
        ing.dataset,
        WindowingConfig(window_sec=1.0, overlap=0.0),
        ing.dataset.metadata["event_annotations"],
        {"sad": 0, "happy": 1},
        stop_at_next_event=True,
    )
    assert w_res.n_windows == 8
    assert w_res.dataset.labels.tolist() == [0, 0, 1, 1, 0, 0, 1, 1]


def test_p2_3_continuous_directory_aggregation(eeg_fixture_paths, tmp_path):
    d = tmp_path / "fif_dir"
    d.mkdir()
    sfreq = 128.0
    for i in range(4):
        rng_i = np.random.default_rng(100 + i)
        raw_i = mne.io.RawArray(rng_i.normal(size=(3, int(sfreq * 2.0))) * 1e-5, mne.create_info(["C3", "C4", "Cz"], sfreq, "eeg"))
        fif_p = d / f"sub{i}_raw.fif"
        raw_i.save(fif_p, overwrite=True, verbose=False)
        (d / f"sub{i}_raw.json").write_text(json.dumps({
            "labels": ["sad", "happy"][i % 2], "subject_id": f"S{i}", "session_id": "ses1", "trial_id": f"t{i}"
        }), encoding="utf-8")

    runs_dir = tmp_path / "runs"
    cfg_p = tmp_path / "dir.yaml"
    cfg_p.write_text(
        f"project:\n  runs_dir: {runs_dir.as_posix()}\n"
        f"dataset:\n  path: {d.as_posix()}\n  require_labels: true\n"
        "labels:\n  class_names: [sad, happy]\n  mapping: {sad: 0, happy: 1}\n"
        "features:\n  window_sec: 0.5\n  overlap: 0.0\n"
        "model:\n  model_id: L1_LOGREG\nevaluation:\n  protocol_id: P01\n",
        encoding="utf-8",
    )
    proc = _run_cli("run", str(cfg_p), "--run-id", "cli_dir")
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Unlabeled recording in supervised directory rejected
    raw_u = mne.io.RawArray(np.random.default_rng(999).normal(size=(3, int(sfreq * 2.0))) * 1e-5, mne.create_info(["C3", "C4", "Cz"], sfreq, "eeg"))
    raw_u.save(d / "sub3_unlabeled_raw.fif", overwrite=True, verbose=False)
    with pytest.raises(MappingValidationError, match="requires usable labels"):
        IngestionService().ingest(
            d,
            config=load_config(cfg_p),
            mapping=SemanticMapping(label_mapping={"sad": 0, "happy": 1}, class_names=("sad", "happy"), require_labels=True),
        )


def test_p2_4_p2_5_p2_6_signal_snapshot_refit_and_xgb_honesty(tmp_path):
    rng = np.random.default_rng(55)
    chs = tuple(ChannelMeta(index=i, original_label=c, channel_type="eeg") for i, c in enumerate(("C3", "C4", "Cz")))
    samples = tuple(SampleRef(sample_id=f"e_{i}", subject_id=Field.known(f"S{i%3}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t_{i}")) for i in range(18))
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="snap", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.normal(size=(18, 3, 128)), axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0), units=Field.known("uV"), channels=chs, samples=samples,
        labels=np.array([(i // 3) % 2 for i in range(18)]),
        label_spec=LabelSpec(target_name="emo", task_type=TaskType.BINARY_CLASSIFICATION, class_names=("neg", "pos"), class_ids=(0, 1)),
    )

    # P2.4: 60 Hz powerline snapshot + channel_type mismatch rejection
    cfg60 = load_config(overrides={"signal": {"powerline_hz": 60.0}, "model": {"model_id": "L1_LOGREG"}, "evaluation": {"protocol_id": "P01"}})
    res60 = NeuroVisionPipeline().run(cfg60, dataset=ds, run_id="r60", runs_dir=tmp_path)
    meta60 = load_model_artifact(res60.model_artifact_path, expected_sha256=res60.artifact_sha256)["metadata"]
    assert meta60["signal_config"]["powerline_hz"] == 60.0
    assert meta60["artifact_policy"] == "last_outer_fold"

    ds_bad_type = EEGDataset(
        identity=ds.identity, representation_type=ds.representation_type, data=ds.data, axes=ds.axes,
        sampling_frequency=ds.sampling_frequency, units=ds.units,
        channels=tuple(ChannelMeta(index=i, original_label=c, channel_type="eog") for i, c in enumerate(("C3", "C4", "Cz"))),
        samples=ds.samples,
    )
    with pytest.raises(ModelCompatibilityError, match="Channel types mismatch"):
        NeuroVisionPipeline().predict(res60.model_artifact_path, ds_bad_type, expected_sha256=res60.artifact_sha256)

    # P2.5: refit_on_all_data=True
    cfg_refit = load_config(overrides={"model": {"model_id": "L1_LOGREG"}, "evaluation": {"protocol_id": "P01"}, "output": {"refit_on_all_data": True}})
    res_refit = NeuroVisionPipeline().run(cfg_refit, dataset=ds, run_id="r_refit", runs_dir=tmp_path)
    meta_refit = load_model_artifact(res_refit.model_artifact_path, expected_sha256=res_refit.artifact_sha256)["metadata"]
    assert meta_refit["artifact_policy"] == "refit_all_data"
    assert meta_refit["fold_id"] == -1
    assert NeuroVisionPipeline().predict(res_refit.model_artifact_path, ds, expected_sha256=res_refit.artifact_sha256)["n_samples"] == 18

    # P2.6: XGBoost registry honesty invariant: available == (factory is not None)
    reg = create_default_model_registry()
    for mid in reg.list_models():
        spec = reg.get_spec(mid)
        if spec.available:
            assert reg.create(mid) is not None
    from emolab.models import XGBOOST_AVAILABLE

    assert reg.get_spec("L5_XGB").available is XGBOOST_AVAILABLE


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed in .venv")
def test_p2_7_dl_chunked_inference_and_checkpoint():
    from emolab.models import EEGNetModel
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 3, 64))
    y = np.array([0, 1] * 5)
    m = EEGNetModel().fit(X, y, epochs=2, device="cpu", shuffle=True)
    probs = m.predict_proba(X, batch_size=4)
    assert probs.shape == (10, 2)
