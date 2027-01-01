"""Phase 4 integration tests across all 3 canonical representations (synthetic data)."""

from __future__ import annotations

import numpy as np

from emolab.config import load_config
from emolab.contracts import DatasetIdentity, EEGDataset, Field, OperationStatus, RepresentationType
from emolab.prep import PreprocessingEngine, PreprocessingProfile, QCStatus, WindowingConfig


def test_preprocessing_engine_all_three_paths():
    eng = PreprocessingEngine()
    rng = np.random.default_rng(10)

    # 1. Continuous EEG -> validate -> bandpass -> notch -> avg ref -> QC -> windowing
    cont_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_cont", dataset_version="v1"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=rng.standard_normal((3, 512)),
        axes=("channels", "time"),
        sampling_frequency=Field.known(256.0),
        units=Field.known("uV"),
    )
    cfg = load_config(overrides={
        "signal": {"sfreq_hz": 256.0, "powerline_hz": 50.0},
        "preprocessing": {"band_hz": [1.0, 40.0], "reference": "average", "qc_enabled": True},
    })
    res_c = eng.run(
        cont_ds,
        cfg,
        profile=PreprocessingProfile.P1_STANDARD_CONFIGURED,
        window_cfg=WindowingConfig(window_sec=1.0, overlap=0.0),
    )
    assert res_c.dataset.representation_type == RepresentationType.EPOCHED_EEG
    assert res_c.dataset.data.shape == (2, 3, 256)
    assert res_c.dataset.preprocessing_state.bandpass_status == OperationStatus.PERFORMED
    assert res_c.dataset.preprocessing_state.notch_status == OperationStatus.PERFORMED
    assert res_c.dataset.preprocessing_state.reference_status == OperationStatus.PERFORMED
    assert res_c.qc_report is not None and res_c.qc_report.usable is True

    # 2. Epoched EEG -> validate -> bandpass -> QC
    ep_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_ep", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=rng.standard_normal((4, 3, 1280)),
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(256.0),
    )
    res_e = eng.run(ep_ds, cfg)
    assert res_e.dataset.representation_type == RepresentationType.EPOCHED_EEG
    assert res_e.dataset.data.shape == (4, 3, 1280)

    # 3. Pre-extracted features -> validate -> feature QC (raw ops skipped)
    feat_ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="synth_feat", dataset_version="v1"),
        representation_type=RepresentationType.PRE_EXTRACTED_FEATURES,
        data=rng.standard_normal((6, 4)),
        axes=("samples", "features"),
        feature_names=("f1", "f2", "f3", "f4"),
    )
    res_f = eng.run(feat_ds, cfg, profile=PreprocessingProfile.P2_EXTENDED_QC)
    assert res_f.dataset.representation_type == RepresentationType.PRE_EXTRACTED_FEATURES
    assert res_f.dataset.preprocessing_state.bandpass_status == OperationStatus.NOT_PERFORMED
    assert res_f.qc_report is not None and res_f.qc_report.overall_status == QCStatus.PASS
