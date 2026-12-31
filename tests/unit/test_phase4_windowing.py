"""Phase 4 unit tests for parent-aware WindowingEngine (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType
from emolab.prep import WindowingConfig, WindowingEngine, WindowingError


def test_windowing_overlap_partial_and_parent_identity():
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="rec_01", dataset_version="v1"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.ones((2, 300), dtype=np.float64),
        axes=("channels", "time"),
        sampling_frequency=Field.known(100.0),
    )
    eng = WindowingEngine()
    # 1.0s window (100 samples), 50% overlap (step=50 samples) -> starts: 0, 50, 100, 150, 200 (5 windows)
    res = eng.segment(
        ds,
        WindowingConfig(window_sec=1.0, overlap=0.5, partial_policy="drop"),
        parent_subject_id=Field.known("SUBJ_01"),
        parent_session_id=Field.known("SES_01"),
    )
    assert res.n_windows == 5
    assert res.dataset.representation_type == RepresentationType.EPOCHED_EEG
    assert res.dataset.data.shape == (5, 2, 100)
    assert len(res.dataset.windows) == 5
    assert all(w.parent_recording_id == "rec_01" for w in res.dataset.windows)
    assert all(s.subject_id.value == "SUBJ_01" for s in res.dataset.samples)

    # Short recording with error policy
    ds_short = EEGDataset(
        identity=DatasetIdentity(dataset_id="rec_short", dataset_version="v1"),
        representation_type=RepresentationType.CONTINUOUS_EEG,
        data=np.ones((2, 50), dtype=np.float64),
        axes=("channels", "time"),
        sampling_frequency=Field.known(100.0),
    )
    with pytest.raises(WindowingError):
        eng.segment(ds_short, WindowingConfig(window_sec=1.0, short_recording_policy="error"))

    # Short recording with pad_zero
    res_pad = eng.segment(ds_short, WindowingConfig(window_sec=1.0, short_recording_policy="pad_zero"))
    assert res_pad.padded_windows == 1
    assert res_pad.dataset.data.shape == (1, 2, 100)
